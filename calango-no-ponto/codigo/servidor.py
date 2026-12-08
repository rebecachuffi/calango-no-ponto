import json
import math
import os
import threading
import time
from collections import OrderedDict, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from previsao import VERSOES, Previsao, ajustes_do_dia
from replay import Replay, hhmm, ler_rota, saida_e_chegada_google, tipo_dia

AQUI = Path(__file__).resolve().parent
DADOS = Path(os.environ.get("CALANGO_DADOS", Path.home() / "onibus" / "dados"))
DEMO = os.environ.get("CALANGO_DEMO")
CHAVE = os.environ.get("GOOGLE_MAPS_API_KEY", "")
BRT = timezone(timedelta(hours=-3))
ALVO_P = 0.9
FATOR_CHUVA = 1.067
LIMITE_DF = (-16.10, -15.45, -48.35, -47.30)
CAMPOS = ",".join(["routes.duration", "routes.legs.steps.travelMode", "routes.legs.steps.staticDuration",
                   "routes.legs.steps.transitDetails"])


def _replay():
    if (DADOS / "processado" / "ciclos.json").exists():
        return Replay(ciclos=DADOS / "processado" / "ciclos.json", tracados=DADOS / "estaticos" / "espaciais.json",
                      pasta_traj=DADOS / "processado", coleta_log=DADOS / "coleta_log.csv")
    return Replay(DADOS)


R = _replay()


def _previsao():
    arq = Path(os.environ.get("CALANGO_PREVISAO", AQUI / "previsoes_rede.csv.gz"))
    if not arq.exists():
        return None
    try:
        return Previsao(arq, R.ciclos)
    except Exception as e:
        print("previsão da rede ignorada:", e)
        return None


PREV = _previsao()
VERSAO = os.environ.get("CALANGO_VERSAO", "B").upper()
if VERSAO not in VERSOES:
    VERSAO = "B"
TRAVA = threading.Lock()
app = FastAPI(title="Calango no Ponto", docs_url=None, redoc_url=None)


_pedidos = defaultdict(list)


def limitar(ip, por_minuto=15, total_por_minuto=40):
    agora = time.time()
    for chave, limite in ((ip, por_minuto), ("*", total_por_minuto)):
        _pedidos[chave] = [t for t in _pedidos[chave] if agora - t < 60]
        if len(_pedidos[chave]) >= limite:
            raise HTTPException(429, "Muita gente consultando ao mesmo tempo. Espere um minutinho e tente de novo.")
    for chave in (ip, "*"):
        _pedidos[chave].append(agora)


class Cache(OrderedDict):
    def __init__(self, n, ttl):
        super().__init__()
        self.n, self.ttl = n, ttl

    def pega(self, k):
        v = self.get(k)
        if v and time.time() - v[0] < self.ttl:
            return v[1]
        return None

    def poe(self, k, v):
        self[k] = (time.time(), v)
        self.move_to_end(k)
        while len(self) > self.n:
            self.popitem(last=False)


CACHE_GOOGLE = Cache(200, 3600)
CACHE_CHUVA = Cache(100, 1800)


def rotas_google(origem, destino, quando_utc):
    chave = (round(origem[0], 3), round(origem[1], 3), round(destino[0], 3), round(destino[1], 3), quando_utc.strftime("%a %H:%M"))
    em_cache = CACHE_GOOGLE.pega(chave)
    if em_cache:
        return em_cache
    if DEMO:
        resp = rotas_demo(origem, destino)
    else:
        if not CHAVE:
            raise HTTPException(503, "Servidor sem chave do Google configurada.")
        corpo = {"origin": {"location": {"latLng": {"latitude": origem[0], "longitude": origem[1]}}},
                 "destination": {"location": {"latLng": {"latitude": destino[0], "longitude": destino[1]}}},
                 "travelMode": "TRANSIT", "arrivalTime": quando_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "computeAlternativeRoutes": True, "languageCode": "pt-BR", "regionCode": "BR"}
        r = None
        for tentativa in range(3):
            try:
                r = requests.post("https://routes.googleapis.com/directions/v2:computeRoutes", json=corpo, timeout=20,
                                  headers={"X-Goog-Api-Key": CHAVE, "X-Goog-FieldMask": CAMPOS})
                if r.status_code < 500:
                    break
            except requests.RequestException:
                r = None
            time.sleep(1 + tentativa)
        if r is None or r.status_code != 200:
            raise HTTPException(502, "O Google não respondeu agora. Tente de novo em instantes.")
        resp = r.json()
    CACHE_GOOGLE.poe(chave, resp)
    return resp


def rotas_demo(origem, destino):
    melhor, dist = None, 1e9
    for arq in sorted(Path(DEMO).glob("*.json")):
        d = json.loads(arq.read_text(encoding="utf-8"))
        p = d.get("_pedido")
        if not p:
            continue
        x = math.dist(origem, p["origem"]) + math.dist(destino, p["destino"])
        if x < dist:
            melhor, dist = d, x
    if melhor is None or dist > 0.03:
        raise HTTPException(404, "No modo demonstração só as viagens salvas funcionam. Escolha uma da lista.")
    return melhor


def chuva_prevista(lat, lon, dia, h_ini, h_fim):
    chave = (round(lat, 2), round(lon, 2), dia)
    serie = CACHE_CHUVA.pega(chave)
    if serie is None:
        try:
            r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=8, params={
                "latitude": lat, "longitude": lon, "hourly": "precipitation,precipitation_probability",
                "timezone": "America/Sao_Paulo", "start_date": dia, "end_date": dia})
            r.raise_for_status()
            h = r.json()["hourly"]
            serie = {t[11:13]: (p or 0, pp) for t, p, pp in zip(h["time"], h["precipitation"], h.get("precipitation_probability", [None] * len(h["time"])))}
        except Exception:
            serie = {}
        CACHE_CHUVA.poe(chave, serie)
    janela = [serie.get(f"{h:02d}") for h in range(int(h_ini), int(h_fim) + 1) if serie.get(f"{h:02d}")]
    if not serie:
        return None
    return {"mm_max": max([j[0] for j in janela], default=0.0),
            "prob_max": max([j[1] for j in janela if j[1] is not None], default=None)}


def descrever(passos, det_med):
    out, k = [], 0
    for p in passos:
        if p[0] == "andar":
            if p[1] >= 30:
                out.append({"tipo": "andar", "min": round(p[1] / 60)})
            continue
        d = det_med[k] if det_med else None
        k += 1
        item = {"tipo": "onibus" if p[0] == "onibus" else ("metro" if p[1] in ("SUBWAY", "METRO_RAIL", "HEAVY_RAIL") else "outro"),
                "linha": p[1] if p[0] == "onibus" else p[2],
                "de": p[4][0] if p[0] == "onibus" else "", "para": p[4][1] if p[0] == "onibus" else ""}
        if d:
            item.update(embarque=hhmm(d["embarque"]), desembarque=hhmm(d["desembarque"]),
                        espera_min=round(d["espera"] / 60), espera_p90_min=round(d["espera_p90"] / 60),
                        bordo_min=round(d["bordo"] / 60), suposicao=d["suposto"])
        out.append(item)
    return out


def avaliar_rota(rota, dia_alvo, alvo, fator):
    passos = ler_rota(rota)
    if not any(p[0] != "andar" for p in passos):
        return None
    sg, cg = saida_e_chegada_google(passos)
    prep = R.preparar(passos)
    tipo = tipo_dia(dia_alvo)
    dias = R.dias_com_dados(passos, prep, tipo, aceitar_so_suposicao=True)
    aj = PREV.ajustes(R, passos, prep, dia_alvo, VERSAO) if PREV is not None and dia_alvo in PREV.dias else None
    ajd = {d: ajustes_do_dia(R, aj, d, dias) for d in dias}
    sem_hist = sorted({p[1] for p, t in zip(passos, prep) if p[0] == "onibus" and t is None})
    tem_metro = any(p[0] == "outro" for p in passos)
    reg = {"linhas": [p[1] if p[0] == "onibus" else p[2] for p in passos if p[0] != "andar"],
           "google": {"sair": hhmm(sg), "chegar": hhmm(cg)}, "dias": len(dias), "sem_historico": sem_hist,
           "suposicao_metro": tem_metro, "recomendada": False}
    if len(dias) < 3:
        reg["aviso"] = "Poucos dias de histórico para estas linhas."
        reg["passos"] = descrever(passos, None)
        return reg
    grade = np.arange(alvo - 180 * 60, alvo + 1, 60)
    cheg = np.array([R.simular(passos, prep, d, grade, fator, ajustes=ajd[d])[0] for d in dias])
    p = np.mean(np.nan_to_num(cheg, nan=np.inf) <= alvo, axis=0)
    reg["curva"] = [[hhmm(g), round(float(x), 3)] for g, x in zip(grade[::5], p[::5])]
    if grade[0] <= sg <= grade[-1]:
        reg["google"]["chance"] = round(float(np.interp(sg, grade, p)), 2)
    ok = grade[p >= ALVO_P]
    if len(ok):
        t90 = float(ok.max())
        reg["recomendada"] = True
        c, det = [], []
        for d in dias:
            cc, dt = R.simular(passos, prep, d, [t90], fator, ajustes=ajd[d])
            c.append(cc[0])
            det.append(dt)
        c = np.array(c, dtype=float)
        det_med = []
        for k in range(len(det[0])):
            col = lambda nome: np.array([x[k][nome][0] for x in det], dtype=float)
            det_med.append({"espera": np.nanmedian(col("espera")), "espera_p90": np.nanpercentile(col("espera"), 90),
                            "bordo": np.nanmedian(col("bordo")), "embarque": np.nanmedian(col("embarque")),
                            "desembarque": np.nanmedian(col("desembarque")), "suposto": det[0][k]["suposto"]})
        reg["nos"] = {"sair": hhmm(t90), "chance": round(float(p[grade == t90][0]), 2),
                      "chegada_tipica": hhmm(np.nanmedian(c)), "chegada_9_em_10": hhmm(np.nanpercentile(c, 90)),
                      "min_antes_do_google": round((sg - t90) / 60)}
        reg["passos"] = descrever(passos, det_med)
        if aj is not None:
            trans = [a for p_, a in zip(passos, aj) if p_[0] != "andar"]
            num = den = 0.0
            for dm, a in zip(det_med, trans):
                if a is not None and a.get("bordo") is not None and np.isfinite(dm["bordo"]) and np.isfinite(dm["embarque"]):
                    fb = np.asarray(a["bordo"])
                    f = (fb[1] if fb.ndim == 2 else fb)[int(np.clip(dm["embarque"] // 900, 0, 95))]
                    num, den = num + dm["bordo"], den + dm["bordo"] / f
            if den > 0:
                reg["rede"] = {"ajuste_pct": round((num / den - 1) * 100), "versao": VERSAO}
    else:
        i = int(np.argmax(p))
        reg["melhor_chance"] = round(float(p[i]), 2)
        reg["melhor_sair"] = hhmm(grade[i])
        reg["passos"] = descrever(passos, None)
        esperas = [[x["espera"][0] for x in R.simular(passos, prep, d, [grade[i]], fator, ajustes=ajd[d])[1]] for d in dias]
        med = np.nanmedian(np.array(esperas, dtype=float), axis=0) if esperas else []
        trans = [x for x in passos if x[0] != "andar"]
        if len(med) and np.isfinite(med).any():
            k = int(np.nanargmax(med))
            nome = trans[k][1] if trans[k][0] == "onibus" else trans[k][2]
            reg["aviso"] = (f"Nem saindo 3 horas antes chega a tempo em 9 de 10 dias. A espera pela linha {nome} "
                            f"costuma passar de {round(med[k] / 60)} min: ela tem poucos horários.")
        else:
            reg["aviso"] = "Nem saindo 3 horas antes chega a tempo em 9 de 10 dias."
    return reg


class Pedido(BaseModel):
    origem: list
    destino: list
    chegar: str
    data: str = ""


@app.post("/api/planejar")
def planejar(ped: Pedido, request: Request):
    encaminhado = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    limitar(encaminhado or (request.client.host if request.client else "?"))
    try:
        o, d = [float(x) for x in ped.origem[:2]], [float(x) for x in ped.destino[:2]]
        h, m = map(int, ped.chegar.split(":"))
        dia = date.fromisoformat(ped.data) if ped.data else datetime.now(BRT).date()
    except Exception:
        raise HTTPException(400, "Pedido inválido.")
    for lat, lon in (o, d):
        if not (LIMITE_DF[0] <= lat <= LIMITE_DF[1] and LIMITE_DF[2] <= lon <= LIMITE_DF[3]):
            raise HTTPException(400, "Por enquanto o Calango só conhece o Distrito Federal.")
    alvo = h * 3600 + m * 60
    quando = datetime(dia.year, dia.month, dia.day, h, m, tzinfo=BRT)
    while quando < datetime.now(BRT) + timedelta(minutes=10):
        quando += timedelta(days=7)
    resp = rotas_google(o, d, quando.astimezone(timezone.utc))
    rotas = resp.get("routes", [])
    if not rotas:
        return {"rotas": [], "aviso": "O Google não encontrou rota de transporte público para esse trajeto e horário."}
    chuva = chuva_prevista(o[0], o[1], dia.isoformat(), max(h - 3, 0), h) if dia >= datetime.now(BRT).date() else None
    fator = FATOR_CHUVA if chuva and chuva["mm_max"] >= 5 else 1.0
    unicas, vistas = [], set()
    for r in rotas:
        chave = tuple((p[1], p[4]) if p[0] == "onibus" else (p[0], p[2]) for p in ler_rota(r) if p[0] != "andar")
        if chave not in vistas:
            vistas.add(chave)
            unicas.append(r)
    with TRAVA:
        avaliadas = [r for r in (avaliar_rota(r, dia.isoformat(), alvo, fator) for r in unicas) if r]
    def minutos(hm):
        a, b = hm.split(":")
        return int(a) * 60 + int(b)
    avaliadas.sort(key=lambda r: (not r["recomendada"], bool(r["sem_historico"]),
                                  -minutos(r["nos"]["sair"]) if r["recomendada"] else -r.get("melhor_chance", 0)))
    return {"dia": dia.isoformat(), "tipo_dia": tipo_dia(dia), "chegar": f"{h:02d}:{m:02d}",
            "chuva": chuva, "ajuste_chuva": fator > 1, "rotas": avaliadas, "fonte_rotas": "Rotas: Google",
            "rede": bool(PREV and dia.isoformat() in PREV.dias)}


@app.get("/api/saude")
def saude():
    return {"ok": True, "linhas_processadas": len(R.ciclos), "dias_completos": len(R.dias_completos), "demo": bool(DEMO),
            "previsao_rede": PREV.dias if PREV else [], "versao": VERSAO}


@app.get("/api/demos")
def demos():
    if not DEMO:
        return []
    out = []
    for arq in sorted(Path(DEMO).glob("*.json")):
        p = json.loads(arq.read_text(encoding="utf-8")).get("_pedido")
        if p:
            out.append(p)
    return out


app.mount("/", StaticFiles(directory=AQUI / "static", html=True), name="static")
