import csv
import gzip
import json
import os
import re
import sys
import time
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import LineString

PASTA = Path(__file__).resolve().parent / "dados"
POR_LINHA = PASTA / "por_linha"
PROC = PASTA / "processado"
BRT = timezone(timedelta(hours=-3))
INICIO = time.monotonic()


def log(msg):
    print(f"[{time.monotonic() - INICIO:6.0f}s] {msg}", flush=True)


VIAGENS = [
    ("Ceilandia Centro -> Esplanada", (-15.8191, -48.1078), (-15.7990, -47.8645), "08:00"),
    ("Taguatinga Centro -> Setor Comercial Sul", (-15.8330, -48.0560), (-15.7985, -47.8890), "08:00"),
    ("Samambaia Sul -> Rodoviaria", (-15.8780, -48.0880), (-15.7939, -47.8828), "07:30"),
    ("Gama -> Esplanada", (-16.0157, -48.0612), (-15.7975, -47.8640), "08:00"),
    ("Santa Maria -> Setor Hospitalar Sul", (-16.0190, -48.0050), (-15.8005, -47.8870), "07:30"),
    ("Recanto das Emas -> Rodoviaria", (-15.9050, -48.0640), (-15.7939, -47.8828), "08:00"),
    ("Sobradinho -> Esplanada", (-15.6530, -47.7900), (-15.7990, -47.8645), "08:00"),
    ("Planaltina -> Rodoviaria", (-15.6200, -47.6520), (-15.7939, -47.8828), "07:30"),
    ("Paranoa -> UnB ICC", (-15.7740, -47.7790), (-15.7634, -47.8697), "08:00"),
    ("Sao Sebastiao -> Rodoviaria", (-15.9030, -47.7750), (-15.7939, -47.8828), "08:00"),
    ("Guara II -> W3 Norte", (-15.8330, -47.9800), (-15.7800, -47.8850), "08:00"),
    ("Aguas Claras -> Esplanada", (-15.8400, -48.0270), (-15.7990, -47.8645), "08:00"),
    ("Asa Norte 412 -> Taguatinga Centro", (-15.7560, -47.8790), (-15.8330, -48.0560), "08:00"),
    ("Ceilandia Centro -> UnB ICC", (-15.8191, -48.1078), (-15.7634, -47.8697), "08:00"),
    ("UnB ICC -> Ceilandia Centro", (-15.7634, -47.8697), (-15.8191, -48.1078), "18:30"),
    ("Esplanada -> Gama", (-15.7975, -47.8640), (-16.0157, -48.0612), "18:30"),
    ("Rodoviaria -> Samambaia Sul", (-15.7939, -47.8828), (-15.8780, -48.0880), "18:30"),
    ("Setor Comercial Sul -> Taguatinga Centro", (-15.7985, -47.8890), (-15.8330, -48.0560), "18:30"),
    ("Esplanada -> Sobradinho", (-15.7990, -47.8645), (-15.6530, -47.7900), "18:30"),
    ("W3 Sul -> Taguatinga Centro", (-15.8135, -47.8985), (-15.8340, -48.0570), "18:30"),
]
CAMPOS = ",".join(["routes.duration", "routes.distanceMeters", "routes.legs.steps.travelMode",
                   "routes.legs.steps.staticDuration", "routes.legs.steps.distanceMeters",
                   "routes.legs.steps.transitDetails"])


def proximo_dia_util():
    d = datetime.now(BRT).date() + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def rotas_google():
    chave = os.environ.get("GOOGLE_MAPS_API_KEY")
    destino = PASTA / "google_avaliacao"
    if destino.exists() and any(destino.glob("*.json")):
        log("1. Rotas do Google já baixadas: pulando")
        return
    if not chave:
        log("1. Sem GOOGLE_MAPS_API_KEY: pulando as rotas do Google.")
        return
    destino.mkdir(exist_ok=True)
    dia = proximo_dia_util()
    log(f"1. Rotas do Google para {dia} ({len(VIAGENS)} viagens)")
    for nome, (la0, lo0), (la1, lo1), chegar in VIAGENS:
        h, m = map(int, chegar.split(":"))
        quando = datetime(dia.year, dia.month, dia.day, h, m, tzinfo=BRT).astimezone(timezone.utc)
        corpo = {"origin": {"location": {"latLng": {"latitude": la0, "longitude": lo0}}},
                 "destination": {"location": {"latLng": {"latitude": la1, "longitude": lo1}}},
                 "travelMode": "TRANSIT", "arrivalTime": quando.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "computeAlternativeRoutes": True, "languageCode": "pt-BR", "regionCode": "BR"}
        try:
            r = requests.post("https://routes.googleapis.com/directions/v2:computeRoutes", json=corpo, timeout=30,
                              headers={"X-Goog-Api-Key": chave, "X-Goog-FieldMask": CAMPOS})
            r.raise_for_status()
            resp = r.json()
            resp["_pedido"] = {"nome": nome, "origem": [la0, lo0], "destino": [la1, lo1], "chegar": chegar, "dia": str(dia)}
            arq = re.sub(r"[^A-Za-z0-9]+", "_", nome).strip("_")
            (destino / f"{datetime.now(BRT):%Y%m%d_%H%M%S}_{arq}.json").write_text(json.dumps(resp, ensure_ascii=False))
            log(f"   {nome}: {len(resp.get('routes', []))} rotas")
        except Exception as e:
            log(f"   {nome}: ERRO {e}")
        time.sleep(0.5)


def linhas_do_google():
    linhas = set()
    for pasta in ("google_teste", "google_avaliacao"):
        for arq in (PASTA / pasta).glob("*.json"):
            for rota in json.loads(arq.read_text(encoding="utf-8")).get("routes", []):
                for leg in rota.get("legs", []):
                    for passo in leg.get("steps", []):
                        td = passo.get("transitDetails", {})
                        linha = td.get("transitLine", {})
                        if linha.get("vehicle", {}).get("type") == "BUS" and linha.get("nameShort"):
                            linhas.add(linha["nameShort"].strip())
    return linhas


PONTOS_CHUVA = {"Plano Piloto": (-15.794, -47.883), "Taguatinga": (-15.833, -48.056), "Ceilandia": (-15.819, -48.108),
                "Samambaia": (-15.878, -48.088), "Gama": (-16.016, -48.061), "Santa Maria": (-16.019, -48.005),
                "Recanto das Emas": (-15.905, -48.064), "Sobradinho": (-15.653, -47.790), "Planaltina": (-15.620, -47.652),
                "Paranoa": (-15.774, -47.779), "Sao Sebastiao": (-15.903, -47.775), "Guara": (-15.833, -47.980),
                "Aguas Claras": (-15.840, -48.027)}


def chuva():
    destino = PASTA / "chuva"
    if destino.exists() and len(list(destino.glob("*.json"))) >= 20:
        log("2. Chuva já baixada: pulando")
        return
    destino.mkdir(exist_ok=True)
    hoje = datetime.now(BRT).date()
    log("2. Chuva por hora (Open-Meteo): observada/analisada e previsões arquivadas")
    for nome, (la, lo) in PONTOS_CHUVA.items():
        arq = re.sub(r"[^A-Za-z0-9]+", "_", nome)
        pedidos = {
            "previsao_arquivada": ("https://historical-forecast-api.open-meteo.com/v1/forecast",
                                   {"latitude": la, "longitude": lo, "start_date": "2026-10-27", "end_date": str(hoje),
                                    "hourly": "precipitation,precipitation_probability", "timezone": "America/Sao_Paulo"}),
            "recente": ("https://api.open-meteo.com/v1/forecast",
                        {"latitude": la, "longitude": lo, "past_days": 31, "forecast_days": 2,
                         "hourly": "precipitation,precipitation_probability", "timezone": "America/Sao_Paulo"}),
        }
        for tipo, (url, params) in pedidos.items():
            try:
                r = requests.get(url, params=params, timeout=60)
                r.raise_for_status()
                (destino / f"{tipo}_{arq}.json").write_text(r.text)
            except Exception as e:
                log(f"   {nome} ({tipo}): ERRO {e}")
        time.sleep(0.3)
    for cod in ("A001", "A045", "A046", "A047", "A042"):
        try:
            r = requests.get(f"https://apitempo.inmet.gov.br/estacao/2026-10-27/{hoje}/{cod}", timeout=60)
            if r.ok and r.text.strip().startswith("["):
                (destino / f"inmet_{cod}.json").write_text(r.text)
            else:
                log(f"   INMET {cod}: resposta {r.status_code} (seguindo sem)")
        except Exception as e:
            log(f"   INMET {cod}: ERRO {e} (seguindo sem)")
    log(f"   chuva: {len(list(destino.glob('*.json')))} arquivos")


COLUNAS = ["datalocal", "prefixo", "linha", "lat", "lon", "velocidade"]
LOTE = 100_000


def separar_por_linha():
    ontem = str(datetime.now(BRT).date() - timedelta(days=1))
    marca = POR_LINHA / "_feito_ate.txt"
    if marca.exists() and marca.read_text().strip() == ontem:
        log(f"3. Posições já separadas até {ontem}: pulando")
        return
    arquivos = [a for a in sorted((PASTA / "posicoes").glob("posicoes_*.csv.gz"))
                if a.name.split("_")[-1][:10] <= ontem]
    POR_LINHA.mkdir(exist_ok=True)
    for velho in POR_LINHA.glob("*.csv.gz"):
        velho.unlink()
    log(f"3. Separando {len(arquivos)} dias de posições por linha (até {ontem})")
    criados = set()

    def gravar(buf):
        for linha, linhas in buf.items():
            nome = re.sub(r"[^0-9A-Za-z.]", "_", linha)
            with gzip.open(POR_LINHA / f"{nome}.csv.gz", "at", newline="", encoding="utf-8", compresslevel=3) as fh:
                w = csv.writer(fh)
                if nome not in criados:
                    w.writerow(COLUNAS)
                    criados.add(nome)
                w.writerows(linhas)
        buf.clear()

    for n, arq in enumerate(arquivos, 1):
        buf, total = {}, 0
        try:
            with gzip.open(arq, "rt", encoding="utf-8", newline="") as f:
                leitor = csv.reader(f)
                cab = next(leitor)
                idx = [cab.index(c) for c in COLUNAS]
                col = cab.index("linha")
                for r in leitor:
                    if len(r) <= max(idx) or not r[col]:
                        continue
                    buf.setdefault(r[col], []).append([r[i] for i in idx])
                    total += 1
                    if total >= LOTE:
                        gravar(buf)
                        total = 0
        except (EOFError, gzip.BadGzipFile, OSError):
            pass
        gravar(buf)
        log(f"   [{n}/{len(arquivos)}] {arq.name}  ({len(criados)} linhas até agora)")
    marca.write_text(ontem)


para_utm = Transformer.from_crs("EPSG:4326", "EPSG:31983", always_xy=True)
PASSO, RAIO, VMAX, RECUO_MAX, NOVA = 10, 80, 25, 150, 1000
FOLGA_S = 15 * 60


def geometria(t):
    g = t["GeoLinhas"]
    if isinstance(g, str):
        g = json.loads(g)
    coords = g["coordinates"]
    if g["type"] == "MultiLineString":
        coords = [c for parte in coords for c in parte]
    x, y = para_utm.transform(*np.array(coords, dtype=float).T)
    return LineString(np.column_stack([x, y]))


class Tracado:
    def __init__(self, geom):
        self.L = geom.length
        self.ss = np.arange(0, self.L, PASSO)
        self.xy = shapely.get_coordinates(shapely.line_interpolate_point(geom, self.ss))
        self.arvore = cKDTree(self.xy)

    def candidatas(self, x, y, raio=RAIO):
        out = []
        for idx, px, py in zip(self.arvore.query_ball_point(np.column_stack([x, y]), raio), x, y):
            if not idx:
                out.append(None)
                continue
            idx = np.sort(idx)
            d = np.hypot(self.xy[idx, 0] - px, self.xy[idx, 1] - py)
            grupos = np.split(np.arange(len(idx)), np.flatnonzero(np.diff(idx) > 3) + 1)
            melhor = np.array([g[d[g].argmin()] for g in grupos])
            out.append((self.ss[idx[melhor]], d[melhor]))
        return out


def casar(t, cand, Ltot):
    n = len(t)
    custo = cand[0][1].copy()
    volta, nova_em, anda_em = [], [], []
    for i in range(1, n):
        s0, s1 = cand[i - 1][0], cand[i][0]
        D = np.mod(s1[None, :] - s0[:, None] + RECUO_MAX, Ltot) - RECUO_MAX
        ok = D <= VMAX * (t[i] - t[i - 1]) + 200
        total = custo[:, None] + np.where(ok, np.maximum(-D, 0), NOVA)
        bp = total.argmin(0)
        col = np.arange(len(s1))
        volta.append(bp)
        nova_em.append(~ok[bp, col])
        anda_em.append(D[bp, col])
        custo = total[bp, col] + cand[i][1]
    j = int(custo.argmin())
    s, nova, anda = np.empty(n), np.zeros(n, bool), np.zeros(n)
    for i in range(n - 1, -1, -1):
        s[i] = cand[i][0][j]
        if i > 0:
            nova[i], anda[i] = nova_em[i - 1][j], anda_em[i - 1][j]
            j = volta[i - 1][j]
    nova[0] = True
    return s, nova, anda


def processar_linha(linha, tracados_linha):
    formas = {str(t["Sentido"]).upper(): Tracado(geometria(t)) for t in tracados_linha}
    ordem = sorted(formas, key=lambda k: {"IDA": 0, "VOLTA": 1}.get(k, 2))
    inicio = np.cumsum([0.0] + [formas[k].L for k in ordem[:-1]])
    Ltot = float(sum(formas[k].L for k in ordem))
    ciclo = {"ordem": ordem, "inicio": inicio.tolist(), "comprimento": [formas[k].L for k in ordem], "Ltot": Ltot}

    nome = re.sub(r"[^0-9A-Za-z.]", "_", linha)
    df = pd.read_csv(POR_LINHA / f"{nome}.csv.gz", usecols=["datalocal", "prefixo", "lat", "lon"],
                     dtype={"datalocal": str, "prefixo": str, "lat": "float64", "lon": "float64"})
    df = df[df["datalocal"] != "datalocal"]
    df["t"] = pd.to_datetime(df["datalocal"], errors="coerce")
    df = df.dropna(subset=["t", "lat", "lon"]).drop_duplicates(["prefixo", "datalocal"])
    df = df.sort_values(["prefixo", "t"]).reset_index(drop=True)
    info = {"linha": linha, "posicoes": len(df), "Ltot_km": round(Ltot / 1000, 1)}
    if df.empty:
        return info, None, ciclo
    x, y = para_utm.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    t = df["t"].to_numpy("datetime64[s]").astype("int64")
    pref = df["prefixo"].to_numpy()
    quebra = np.r_[True, (pref[1:] != pref[:-1]) | (np.diff(t) > FOLGA_S)]
    bloco = np.cumsum(quebra)
    s_out, nova_out, anda_out, manter = [], [], [], np.zeros(len(df), bool)
    for b in np.unique(bloco):
        ix = np.flatnonzero(bloco == b)
        por_parte = [formas[k].candidatas(x[ix], y[ix]) for k in ordem]
        cand, dentro = [], []
        for i in range(len(ix)):
            ss = [c[i][0] + off for c, off in zip(por_parte, inicio) if c[i] is not None]
            dd = [c[i][1] for c in por_parte if c[i] is not None]
            dentro.append(bool(ss))
            if ss:
                cand.append((np.concatenate(ss), np.concatenate(dd)))
        dentro = np.array(dentro)
        if dentro.sum() < 2:
            continue
        s, nova, anda = casar(t[ix][dentro], cand, Ltot)
        manter[ix[dentro]] = True
        s_out.append(s); nova_out.append(nova); anda_out.append(anda)
    info["fora_do_tracado_%"] = round(100 * (1 - manter.mean()), 1)
    if not s_out:
        return info, None, ciclo
    d = df.loc[manter, ["prefixo", "t"]].copy()
    s, nova, anda = np.concatenate(s_out), np.concatenate(nova_out), np.concatenate(anda_out)
    d["viagem"] = d["prefixo"] + "_" + np.cumsum(nova).astype(str)
    d["u"] = np.where(nova, s, anda)
    d["u"] = d.groupby("viagem")["u"].cumsum()
    d["u"] = d.groupby("viagem")["u"].cummax().round(0)
    tam = d.groupby("viagem")["u"].agg(lambda v: v.max() - v.min())
    d = d[d["viagem"].map(tam) >= 2000]
    info["viagens"] = d["viagem"].nunique()
    info["dias"] = d["t"].dt.date.nunique()
    return info, d[["viagem", "prefixo", "t", "u"]], ciclo


def processar(linhas, tracados, rotulo, refazer=False):
    PROC.mkdir(exist_ok=True)
    arq_ciclos, arq_resumo = PROC / "ciclos.json", PROC / "resumo_linhas.csv"
    ciclos = json.loads(arq_ciclos.read_text()) if arq_ciclos.exists() else {}
    resumo = pd.read_csv(arq_resumo, dtype={"linha": str}).to_dict("records") if arq_resumo.exists() else []
    if refazer:
        resumo = [r for r in resumo if r["linha"] not in set(linhas)]
    feitas = {r["linha"] for r in resumo}
    pendentes = [l for l in linhas if l not in feitas]
    log(f"{rotulo}: {len(pendentes)} linhas para processar")
    for n, linha in enumerate(pendentes, 1):
        tl = tracados.get(linha)
        nome = re.sub(r"[^0-9A-Za-z.]", "_", linha)
        if not tl or not (POR_LINHA / f"{nome}.csv.gz").exists():
            resumo.append({"linha": linha, "obs": "sem traçado ou sem posições"})
            continue
        try:
            info, traj, ciclo = processar_linha(linha, tl)
            if traj is not None:
                traj.to_csv(PROC / f"trajetorias_{nome}.csv.gz", index=False)
            ciclos[linha] = ciclo
            resumo.append(info)
            log(f"   [{n}/{len(pendentes)}] {linha}: {info.get('viagens', 0)} viagens em {info.get('dias', 0)} dias")
        except Exception as e:
            resumo.append({"linha": linha, "obs": f"erro: {e}"})
            log(f"   [{n}/{len(pendentes)}] {linha}: ERRO {e}")
        if n % 10 == 0 or n == len(pendentes):
            arq_ciclos.write_text(json.dumps(ciclos))
            pd.DataFrame(resumo).to_csv(arq_resumo, index=False)


def montar_pacote(linhas, tracados):
    destino = Path.home() / "pacote_claude.zip"
    ciclos = json.loads((PROC / "ciclos.json").read_text())
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for linha in linhas:
            nome = re.sub(r"[^0-9A-Za-z.]", "_", linha)
            arq = PROC / f"trajetorias_{nome}.csv.gz"
            if arq.exists():
                z.write(arq, f"trajetorias/{arq.name}")
        z.writestr("ciclos.json", json.dumps({l: ciclos[l] for l in linhas if l in ciclos}))
        z.writestr("tracados.json", json.dumps([t for l in linhas for t in tracados.get(l, [])], ensure_ascii=False))
        z.write(PROC / "resumo_linhas.csv", "resumo_linhas.csv")
        if (PASTA / "coleta_log.csv").exists():
            z.write(PASTA / "coleta_log.csv", "coleta_log.csv")
        for pasta in ("google_teste", "google_avaliacao", "chuva"):
            for arq in (PASTA / pasta).glob("*.json"):
                z.write(arq, f"{pasta}/{arq.name}")
        horario = PASTA / "estaticos" / "horario.json"
        if horario.exists():
            hs = [h for h in json.loads(horario.read_text(encoding="utf-8")) if str(h.get("numero", "")).strip() in linhas]
            z.writestr("horarios.json", json.dumps(hs, ensure_ascii=False))
    log(f"5. PACOTE PRONTO: {destino} ({destino.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else ""
    refazer = modo in ("avaliacao", "completo")
    rotas_google()
    if refazer:
        for velho in (PASTA / "chuva").glob("*.json"):
            velho.unlink()
    chuva()
    separar_por_linha()
    tracados = {}
    for t in json.loads((PASTA / "estaticos" / "espaciais.json").read_text(encoding="utf-8")):
        tracados.setdefault(str(t["Numero"]).strip(), []).append(t)
    prioridade = sorted(linhas_do_google())
    log(f"   {len(prioridade)} linhas aparecem nas rotas do Google")
    processar(prioridade, tracados, "4. Linhas das rotas do Google", refazer=refazer)
    montar_pacote(prioridade, tracados)
    if modo == "avaliacao":
        log("PRONTO (modo avaliação).")
        sys.exit(0)
    todas = sorted(set(tracados) - set(prioridade))
    processar(todas, tracados, "6. Demais linhas (para o site)", refazer=refazer)
    if modo == "completo":
        import subprocess
        base = Path.home() / "calango" / "montar_base.py"
        log("7. Montando a base de treino da rede")
        subprocess.run([sys.executable, str(base)], check=False,
                       env={**os.environ, "CALANGO_DADOS": str(PASTA)})
    log("TUDO PRONTO.")
