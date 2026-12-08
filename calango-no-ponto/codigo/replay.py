import csv
import json
import re
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import LineString

para_utm = Transformer.from_crs("EPSG:4326", "EPSG:31983", always_xy=True)
PASSO = 10
MAX_BURACO_S = 300
ESPERA_MAX_S = 2 * 3600
SAIDA_DO_PONTO = 50
FERIADOS = {"2026-11-02", "2026-11-15", "2026-11-20", "2026-12-25", "2027-01-01"}
MAX_LINHAS_EM_MEMORIA = 40


def tipo_dia(d):
    d = pd.Timestamp(d)
    if d.strftime("%Y-%m-%d") in FERIADOS or d.weekday() == 6:
        return "domingo/feriado"
    return "sábado" if d.weekday() == 5 else "útil"


def intervalo_suposto(segundos_do_dia):
    h = segundos_do_dia / 3600
    return 6 * 60 if (6 <= h < 9 or 17 <= h < 20) else 12 * 60


def geometria(t):
    g = t["GeoLinhas"]
    if isinstance(g, str):
        g = json.loads(g)
    coords = g["coordinates"]
    if g["type"] == "MultiLineString":
        coords = [c for parte in coords for c in parte]
    x, y = para_utm.transform(*np.array(coords, dtype=float).T)
    return LineString(np.column_stack([x, y]))


def interpolar(t, u, alvos):
    i = np.searchsorted(u, alvos, side="left")
    ok = (i > 0) & (i < len(u))
    i = np.clip(i, 1, len(u) - 1)
    ok &= (t[i] - t[i - 1]) <= MAX_BURACO_S
    du = u[i] - u[i - 1]
    frac = np.where(du > 0, (alvos - u[i - 1]) / np.where(du > 0, du, 1), 0)
    return t[i - 1] + frac * (t[i] - t[i - 1]), ok


class Linha:

    def __init__(self, nome, ciclo, tracados, arq_traj):
        self.nome, self.ciclo, self.Ltot = nome, ciclo, ciclo["Ltot"]
        por_sentido = {str(t["Sentido"]).upper(): geometria(t) for t in tracados}
        ss_todos, xy_todos = [], []
        for k, off in zip(ciclo["ordem"], ciclo["inicio"]):
            g = por_sentido[k]
            ss = np.arange(0, g.length, PASSO)
            xy_todos.append(shapely.get_coordinates(shapely.line_interpolate_point(g, ss)))
            ss_todos.append(ss + off)
        self.ss, self.xy = np.concatenate(ss_todos), np.vstack(xy_todos)
        self.arvore = cKDTree(self.xy)
        self.arq_traj = arq_traj
        self._viagens = None
        self.taxa_completos = np.nan

    def candidatas(self, lat, lon, raio=150):
        x, y = para_utm.transform(lon, lat)
        idx = np.sort(self.arvore.query_ball_point([x, y], raio))
        if len(idx) == 0:
            return []
        d = np.hypot(self.xy[idx, 0] - x, self.xy[idx, 1] - y)
        grupos = np.split(np.arange(len(idx)), np.flatnonzero(np.diff(idx) > 3) + 1)
        return [(self.ss[idx[g[d[g].argmin()]]], d[g].min()) for g in grupos]

    def encaixar_trecho(self, emb, des):
        ce, cd = self.candidatas(*emb), self.candidatas(*des)
        opcoes = [((pd_ - pe) % self.Ltot, pe, de + dd) for pe, de in ce for pd_, dd in cd if (pd_ - pe) % self.Ltot > 0]
        if not opcoes:
            return None
        dist, pe, _ = min(opcoes)
        return pe, dist

    @property
    def viagens(self):
        if self._viagens is None:
            tr = pd.read_csv(self.arq_traj, dtype={"viagem": str, "prefixo": str}, usecols=["viagem", "t", "u"])
            tr["t"] = pd.to_datetime(tr["t"])
            tr = tr.sort_values(["viagem", "t"])
            t = tr["t"].to_numpy("datetime64[s]").astype("int64")
            u = tr["u"].to_numpy(float)
            cortes = np.flatnonzero(tr["viagem"].to_numpy()[1:] != tr["viagem"].to_numpy()[:-1]) + 1
            self._viagens = list(zip(np.split(t, cortes), np.split(u, cortes)))
        return self._viagens

    def tabela_trecho(self, pe, dist):
        completos, so_embarque = [], []
        for t, u in self.viagens:
            if len(u) < 2:
                continue
            ks = np.arange(np.floor((u[0] - pe) / self.Ltot), np.floor((u[-1] - pe) / self.Ltot) + 1)
            alvo_e = pe + ks * self.Ltot + min(SAIDA_DO_PONTO, dist / 2)
            alvo_d = pe + ks * self.Ltot + dist
            m = (alvo_e > u[0]) & (alvo_e <= u[-1])
            if not m.any():
                continue
            te, ok_e = interpolar(t, u, alvo_e[m])
            td, ok_d = interpolar(t, u, alvo_d[m])
            ok_d &= (alvo_d[m] <= u[-1]) & (td > te)
            completos.append(np.column_stack([te[ok_e & ok_d], td[ok_e & ok_d]]))
            so_embarque.append(te[ok_e & ~ok_d])
        if not completos:
            return None
        c = np.vstack(completos)
        c = c[np.argsort(c[:, 0])]
        so = np.concatenate(so_embarque) if so_embarque else np.empty(0)
        self.ultimos_completos = c
        self.taxa_completos = len(c) / max(len(c) + len(so), 1)
        if len(c) < 20 or self.taxa_completos < 0.5:
            return None
        bordo = c[:, 1] - c[:, 0]
        lo = np.searchsorted(c[:, 0], so - 2700)
        hi = np.searchsorted(c[:, 0], so + 2700)
        est = np.array([np.median(bordo[a:b]) if b - a >= 2 else np.nan for a, b in zip(lo, hi)])
        im = np.column_stack([so, so + est])[~np.isnan(est)] if len(so) else np.empty((0, 2))
        p = np.vstack([c, im])
        return p[np.argsort(p[:, 0])]


def segundos(txt):
    return float(str(txt).rstrip("s") or 0)


def hora_local(iso_utc):
    t = datetime.strptime(iso_utc.replace("Z", "")[:19], "%Y-%m-%dT%H:%M:%S") - timedelta(hours=3)
    return t.hour * 3600 + t.minute * 60 + t.second


def ler_rota(rota):
    passos = []
    for s in rota["legs"][0]["steps"]:
        td = s.get("transitDetails")
        if not td:
            if passos and passos[-1][0] == "andar":
                passos[-1] = ("andar", passos[-1][1] + segundos(s.get("staticDuration", "0s")))
            else:
                passos.append(("andar", segundos(s.get("staticDuration", "0s"))))
            continue
        sd, tl = td["stopDetails"], td["transitLine"]
        ll = lambda p: (p["location"]["latLng"]["latitude"], p["location"]["latLng"]["longitude"])
        partida, chegada = hora_local(sd["departureTime"]), hora_local(sd["arrivalTime"])
        if tl["vehicle"]["type"] == "BUS" and tl.get("nameShort"):
            passos.append(("onibus", tl["nameShort"].strip(), ll(sd["departureStop"]), ll(sd["arrivalStop"]),
                           (sd["departureStop"].get("name", ""), sd["arrivalStop"].get("name", "")), partida, chegada))
        else:
            nome = tl.get("nameShort") or tl.get("name", "")
            passos.append(("outro", tl["vehicle"]["type"], nome, partida, chegada))
    return passos


def saida_e_chegada_google(passos):
    andar_antes = 0
    for p in passos:
        if p[0] == "andar":
            andar_antes += p[1]
        else:
            break
    primeiro = next(p for p in passos if p[0] != "andar")
    ultimo = [p for p in passos if p[0] != "andar"][-1]
    andar_depois = sum(p[1] for p in passos[passos.index(ultimo) + 1:] if p[0] == "andar")
    return primeiro[-2] - andar_antes, ultimo[-1] + andar_depois


class Replay:

    def __init__(self, pasta=None, ciclos=None, tracados=None, pasta_traj=None, coleta_log=None):
        if pasta is not None:
            pasta = Path(pasta)
            ciclos, tracados, pasta_traj = pasta / "ciclos.json", pasta / "tracados.json", pasta / "trajetorias"
            coleta_log = coleta_log or pasta / "coleta_log.csv"
        self.ciclos = json.loads(Path(ciclos).read_text())
        self.tracados = {}
        for t in json.loads(Path(tracados).read_text(encoding="utf-8")):
            self.tracados.setdefault(str(t["Numero"]).strip(), []).append(t)
        self.pasta_traj = Path(pasta_traj)
        self.coleta_log = Path(coleta_log) if coleta_log else None
        self.linhas = OrderedDict()
        self.tabelas, self.encaixes, self._posicoes = {}, {}, {}
        self._dias_completos = None

    @property
    def dias_completos(self):
        if self._dias_completos is None:
            if self.coleta_log and self.coleta_log.exists():
                ok = {}
                with open(self.coleta_log, newline="", encoding="utf-8") as f:
                    for r in csv.reader(f):
                        if not r or not r[0][:1].isdigit() or len(r) < 4:
                            continue
                        dia, h = r[0][:10], r[0][11:16]
                        if "05:30" <= h <= "22:30" and r[3] not in ("", "0"):
                            ok[dia] = ok.get(dia, 0) + 1
                esperado = 17 * 120
                self._dias_completos = {d for d, n in ok.items() if n >= 0.8 * esperado}
            else:
                ini, fim = {}, {}
                for arq in self.pasta_traj.glob("trajetorias_*.csv.gz"):
                    t = pd.to_datetime(pd.read_csv(arq, usecols=["t"])["t"])
                    for d, g in t.groupby(t.dt.strftime("%Y-%m-%d")):
                        h = g.dt.hour + g.dt.minute / 60
                        ini[d], fim[d] = min(ini.get(d, 24), h.min()), max(fim.get(d, 0), h.max())
                self._dias_completos = {d for d in ini if ini[d] <= 5.5 and fim[d] >= 22.5}
        return self._dias_completos

    def linha(self, nome):
        if nome in self.linhas:
            self.linhas.move_to_end(nome)
            return self.linhas[nome]
        arq = self.pasta_traj / f"trajetorias_{re.sub(r'[^0-9A-Za-z.]', '_', nome)}.csv.gz"
        ok = nome in self.ciclos and nome in self.tracados and arq.exists()
        try:
            self.linhas[nome] = Linha(nome, self.ciclos[nome], self.tracados[nome], arq) if ok else None
        except KeyError:
            self.linhas[nome] = None
        while len(self.linhas) > MAX_LINHAS_EM_MEMORIA:
            self.linhas.popitem(last=False)
        return self.linhas[nome]

    def preparar(self, passos):
        prep = []
        for p in passos:
            if p[0] != "onibus":
                prep.append(None)
                continue
            chave = (p[1], tuple(np.round(p[2], 5)), tuple(np.round(p[3], 5)))
            if chave not in self.tabelas:
                ln = self.linha(p[1])
                enc = ln.encaixar_trecho(p[2], p[3]) if ln else None
                self.tabelas[chave] = ln.tabela_trecho(*enc) if enc else None
                self.encaixes[chave] = (p[1], enc[0], enc[1]) if enc else None
            prep.append(self.tabelas[chave])
        return prep

    def encaixe(self, p):
        if p[0] != "onibus":
            return None
        return self.encaixes.get((p[1], tuple(np.round(p[2], 5)), tuple(np.round(p[3], 5))))

    def posicao_dia(self, tab, dias):
        chave = (id(tab), tuple(dias))
        if chave in self._posicoes:
            return self._posicoes[chave]
        dt_ = pd.to_datetime(tab[:, 0], unit="s")
        dia_txt = dt_.strftime("%Y-%m-%d").to_numpy()
        hora = dt_.hour.to_numpy()
        bordo = tab[:, 1] - tab[:, 0]
        noshist = np.isin(dia_txt, list(dias))
        med = pd.Series(bordo[noshist]).groupby(hora[noshist]).median()
        razao = bordo / med.reindex(hora).to_numpy()
        por_dia = pd.Series(razao[noshist]).groupby(dia_txt[noshist]).median().dropna()
        u = ((por_dia.rank(method="average") - 0.5) / len(por_dia)).to_dict() if len(por_dia) else {}
        self._posicoes[chave] = u
        return u

    def simular(self, passos, prep, dia, saidas, fator_bordo=1.0, fatores_trecho=None, ajustes=None):
        if ajustes is None and fatores_trecho is not None:
            ajustes = [None if f is None else {"bordo": f} for f in fatores_trecho]
        base = np.datetime64(dia + "T00:00:00", "s").astype("int64")
        relogio = base + np.asarray(saidas, float)
        detalhes = []
        for k, (p, tab) in enumerate(zip(passos, prep)):
            if p[0] == "andar":
                relogio = relogio + p[1]
                continue
            if tab is None:
                partida_g = base + p[-2]
                h = np.array([intervalo_suposto(r - base) if r == r else 600 for r in relogio])
                prox = partida_g + np.ceil((relogio - partida_g) / h) * h
                bordo = (p[-1] - p[-2]) * fator_bordo
                detalhes.append({"espera": prox - relogio, "bordo": np.full_like(relogio, bordo),
                                 "embarque": prox - base, "desembarque": prox + bordo - base, "suposto": True})
                relogio = prox + bordo
                continue
            i = np.searchsorted(tab[:, 0], np.nan_to_num(relogio, nan=np.inf))
            ok = (i < len(tab)) & ~np.isnan(relogio)
            i = np.minimum(i, len(tab) - 1)
            emb = tab[i, 0]
            bordo_hist = tab[i, 1] - tab[i, 0]
            aj = ajustes[k] if ajustes is not None else None
            if aj is not None and aj.get("espera") is not None:
                jan_c = np.clip((np.nan_to_num(relogio - base, nan=0) // 900).astype(int), 0, 95)
                emb = relogio + (emb - relogio) * aj["espera"][jan_c]
            f = fator_bordo
            if aj is not None and aj.get("bordo") is not None:
                janela = np.clip((np.nan_to_num(emb - base, nan=0) // 900).astype(int), 0, 95)
                fb = np.asarray(aj["bordo"])
                if fb.ndim == 2:
                    u = aj.get("u", 0.5)
                    fq = fb[:, janela]
                    f = fator_bordo * np.array([np.interp(u, (0.1, 0.5, 0.9), fq[:, j]) for j in range(fq.shape[1])])
                else:
                    f = fator_bordo * fb[janela]
            des = emb + bordo_hist * f
            ok &= (emb - relogio) <= ESPERA_MAX_S
            detalhes.append({"espera": np.where(ok, emb - relogio, np.nan), "bordo": np.where(ok, des - emb, np.nan),
                             "embarque": np.where(ok, emb - base, np.nan), "desembarque": np.where(ok, des - base, np.nan),
                             "suposto": False})
            relogio = np.where(ok, des, np.nan)
        return relogio - base, detalhes

    def dias_com_dados(self, passos, prep, tipo="útil", aceitar_so_suposicao=False):
        conj = None
        for p, tab in zip(passos, prep):
            if p[0] == "onibus" and tab is not None and len(tab):
                d = set(pd.to_datetime(tab[:, 0], unit="s").strftime("%Y-%m-%d"))
                conj = d if conj is None else conj & d
        if conj is None:
            if not aceitar_so_suposicao:
                return []
            conj = set(self.dias_completos)
        return sorted(d for d in conj if tipo_dia(d) == tipo and d in self.dias_completos)


def hhmm(s):
    if s != s:
        return "--:--"
    s = int(round(s)) % 86400
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}"
