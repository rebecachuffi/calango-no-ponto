import pickle
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

TAM_TRECHO = 2000.0
LIM_BORDO = (0.6, 1.8)
LIM_ESPERA = (0.5, 2.0)
VERSOES = ("A", "B", "C", "D", "E")


def nseg(Ltot):
    return max(1, int(round(Ltot / TAM_TRECHO)))


class Previsao:

    def __init__(self, arquivo, ciclos, dias_na_memoria=2):
        num = {c: np.float32 for c in ("t10", "t50", "t90", "r10", "r50", "r90", "n50", "rn50", "q50", "ref")}
        df = pd.read_csv(arquivo, dtype={"linha": "category", "dia": "category", "seg": np.int32, "slot": np.int32, **num})
        if "t50" not in df.columns:
            df = df.rename(columns={"q50": "t50", "ref": "r50"})
        cols_t = [c for c in ("t10", "t50", "t90") if c in df.columns]
        self.tem_quantis = len(cols_t) == 3 and all(c in df.columns for c in ("r10", "r90"))
        self.tem_freq = "n50" in df.columns and "rn50" in df.columns
        self.ciclos = ciclos
        self._max = max(1, int(dias_na_memoria))
        self._cache = OrderedDict()
        self._pasta = None
        grupos = [(str(d), g) for d, g in df.groupby("dia", observed=True)]
        self.dias = sorted(d for d, _ in grupos)
        if len(grupos) > self._max:
            self._pasta = Path(tempfile.mkdtemp(prefix="calango_previsao_"))
        for dia, gd in grupos:
            tab = self._montar(gd)
            if self._pasta is None:
                self._cache[dia] = tab
            else:
                with open(self._pasta / f"{dia}.pkl", "wb") as f:
                    pickle.dump(tab, f, protocol=pickle.HIGHEST_PROTOCOL)
            del tab
        del df, grupos

    def _montar(self, gd):
        tab = {}
        for linha, g in gd.groupby("linha", observed=True):
            linha = str(linha)
            if linha not in self.ciclos:
                continue
            Ltot = float(self.ciclos[linha]["Ltot"])
            n = nseg(Ltot)
            s, j = g["seg"].to_numpy().astype(int), g["slot"].to_numpy().astype(int)
            ok = s < n

            def mat(col):
                m = np.full((n, 96), np.nan, np.float32)
                if col in g.columns:
                    m[s[ok], j[ok]] = g[col].to_numpy(dtype=np.float32)[ok]
                return m
            reg = {"Ltot": Ltot, "t": np.stack([mat("t10"), mat("t50"), mat("t90")]),
                   "r": np.stack([mat("r10"), mat("r50"), mat("r90")])}
            if self.tem_freq:
                reg["n"], reg["rn"] = mat("n50"), mat("rn50")
            tab[linha] = reg
        return tab

    def _dia(self, dia):
        if dia in self._cache:
            self._cache.move_to_end(dia)
            return self._cache[dia]
        if self._pasta is None or dia not in self.dias:
            return {}
        with open(self._pasta / f"{dia}.pkl", "rb") as f:
            tab = pickle.load(f)
        self._cache[dia] = tab
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return tab

    def _reg(self, linha, dia):
        return self._dia(dia).get(linha)

    @staticmethod
    def _pesos(n, tam, pe, dist):
        pesos = np.zeros(n)
        ini, fim = pe, pe + dist
        k = int(np.floor(ini / tam))
        while k * tam < fim:
            sob = min(fim, (k + 1) * tam) - max(ini, k * tam)
            if sob > 0:
                pesos[k % n] += sob / tam
            k += 1
        return pesos

    def bordo(self, linha, pe, dist, dia):
        x = self._reg(linha, dia)
        if x is None or dist <= 0:
            return None
        n = x["t"].shape[1]
        pesos = self._pesos(n, x["Ltot"] / n, pe, dist)
        usar = pesos > 0
        if not usar.any():
            return None
        w = pesos[usar][:, None]
        saida = np.ones((3, 96))
        for q in range(3):
            P, Rf = x["t"][q][usar], x["r"][q][usar]
            ok = np.isfinite(P) & np.isfinite(Rf) & (Rf > 0)
            cobre = (w * ok).sum(axis=0) / w.sum()
            num, den = np.where(ok, w * P, 0).sum(axis=0), np.where(ok, w * Rf, 0).sum(axis=0)
            with np.errstate(all="ignore"):
                f = np.where((cobre >= 0.5) & (den > 0), num / den, 1.0)
            saida[q] = np.where((f >= LIM_BORDO[0]) & (f <= LIM_BORDO[1]), f, 1.0)
        if not self.tem_quantis:
            saida[0] = saida[2] = saida[1]
        return saida if np.any(saida != 1.0) else None

    def espera(self, linha, pe, dia):
        x = self._reg(linha, dia)
        if x is None or "n" not in x:
            return None
        n = x["n"].shape[0]
        k = int(np.floor((pe % x["Ltot"]) / (x["Ltot"] / n))) % n
        prev, hist = x["n"][k], x["rn"][k]
        ok = np.isfinite(prev) & np.isfinite(hist) & (prev >= 0.5) & (hist >= 0.5)
        with np.errstate(all="ignore"):
            f = np.where(ok, hist / prev, 1.0)
        f = np.clip(f, *LIM_ESPERA)
        return f if np.any(f != 1.0) else None

    def fatores(self, linha, pe, dist, dia):
        b = self.bordo(linha, pe, dist, dia)
        return None if b is None else b[1]

    def ajustes(self, R, passos, prep, dia, versao, dias_hist=None):
        if versao == "A":
            return None
        aj = []
        for p, tab in zip(passos, prep):
            enc = R.encaixe(p) if p[0] == "onibus" else None
            if enc is None or tab is None:
                aj.append(None)
                continue
            linha, pe, dist = enc
            b = self.bordo(linha, pe, dist, dia)
            reg = {}
            if b is not None:
                reg["bordo"] = b if versao in ("D", "E") else b[1]
                if versao in ("D", "E"):
                    reg["_tab"] = tab
            if versao in ("C", "E"):
                e = self.espera(linha, pe, dia)
                if e is not None:
                    reg["espera"] = e
            aj.append(reg or None)
        return aj if any(a is not None for a in aj) else None


def ajustes_do_dia(R, ajustes, dia_hist, dias_hist):
    if ajustes is None:
        return None
    saida = []
    for a in ajustes:
        if a is None or "_tab" not in a:
            saida.append(a)
            continue
        u = R.posicao_dia(a["_tab"], dias_hist).get(dia_hist, 0.5)
        b = {k: v for k, v in a.items() if k != "_tab"}
        b["u"] = u
        saida.append(b)
    return saida
