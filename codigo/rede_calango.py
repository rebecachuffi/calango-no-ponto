from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd

FERIADOS = {"2026-11-02", "2026-11-15", "2026-11-20", "2026-12-25", "2027-01-01"}
QUANTIS = (0.1, 0.5, 0.9)
J = 96
DIA_UTIL_INI, DIA_UTIL_FIM = 20, 92
VARS = ("tempo", "freq")


def tipo_dia(d: str) -> int:
    if d in FERIADOS:
        return 2
    wd = dt.date.fromisoformat(d).weekday()
    return 0 if wd < 5 else (1 if wd == 5 else 2)


def dias_entre(ini: str, fim: str) -> list[str]:
    a, b = dt.date.fromisoformat(ini), dt.date.fromisoformat(fim)
    return [(a + dt.timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]


def dias_uteis(ini, fim, fora=()):
    return [d for d in dias_entre(ini, fim) if tipo_dia(d) == 0 and d not in fora]


class Base:

    def __init__(self, caminho: str, primeiro_dia: str = "2026-10-28", dias_fora: tuple = ()):
        b = pd.read_csv(caminho, dtype={"linha": str, "seg": np.int32, "dia": str, "slot": np.int16,
                                        "tempo_s": np.float32, "n": np.float32})
        b = b[(b["dia"] >= primeiro_dia) & ~b["dia"].isin(dias_fora)]
        self.dias = dias_entre(primeiro_dia, b["dia"].max())
        b["id"] = b["linha"] + "|" + b["seg"].astype(str)
        self.ids = np.array(sorted(b["id"].unique()))
        pos_id = {k: i for i, k in enumerate(self.ids)}
        pos_dia = {d: i for i, d in enumerate(self.dias)}
        T = len(self.dias) * J
        self.Y = np.full((len(self.ids), T), np.nan, dtype=np.float32)
        self.N = np.zeros((len(self.ids), T), dtype=np.float32)
        for d in dias_fora:
            if d in pos_dia:
                self.N[:, pos_dia[d] * J:(pos_dia[d] + 1) * J] = np.nan
        lin = b["id"].map(pos_id).to_numpy()
        col = b["dia"].map(pos_dia).to_numpy() * J + b["slot"].to_numpy()
        self.Y[lin, col] = b["tempo_s"].to_numpy()
        self.N[lin, col] = b["n"].to_numpy()
        self.tipo = np.repeat([tipo_dia(d) for d in self.dias], J).astype(np.float32)
        self.hora = np.tile(np.arange(J) / 4.0, len(self.dias)).astype(np.float32)
        self.dias_fora = set(dias_fora)
        print(f"{len(self.ids):,} séries, {len(self.dias)} dias ({self.dias[0]} a {self.dias[-1]})")

    def col(self, dia: str) -> int:
        return (dt.date.fromisoformat(dia) - dt.date.fromisoformat(self.dias[0])).days * J

    def matriz(self, var):
        return self.Y if var == "tempo" else self.N

    def cobertura(self, ate: str) -> np.ndarray:
        fim = self.col(ate) + J
        m = np.zeros(fim, bool)
        for i, d in enumerate(self.dias[: fim // J]):
            if tipo_dia(d) == 0 and d not in self.dias_fora:
                m[i * J + DIA_UTIL_INI: i * J + DIA_UTIL_FIM] = True
        return np.isfinite(self.Y[:, :fim][:, m]).mean(axis=1)

    def selecionar(self, ate: str, min_cob: float = 0.3) -> np.ndarray:
        sel = np.where(self.cobertura(ate) >= min_cob)[0]
        print(f"{len(sel):,} de {len(self.ids):,} séries com dado em pelo menos {min_cob:.0%} das janelas (até {ate})")
        return sel

    def entradas(self, linhas, ate_col: int, contexto: int | None = None) -> list[dict]:
        ini = 0 if contexto is None else max(0, ate_col - contexto)
        return [{"target": np.stack([self.Y[i, ini:ate_col], self.N[i, ini:ate_col]]),
                 "past_covariates": {"tipo": self.tipo[ini:ate_col], "hora": self.hora[ini:ate_col]}}
                for i in linhas]

    def entradas_previsao(self, linhas, ate_col, horizonte, contexto=None):
        ent = self.entradas(linhas, ate_col, contexto)
        tipo_f, hora_f = self._futuro(ate_col, horizonte)
        for e in ent:
            e["future_covariates"] = {"tipo": tipo_f, "hora": hora_f}
        return ent

    def _futuro(self, ate_col, horizonte):
        n = len(self.dias) * J
        if ate_col + horizonte <= n:
            return self.tipo[ate_col: ate_col + horizonte], self.hora[ate_col: ate_col + horizonte]
        dia0 = dt.date.fromisoformat(self.dias[0])
        cols = np.arange(ate_col, ate_col + horizonte)
        tipo = np.array([tipo_dia((dia0 + dt.timedelta(days=int(c // J))).isoformat()) for c in cols], np.float32)
        return tipo, (cols % J / 4.0).astype(np.float32)


def ajustar(pipe, base: Base, linhas, ate_dia: str, passos=1000, lr=1e-5, contexto=2048, lote=128, modo="lora", pasta=None):
    from chronos.chronos2.preprocess import from_list_of_dicts
    ate = base.col(ate_dia) + J
    ent = from_list_of_dicts(base.entradas(linhas, ate, contexto), prediction_length=J,
                             known_covariates_names=["tipo", "hora"])
    return pipe.fit(ent, prediction_length=J, finetune_mode=modo, learning_rate=lr, num_steps=passos,
                    batch_size=lote, context_length=contexto, output_dir=pasta)


def prever_chronos(pipe, base: Base, linhas, dia: str, contexto=2048, lote=256, ate_col=None):
    if ate_col is None:
        ate_col = min(base.col(dia), len(base.dias) * J)
    horizonte = base.col(dia) + J - ate_col
    ent = base.entradas_previsao(linhas, ate_col, horizonte, contexto)
    saida = pipe.predict_quantiles(ent, prediction_length=horizonte, quantile_levels=list(QUANTIS), batch_size=lote)
    q = saida[0] if isinstance(saida, tuple) else saida
    arr = np.stack([(x.float().cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)).reshape(2, horizonte, len(QUANTIS))
                    for x in q])
    arr = np.transpose(arr[:, :, -J:, :], (1, 0, 3, 2)).astype(np.float32)
    arr[1] = np.maximum(arr[1], 0)
    return {"tempo": np.sort(arr[0], axis=1), "freq": np.sort(arr[1], axis=1)}


def prever_empirico(base: Base, linhas, dia: str, min_dias: int = 3):
    t = tipo_dia(dia)
    cols = [base.col(d) for d in base.dias if d < dia and tipo_dia(d) == t and d not in base.dias_fora]
    if len(cols) < min_dias:
        cols = [base.col(d) for d in base.dias if d < dia and d not in base.dias_fora]
    saida = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for v in VARS:
            M = base.matriz(v)
            H = np.stack([M[linhas, c: c + J] for c in cols], axis=0)
            q = np.nanquantile(H, QUANTIS, axis=0)
            dia_todo = np.nanquantile(H.transpose(1, 0, 2).reshape(len(linhas), -1), QUANTIS, axis=1)
            q = np.where(np.isfinite(q), q, dia_todo[:, :, None])
            saida[v] = np.transpose(q, (1, 0, 2)).astype(np.float32)
    return saida


def ensemble(*previsoes):
    return {v: np.sort(np.mean(np.stack([p[v] for p in previsoes]), axis=0), axis=1) for v in VARS}


def metricas(prev: np.ndarray, real: np.ndarray, prefixo="") -> dict:
    p = prev[:, :, DIA_UTIL_INI:DIA_UTIL_FIM]
    y = real[:, DIA_UTIL_INI:DIA_UTIL_FIM]
    ok = np.isfinite(y) & np.all(np.isfinite(p), axis=1)
    yv = y[ok]
    perda = 0.0
    for k, q in enumerate(QUANTIS):
        e = yv - p[:, k, :][ok]
        perda += np.sum(np.maximum(q * e, (q - 1) * e))
    r = {prefixo + "WQL": round(float(2 * perda / (len(QUANTIS) * max(np.sum(np.abs(yv)), 1e-9))), 4)}
    if not prefixo:
        dentro = (yv >= p[:, 0, :][ok]) & (yv <= p[:, 2, :][ok])
        r.update({"cobertura_10_90": round(float(dentro.mean()), 3),
                  "abaixo_q90": round(float((yv <= p[:, 2, :][ok]).mean()), 3),
                  "erro_mediana_s": round(float(np.median(np.abs(yv - p[:, 1, :][ok]))), 1), "n": int(ok.sum())})
    return r


def metricas_dia(base, linhas, dia, prev):
    c = base.col(dia)
    return {**metricas(prev["tempo"], base.Y[linhas, c:c + J]),
            **metricas(prev["freq"], base.N[linhas, c:c + J], prefixo="freq_")}


def resumo(por_dia: pd.DataFrame) -> pd.DataFrame:
    vence = por_dia.loc[por_dia.groupby("dia")["WQL"].idxmin(), "modelo"].value_counts()
    g = por_dia.groupby("modelo").apply(lambda x: pd.Series({
        "WQL": np.average(x["WQL"], weights=x["n"]), "freq_WQL": np.average(x["freq_WQL"], weights=x["n"]),
        "cobertura_10_90": np.average(x["cobertura_10_90"], weights=x["n"]),
        "abaixo_q90": np.average(x["abaixo_q90"], weights=x["n"]),
        "dias": x["dia"].nunique()}), include_groups=False).reset_index()
    g["dias_vencidos"] = g["modelo"].map(vence).fillna(0).astype(int)
    return g.sort_values("WQL").round(4).reset_index(drop=True)


def tabela_site(base: Base, linhas, dia: str, prev: dict) -> pd.DataFrame:
    hist = prever_empirico(base, linhas, dia)
    jan = np.arange(DIA_UTIL_INI, DIA_UTIL_FIM)
    ids = base.ids[linhas]
    linha = np.repeat([i.split("|")[0] for i in ids], len(jan))
    seg = np.repeat([int(i.split("|")[1]) for i in ids], len(jan))
    col = {"linha": linha, "seg": seg, "dia": dia, "slot": np.tile(jan, len(ids))}
    for k, q in enumerate(("10", "50", "90")):
        col["t" + q] = np.round(prev["tempo"][:, k, jan].ravel())
    for k, q in enumerate(("10", "50", "90")):
        col["r" + q] = np.round(hist["tempo"][:, k, jan].ravel())
    col["n50"] = np.round(prev["freq"][:, 1, jan].ravel(), 2)
    col["rn50"] = np.round(hist["freq"][:, 1, jan].ravel(), 2)
    return pd.DataFrame(col).dropna(subset=["t50", "r50"])
