#!/usr/bin/env python3
import csv
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

TAM_TRECHO = 2000.0
MAX_BURACO_S = 300
VMAX = 25.0
MAX_TEMPO_S = 2 * 3600


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tempos_da_linha(arq, Ltot, nseg):
    df = pd.read_csv(arq, usecols=["viagem", "t", "u"])
    if df.empty:
        return None
    df["t"] = pd.to_datetime(df["t"]).to_numpy().astype("datetime64[s]").astype("int64")
    df = df.sort_values(["viagem", "t"])
    L = Ltot / nseg
    segs, inis, durs = [], [], []
    for _, v in df.groupby("viagem", sort=False):
        t = v["t"].to_numpy(float)
        u = np.maximum.accumulate(v["u"].to_numpy(float))
        if len(t) < 3 or u[-1] - u[0] < L:
            continue
        k0, k1 = int(np.ceil(u[0] / L)), int(np.floor(u[-1] / L))
        if k1 - k0 < 1:
            continue
        b = np.arange(k0, k1 + 1) * L
        tb = np.interp(b, u, t)
        j = np.clip(np.searchsorted(u, b, side="left"), 1, len(u) - 1)
        ok = (t[j] - t[j - 1]) <= MAX_BURACO_S
        d = np.diff(tb)
        valido = ok[:-1] & ok[1:] & (d >= L / VMAX) & (d <= MAX_TEMPO_S)
        if not valido.any():
            continue
        idx = np.arange(k0, k1)[valido] % nseg
        segs.append(idx)
        inis.append(tb[:-1][valido])
        durs.append(d[valido])
    if not segs:
        return None
    return pd.DataFrame({"seg": np.concatenate(segs), "inicio": np.concatenate(inis),
                         "tempo_s": np.concatenate(durs)})


def main():
    casa = Path.home()
    dados = Path(os.environ.get("CALANGO_DADOS", casa / "onibus" / "dados"))
    proc = dados / "processado"
    if len(sys.argv) > 1:
        proc = Path(sys.argv[1])
    saida = Path(sys.argv[2]) if len(sys.argv) > 2 else casa
    ciclos = json.loads((proc / "ciclos.json").read_text())
    arqs = sorted(proc.glob("trajetorias_*.csv.gz")) or sorted((proc / "trajetorias").glob("trajetorias_*.csv.gz"))
    log(f"{len(arqs)} linhas com trajetórias")
    meta = {}
    destino = saida / "base_trechos.csv.gz"
    parcial = saida / "base_trechos.parcial.csv.gz"
    total = 0
    with gzip.open(parcial, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["linha", "seg", "dia", "slot", "tempo_s", "n"])
        for i, arq in enumerate(arqs, 1):
            linha = arq.name[len("trajetorias_"):-len(".csv.gz")]
            if linha not in ciclos:
                continue
            Ltot = float(ciclos[linha]["Ltot"])
            nseg = max(1, int(round(Ltot / TAM_TRECHO)))
            try:
                r = tempos_da_linha(arq, Ltot, nseg)
            except Exception as e:
                log(f"  {linha}: erro {e}")
                continue
            if r is None:
                continue
            hora = pd.to_datetime(r["inicio"], unit="s")
            r["dia"] = hora.dt.strftime("%Y-%m-%d")
            r["slot"] = hora.dt.hour * 4 + hora.dt.minute // 15
            g = r.groupby(["seg", "dia", "slot"])["tempo_s"].agg(["median", "size"]).reset_index()
            for s, d, sl, med, n in g.itertuples(index=False):
                w.writerow([linha, int(s), d, int(sl), int(round(med)), int(n)])
            total += len(g)
            meta[linha] = {"nseg": nseg, "tam": round(Ltot / nseg, 1), "Ltot": round(Ltot, 1)}
            if i % 25 == 0:
                log(f"  {i}/{len(arqs)} linhas, {total:,} registros")
    parcial.replace(destino)
    (saida / "trechos.json").write_text(json.dumps(meta))
    log(f"PRONTO: {destino} ({destino.stat().st_size / 1e6:.1f} MB, {total:,} registros, {len(meta)} linhas)")


if __name__ == "__main__":
    main()
