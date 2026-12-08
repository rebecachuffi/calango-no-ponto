#!/usr/bin/env python3
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from previsao import VERSOES, Previsao, ajustes_do_dia
from replay import Replay, hhmm, ler_rota, saida_e_chegada_google, tipo_dia

ALVO_P = 0.9


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - m, c + m)


def main(pacote, arq_prev, saida="comparacao"):
    R = Replay(pacote)
    P = Previsao(arq_prev, R.ciclos)
    dias_teste = [d for d in P.dias if d in R.dias_completos and tipo_dia(d) == "útil"]
    print("dias de teste:", dias_teste)
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    regs = []
    for arq in sorted(glob.glob(f"{pacote}/google_avaliacao/*.json")):
        resp = json.load(open(arq))
        ped = resp["_pedido"]
        alvo = int(ped["chegar"][:2]) * 3600 + int(ped["chegar"][3:5]) * 60
        rotas = []
        for rota in resp.get("routes", []):
            passos = ler_rota(rota)
            if not any(p[0] == "onibus" for p in passos):
                continue
            prep = R.preparar(passos)
            sem = any(p[0] == "onibus" and t is None for p, t in zip(passos, prep))
            rotas.append((passos, prep, sem, R.dias_com_dados(passos, prep)))
        if not rotas:
            continue
        sg0 = saida_e_chegada_google(rotas[0][0])[0]
        grade = np.arange(alvo - 180 * 60, alvo + 1, 60)
        for D in dias_teste:
            passos0, prep0, _, dias0 = rotas[0]
            g_ok = None
            if D in dias0:
                cg = R.simular(passos0, prep0, D, [sg0])[0][0]
                g_ok = bool(cg <= alvo)
            regs.append({"viagem": ped["nome"], "dia": D, "versao": "Google", "a_tempo": g_ok,
                         "min_antes_google": 0, "brier": np.nan, "recomendou": g_ok is not None})
            for V in VERSOES:
                melhor = None
                for passos, prep, sem, dias in rotas:
                    hist = [d for d in dias if d < D]
                    if len(hist) < 3 or D not in dias:
                        continue
                    aj = P.ajustes(R, passos, prep, D, V)
                    cheg = np.array([R.simular(passos, prep, d, grade, ajustes=ajustes_do_dia(R, aj, d, hist))[0]
                                     for d in hist])
                    p = np.mean(np.nan_to_num(cheg, nan=np.inf) <= alvo, axis=0)
                    ok = grade[p >= ALVO_P]
                    if not len(ok):
                        continue
                    chave = (not sem, float(ok.max()))
                    if melhor is None or chave > melhor[0]:
                        melhor = (chave, passos, prep, grade, p)
                if melhor is None:
                    regs.append({"viagem": ped["nome"], "dia": D, "versao": V, "a_tempo": None,
                                 "min_antes_google": np.nan, "brier": np.nan, "recomendou": False})
                    continue
                (_, t90), passos, prep, grade_, p = melhor
                real = R.simular(passos, prep, D, grade_)[0]
                a_tempo = bool(real[grade_ == t90][0] <= alvo)
                janela = (grade_ >= t90 - 1800) & (grade_ <= t90 + 1800)
                brier = float(np.mean((p[janela] - (np.nan_to_num(real[janela], nan=np.inf) <= alvo)) ** 2))
                regs.append({"viagem": ped["nome"], "dia": D, "versao": V, "a_tempo": a_tempo,
                             "min_antes_google": round((sg0 - t90) / 60), "brier": brier, "recomendou": True,
                             "sair": hhmm(t90)})
        print(ped["nome"], "ok", flush=True)
    tab = pd.DataFrame(regs)
    tab.to_csv(saida / "comparacao_versoes_detalhe.csv", index=False)
    linhas = []
    for V in ("Google",) + VERSOES:
        t = tab[(tab["versao"] == V) & tab["recomendou"]]
        k, n = int(t["a_tempo"].sum()), len(t)
        lo, hi = wilson(k, n)
        linhas.append({"versão": V, "partidas": n, "a_tempo_%": round(100 * k / n, 1) if n else np.nan,
                       "IC95_%": f"{100 * lo:.0f} a {100 * hi:.0f}" if n else "",
                       "min_antes_google_mediana": t["min_antes_google"].median() if V != "Google" else 0,
                       "brier": round(t["brier"].mean(), 4) if V != "Google" else np.nan,
                       "sem_recomendacao": int((~tab[tab["versao"] == V]["recomendou"]).sum())})
    res = pd.DataFrame(linhas)
    res.to_csv(saida / "comparacao_versoes.csv", index=False)
    print(res.to_string(index=False))
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "comparacao")
