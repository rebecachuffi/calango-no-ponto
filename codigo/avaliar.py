import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import Replay, hhmm, ler_rota, saida_e_chegada_google

ALVO_P = 0.9


def avaliar(pasta, ultimo_treino, saida):
    R = Replay(pasta)
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    linhas, curvas = [], {}
    arquivos = sorted(glob.glob(f"{pasta}/google_avaliacao/*.json")) or sorted(glob.glob(f"{pasta}/google_teste/*.json"))
    for arq in arquivos:
        resp = json.load(open(arq))
        pedido = resp.get("_pedido") or {"nome": Path(arq).stem[16:].replace("_", " ").strip(), "chegar": None}
        for i, rota in enumerate(resp.get("routes", [])):
            passos = ler_rota(rota)
            sg, cg = saida_e_chegada_google(passos)
            alvo = (int(pedido["chegar"][:2]) * 3600 + int(pedido["chegar"][3:5]) * 60) if pedido.get("chegar") \
                else int(np.ceil(cg / 1800) * 1800)
            prep = R.preparar(passos)
            onibus = [p for p in passos if p[0] == "onibus"]
            sem_hist = [p[1] for p, t in zip(passos, prep) if p[0] == "onibus" and (t is None or len(t) < 20)]
            outros = [p[2] for p in passos if p[0] == "outro"]
            dias = R.dias_com_dados(passos, prep)
            treino = [d for d in dias if d <= ultimo_treino]
            teste = [d for d in dias if d > ultimo_treino]
            reg = dict(viagem=pedido["nome"], rota=i, linhas=" > ".join([p[1] for p in onibus] + outros),
                       meta=hhmm(alvo), google_sair=hhmm(sg), google_chegar=hhmm(cg),
                       sem_historico=", ".join(sem_hist), dias_treino=len(treino), dias_teste=len(teste))
            if not onibus or len(treino) < 3:
                reg["obs"] = "sem ônibus com histórico" if not onibus else "poucos dias de treino"
                linhas.append(reg)
                continue
            grade = np.arange(alvo - 180 * 60, alvo + 1, 60)
            cheg = np.array([R.simular(passos, prep, d, grade)[0] for d in treino])
            p_treino = np.mean(np.nan_to_num(cheg, nan=np.inf) <= alvo, axis=0)
            ok = grade[p_treino >= ALVO_P]
            t90 = float(ok.max()) if len(ok) else np.nan
            curvas[(pedido["nome"], i)] = (grade, p_treino)
            reg["nos_sair"] = hhmm(t90)
            reg["min_antes_do_google"] = round((sg - t90) / 60) if t90 == t90 else np.nan
            reg["p_google_treino"] = round(float(np.interp(sg, grade, p_treino)), 2) if grade[0] <= sg <= grade[-1] else np.nan
            if teste:
                cg_teste = np.array([R.simular(passos, prep, d, [sg])[0][0] for d in teste])
                reg["google_a_tempo_teste"] = f"{np.sum(cg_teste <= alvo)}/{len(teste)}"
                reg["google_atraso_mediano_min"] = round(float(np.nanmedian(cg_teste - alvo)) / 60, 1)
                if t90 == t90:
                    cn_teste, det = [], []
                    for d in teste:
                        c, dt = R.simular(passos, prep, d, [t90])
                        cn_teste.append(c[0])
                        det.append([x["espera"][0] for x in dt])
                    cn_teste = np.array(cn_teste)
                    reg["nos_a_tempo_teste"] = f"{np.sum(cn_teste <= alvo)}/{len(teste)}"
                    reg["nos_folga_mediana_min"] = round(float(np.nanmedian(alvo - cn_teste)) / 60, 1)
                    esperas = np.array(det, dtype=float) / 60
                    reg["espera_mediana_por_trecho_min"] = " | ".join(f"{np.nanmedian(c):.0f}" for c in esperas.T)
            linhas.append(reg)
            print(f"{pedido['nome']} [{reg['linhas']}] Google {reg['google_sair']} -> "
                  f"{reg.get('google_a_tempo_teste', '-')} a tempo | nós {reg['nos_sair']} -> {reg.get('nos_a_tempo_teste', '-')}", flush=True)
    tab = pd.DataFrame(linhas)
    tab.to_csv(saida / "avaliacao.csv", index=False)
    with open(saida / "curvas.json", "w") as f:
        json.dump({f"{k[0]}|{k[1]}": [v[0].tolist(), v[1].tolist()] for k, v in curvas.items()}, f)
    return tab, curvas


if __name__ == "__main__":
    avaliar(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "resultados")
