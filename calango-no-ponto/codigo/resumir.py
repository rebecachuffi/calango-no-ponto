import sys

import pandas as pd


def frac(s):
    a = s.dropna().str.split("/", expand=True).astype(int)
    return a[0].sum(), a[1].sum()


def resumir(pasta):
    t = pd.read_csv(f"{pasta}/avaliacao.csv")
    t = t[t.viagem.notna()]
    tn = t[t.nos_a_tempo_teste.notna()]
    g_ok, g_n = frac(tn.google_a_tempo_teste)
    n_ok, n_n = frac(tn.nos_a_tempo_teste)
    print(f"POR ROTA ({len(tn)} rotas com recomendação): Google {g_ok}/{g_n} = {g_ok / g_n:.0%} a tempo | "
          f"nós {n_ok}/{n_n} = {n_ok / n_n:.0%}; nossa saída é em mediana {tn.min_antes_do_google.median():.0f} min antes")
    print(f"Rotas do Google que nunca chegam a 90% no treino: {t.nos_sair.eq('--:--').sum()} de {len(t)}")
    linhas = []
    for v, g in t.groupby("viagem", sort=False):
        r0 = g[g.rota == 0].iloc[0]
        ok = g[g.nos_sair.ne("--:--") & g.nos_a_tempo_teste.notna()].copy()
        confiaveis = ok[ok.sem_historico.isna()]
        ok = confiaveis if not confiaveis.empty else ok
        reg = dict(viagem=v, meta=r0.meta, google_sair=r0.google_sair, google_rota=r0.linhas,
                   google_a_tempo=r0.google_a_tempo_teste)
        if not ok.empty:
            ok["s"] = pd.to_timedelta(ok.nos_sair + ":00")
            b = ok.sort_values("s").iloc[-1]
            reg.update(nos_sair=b.nos_sair, nos_rota=b.linhas, nos_a_tempo=b.nos_a_tempo_teste,
                       min_antes=int((pd.to_timedelta(r0.google_sair + ":00") - b.s).total_seconds() / 60))
        linhas.append(reg)
    v = pd.DataFrame(linhas)
    v.to_csv(f"{pasta}/por_viagem.csv", index=False)
    a, b = frac(v.google_a_tempo)
    c, d = frac(v.nos_a_tempo)
    print(f"POR VIAGEM ({len(v)}): Google {a}/{b} = {a / b:.0%} a tempo | nós {c}/{d} = {c / d:.0%}; "
          f"saída mediana {v.min_antes.median():.0f} min antes do Google")
    return t, v


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    t, v = resumir(sys.argv[1])
    print(v.to_string(index=False))
