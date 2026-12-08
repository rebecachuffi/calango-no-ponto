import csv
import gzip
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE = "https://dados.semob.df.gov.br"
INTERVALO = 30
TIMEOUT = 60
IDADE_MAX = timedelta(minutes=15)
BRT = timezone(timedelta(hours=-3))

PASTA = Path(__file__).resolve().parent / "dados"
PASTA_POS = PASTA / "posicoes"
PASTA_EST = PASTA / "estaticos"
LOG = PASTA / "coleta_log.csv"

CAMPOS = ["coletado_em", "datalocal", "operadora", "prefixo", "linha", "sentido",
          "lat", "lon", "velocidade", "direcao"]

sessao = requests.Session()
sessao.headers["User-Agent"] = "projeto-academico-onibus-df (consulta a cada 30s)"


def agora():
    return datetime.now(BRT)


def numero(texto):
    try:
        return float(str(texto).replace(",", "."))
    except (TypeError, ValueError):
        return None


def baixar_estaticos():
    PASTA_EST.mkdir(parents=True, exist_ok=True)
    for nome in ["espaciais", "horario", "parada", "pontos"]:
        destino = PASTA_EST / f"{nome}.json"
        if destino.exists():
            continue
        try:
            r = sessao.get(f"{BASE}/{nome}", timeout=300)
            r.raise_for_status()
            destino.write_bytes(r.content)
            print(f"[estático] {nome}: {len(r.content) / 1e6:.1f} MB")
        except Exception as e:
            print(f"[estático] falhou {nome}: {e} (tenta de novo na próxima execução)")


def extrair(dados, coletado_em):
    for grupo in dados:
        operadora = grupo.get("NomeOperadora", "")
        for f in grupo.get("features", []):
            props = f.get("properties") or {}
            veiculo = props.get("veiculo") or {}
            coords = (f.get("geometry") or {}).get("coordinates") or [None, None]
            yield {
                "coletado_em": coletado_em,
                "datalocal": props.get("datalocal"),
                "operadora": operadora,
                "prefixo": veiculo.get("prefixo"),
                "linha": (veiculo.get("numero") or "").strip(),
                "sentido": veiculo.get("sentido"),
                "lat": numero(coords[1]),
                "lon": numero(coords[0]),
                "velocidade": numero(props.get("velocidade")),
                "direcao": numero(props.get("direcao")),
            }


def valido(reg, referencia):
    if not reg["linha"] or not reg["datalocal"] or not reg["prefixo"]:
        return False
    if not reg["lat"] or not reg["lon"]:
        return False
    try:
        t = datetime.strptime(reg["datalocal"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BRT)
    except ValueError:
        return False
    return referencia - t <= IDADE_MAX


def anexar_csv(caminho, linhas, campos, compactado=False):
    novo = not caminho.exists()
    abrir = gzip.open if compactado else open
    with abrir(caminho, "at", newline="", encoding="utf-8") as arq:
        w = csv.DictWriter(arq, fieldnames=campos)
        if novo:
            w.writeheader()
        w.writerows(linhas)


def main():
    PASTA_POS.mkdir(parents=True, exist_ok=True)
    baixar_estaticos()
    ultimo_sinal = {}
    print("Coletando a cada 30 s... (Ctrl+C para parar)")

    while True:
        inicio = time.monotonic()
        ts = agora()
        total = em_linha = novos = 0
        erro = ""
        try:
            r = sessao.get(f"{BASE}/posicao", timeout=TIMEOUT)
            r.raise_for_status()
            regs = list(extrair(r.json(), ts.isoformat(timespec="seconds")))
            total = len(regs)
            bons = [x for x in regs if valido(x, ts)]
            em_linha = len(bons)
            gravar = [x for x in bons if ultimo_sinal.get(x["prefixo"]) != x["datalocal"]]
            for x in gravar:
                ultimo_sinal[x["prefixo"]] = x["datalocal"]
            novos = len(gravar)
            if gravar:
                anexar_csv(PASTA_POS / f"posicoes_{ts:%Y-%m-%d}.csv.gz", gravar, CAMPOS, compactado=True)
        except Exception as e:
            erro = f"{type(e).__name__}: {e}"[:200]

        duracao = time.monotonic() - inicio
        anexar_csv(LOG, [{"hora": ts.isoformat(timespec="seconds"), "veiculos": total,
                          "em_linha": em_linha, "gravados": novos,
                          "segundos": round(duracao, 1), "erro": erro}],
                   ["hora", "veiculos", "em_linha", "gravados", "segundos", "erro"])
        print(f"{ts:%d/%m %H:%M:%S}  veículos {total:5d} | em linha {em_linha:5d} | "
              f"gravados {novos:5d} | {duracao:4.1f}s {erro}", flush=True)

        time.sleep(max(0.0, INTERVALO - (time.monotonic() - inicio)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nColeta parada. Os dados já gravados estão em dados/.")
