# Calango no Ponto

Planejador de viagens de ônibus para o Distrito Federal. A pessoa informa origem, destino, dia e a hora em que precisa chegar, e o site responde a que horas ela deve sair.

Para isso, o site pega as rotas sugeridas pelo Google e refaz cada uma nos dados reais de GPS dos ônibus das últimas semanas. A recomendação é o último horário de saída que chegou a tempo em pelo menos 90% desses dias.

Site: https://34-23-211-139.sslip.io

Projeto final da disciplina Redes Neurais 2, Universidade de Brasília, 2º semestre de 2026, com o Prof. Guilherme Souza Rodrigues.

Autoras: Rebeca Chuffi Saccochi e Eryka Carvalho da Silva.

## Resultados

Testamos 19 viagens pelo DF em 17 dias úteis, de 9/11 a 3/12/2026. Em cada dia de teste o modelo só podia usar os dias anteriores.

| Estratégia | Chegou a tempo | Intervalo de 95% |
| --- | --- | --- |
| Sair na hora indicada pelo Google | 14% (282 saídas) | 10% a 18% |
| Sair sempre 20 min antes do Google | 57% | |
| Sair sempre 1 hora antes do Google | 76% | |
| Sair na hora do Calango | 87% (267 de 308 saídas) | 82% a 90% |

Na mediana, o Calango manda sair 20 minutos antes do Google. A folga varia com a rota, de 0 a mais de 1 hora, e em alguns casos ele recomenda outra rota.

Para o tempo dentro do ônibus, comparamos quatro previsões pelo WQL (quanto menor, melhor):

| Modelo | WQL | Cobertura 10% a 90% (ideal: 80%) |
| --- | --- | --- |
| Ensemble (histórico + Chronos-2 ajustado) | 0,098 | 71% |
| Chronos-2 ajustado com LoRA | 0,100 | 75% |
| Chronos-2 sem ajuste | 0,102 | 71% |
| Histórico (quantis dos dias anteriores) | 0,105 | 63% |

O ganho do ajuste fino sobre o modelo sem ajuste aumentou a cada rodada de teste: 0,4%, 1,2%, 1,9% e 2,3%. Na hora de sair, as versões com e sem a rede ficaram empatadas em 87% e recomendaram o mesmo horário em 94% dos casos, porque a espera no ponto e as baldeações pesam mais que o tempo a bordo. As tabelas completas estão em `resultados/`.

## Como funciona

1. Coleta. O `coletor.py` consulta a API de dados abertos da Semob a cada 30 segundos e guarda a posição de todos os ônibus. Ele roda numa VM e2-micro do Google Cloud desde 27/10/2026.
2. Processamento. Cada posição é encaixada no traçado da linha com o algoritmo de Viterbi (modelo oculto de Markov), tratando ida e volta como um único ciclo. O resultado é o horário em que cada ônibus passou em cada ponto.
3. Replay. Para cada rota do Google, simulamos um passageiro em cada dia do histórico: ele caminha até o ponto, pega o primeiro ônibus que de fato passou e faz as baldeações. A chance de chegar a tempo é a fração de dias em que deu certo.
4. Rede neural. O [Chronos-2](https://huggingface.co/amazon/chronos-2) foi ajustado com LoRA nos dados do DF e prevê o tempo a bordo em cada trecho de cerca de 2 km, em janelas de 15 minutos. O site usa a média dessa previsão com a do histórico para corrigir o tempo a bordo no replay (versão B, abaixo).
5. Site. O servidor em FastAPI pede as rotas à Routes API do Google, consulta a previsão de chuva na Open-Meteo, roda o replay e devolve a hora de sair. A página funciona no celular e pode ser instalada como aplicativo (PWA).

### Versões do replay

| Versão | Espera no ponto | Tempo a bordo | A tempo |
| --- | --- | --- | --- |
| A | histórico | histórico | 86,7% |
| B (usada no site) | histórico | histórico × fator da rede | 86,7% |
| C | ajustada pela frequência prevista | igual à B | 85,7% |
| D | histórico | mapeamento de quantis da rede | 86,7% |
| E | igual à C | igual à D | 86,0% |

## Arquivos

| Caminho | Conteúdo |
| --- | --- |
| `codigo/coletor.py` | Coleta das posições dos ônibus na API da Semob |
| `codigo/preparar_tudo.py` | Processamento: separa por linha, encaixa no traçado e gera as trajetórias |
| `codigo/montar_base.py` | Base de trechos de 2 km (tempo a bordo e número de ônibus a cada 15 min) para a rede |
| `codigo/replay.py` | Motor do replay, usado pelo site e pela avaliação |
| `codigo/previsao.py` | Leitura da previsão da rede e aplicação nas versões A a E |
| `codigo/rede_calango.py` | Funções da rede: base, ajuste fino, previsão e métricas |
| `codigo/servidor.py` | Servidor do site |
| `codigo/static/` | Página do site, ícones e arquivos do PWA |
| `codigo/avaliar.py`, `codigo/resumir.py` | Primeira avaliação contra o Google (novembro) |
| `codigo/comparar_versoes.py` | Avaliação final das versões A a E |
| `codigo/instalar.sh` | Instalação do site numa VM Debian (Caddy e serviço systemd) |
| `codigo/modo_demo.sh` | Liga ou desliga o modo demonstração, que responde só com viagens salvas |
| `notebook/ajuste_chronos2.ipynb` | Notebook do Colab: rodadas de teste, modelo final e previsões |
| `modelo/chronos2-lora-df/` | Adaptador LoRA do Chronos-2 ajustado |
| `resultados/` | Tabelas da avaliação final |
| `apresentacao/` | Slides da apresentação final em PDF |

Os dados brutos de GPS têm vários GB e não estão aqui. A posição atual dos ônibus é pública na API da Semob, mas o histórico vem da nossa coleta.

## Como rodar

Site numa VM Debian, com os arquivos de `codigo/` em `~/calango` e o pacote de dados processado:

```bash
bash ~/calango/instalar.sh
```

O script pede a chave da Routes API sem mostrá-la na tela e a grava em `/etc/calango.env`. O servidor lê a chave da variável de ambiente `GOOGLE_MAPS_API_KEY`; ela não aparece no código. Vale restringir a chave ao IP da máquina e à Routes API.

Para o plano B da apresentação: `bash ~/calango/modo_demo.sh liga` (e `desliga` para voltar ao normal).

Rede neural: abra `notebook/ajuste_chronos2.ipynb` no Colab com GPU T4, coloque `base_trechos.csv.gz` numa pasta `calango` do Google Drive e rode todas as células. As 4 rodadas de teste levam cerca de 2h30 e o modelo final, uns 40 min.

Para usar o modelo ajustado:

```python
from chronos import Chronos2Pipeline
pipe = Chronos2Pipeline.from_pretrained("modelo/chronos2-lora-df")
```

Mais detalhes em `modelo/README.md`.

## Privacidade

O site não tem login. O servidor não guarda as buscas nem o registro de acessos (o uvicorn roda com `--no-access-log`). Os trajetos favoritos ficam salvos só no aparelho da pessoa.

## Licença

Código sob a licença MIT (arquivo `LICENSE`). O Chronos-2 é da Amazon, sob a licença Apache 2.0. Os dados de GPS são dados abertos da Semob-DF.
