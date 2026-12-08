# Chronos-2 ajustado aos ônibus do DF

Adaptador LoRA do [amazon/chronos-2](https://huggingface.co/amazon/chronos-2), ajustado com dados de GPS da frota de ônibus do Distrito Federal (Semob-DF) coletados de 28/10 a 4/12/2026. Os arquivos estão em `chronos2-lora-df/`.

## O que ele prevê

Para cada trecho de cerca de 2 km de cada linha e para cada janela de 15 minutos do dia (96 por dia), o modelo prevê duas séries juntas:

- o tempo a bordo no trecho, em segundos (mediana dos ônibus que começaram o trecho naquela janela);
- o número de ônibus que passaram, que dá a frequência.

As covariáveis são o tipo de dia (útil, sábado, domingo ou feriado) e a hora, que são conhecidas no futuro. A saída usada são os quantis de 10%, 50% e 90%.

## Treino

| Item | Valor |
| --- | --- |
| Modelo base | amazon/chronos-2 (120 milhões de parâmetros) |
| Método | LoRA com r = 8 e alpha = 16, pesos originais congelados |
| Camadas ajustadas | q, k, v e o das duas atenções de cada bloco e a camada de saída |
| Parâmetros treinados | 1.206.912 (cerca de 1% do modelo) |
| Passos | 1000 no modelo final e 600 em cada rodada de teste |
| Taxa de aprendizado | 0,00001 |
| Contexto | 2048 janelas de 15 min |
| Séries | trechos com dado em pelo menos 30% das janelas diurnas de dias úteis |
| Dados | dias completos de 28/10 a 4/12/2026, sem 13/11, 14/11 e 21/11 (falhas na coleta) |
| Hardware | 1 GPU NVIDIA T4 no Google Colab |

## Avaliação

Usamos janela crescente em 4 rodadas, com 17 dias úteis de teste (9/11 a 3/12/2026). Em cada rodada o modelo só viu os dias anteriores ao teste. WQL do tempo a bordo (quanto menor, melhor):

| Modelo | WQL | Cobertura 10% a 90% |
| --- | --- | --- |
| Ensemble (histórico + este modelo) | 0,098 | 71% |
| Este modelo | 0,100 | 75% |
| Chronos-2 sem ajuste | 0,102 | 71% |
| Histórico | 0,105 | 63% |

## Como usar

```python
from chronos import Chronos2Pipeline
pipe = Chronos2Pipeline.from_pretrained("modelo/chronos2-lora-df", device_map="cuda")
```

É preciso instalar `chronos-forecasting` e `peft`. O preparo das entradas está em `codigo/rede_calango.py`, nas funções `Base.entradas_previsao` e `prever_chronos`.

## Limites

O modelo aprendeu com poucas semanas de novembro. Férias, feriados e mudanças de tabela alteram o padrão, então o ideal é retreinar todo mês. Os intervalos também saem um pouco estreitos: a cobertura ficou em 75%, abaixo dos 80% esperados.
