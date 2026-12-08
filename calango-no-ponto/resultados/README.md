# Resultados da avaliação final

Os testes cobrem 17 dias úteis, de 9/11 a 3/12/2026. Para cada dia de teste, só os dias anteriores foram usados.

| Arquivo | Conteúdo |
| --- | --- |
| `comparacao_versoes.csv` | Por versão (Google e A a E): porcentagem a tempo, intervalo de 95% (Wilson), minutos antes do Google e escore de Brier |
| `comparacao_versoes_detalhe.csv` | Uma linha por viagem, dia e versão, com a hora recomendada e se chegou a tempo |
| `folga_fixa_detalhe.csv` | Saída na hora do Google com folga fixa de 0 a 60 min, e se chegou a tempo |
| `comparacao_rede_final.csv` | Previsão do tempo a bordo: WQL, cobertura e quantil 90% de cada modelo nos 17 dias |
| `comparacao_rede_por_dia.csv` | As mesmas métricas por rodada e por dia |
