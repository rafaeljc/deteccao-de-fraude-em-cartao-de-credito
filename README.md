# Detecção de fraude em cartão de crédito

> Projeto em desenvolvimento.

Modelos de classificação para detectar fraudes em transações de cartão de crédito, desenvolvidos para o desafio "Detecção de anomalias em transações" da [DIO](https://www.dio.me/).

## Dados

A base é lida diretamente de <https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv> e não é versionada no repositório.

| Coluna | Descrição |
|---|---|
| `Time` | Segundos desde a primeira transação da base |
| `V1` a `V28` | Variáveis transformadas por PCA para proteger a privacidade |
| `Amount` | Valor da transação |
| `Class` | Resposta: 1 para fraude, 0 para normal |

## Estrutura

```
├── notebooks/            # notebook com a narrativa da análise
├── src/fraud_detection/  # pacote Python com o código do projeto
└── reports/figures/      # gráficos exportados
```
