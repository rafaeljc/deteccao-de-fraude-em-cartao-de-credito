# Detecção de fraude em cartão de crédito

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rafaeljc/deteccao-de-fraude-em-cartao-de-credito/blob/main/notebooks/fraud_detection.ipynb)

Modelos de classificação que detectam fraudes em transações de cartão de crédito, desenvolvidos para o desafio "Detecção de anomalias em transações" da [DIO](https://www.dio.me/). A análise completa, com todas as tabelas e gráficos, está no notebook [`notebooks/fraud_detection.ipynb`](notebooks/fraud_detection.ipynb).

## O problema

A base tem 284.807 transações feitas em dois dias, e só 492 são fraudes: 0,17%.

![Balanço entre transações normais e fraudes](reports/figures/class_balance.png)

Com esse desbalanceamento, a acurácia engana. Um modelo que responde "normal" para toda transação acerta 99,8% delas e não encontra nenhuma fraude. Por isso, a avaliação olha para a classe fraude:

- **Recall:** das fraudes reais, quantas o modelo encontrou. Cada fraude que escapa é uma compra indevida aprovada.
- **Precisão:** das transações marcadas como fraude, quantas eram fraude de verdade. Cada alarme falso é um cliente honesto com a compra recusada.
- **F1:** a média harmônica entre as duas, que só fica alta quando ambas são altas.

## Dados

A base vem de <https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv> e não é versionada no repositório.

| Coluna | Descrição |
|---|---|
| `Time` | Segundos desde a primeira transação da base |
| `V1` a `V28` | Componentes de PCA, que escondem as variáveis originais para proteger a privacidade |
| `Amount` | Valor da transação |
| `Class` | 1 para fraude, 0 para transação normal |

## Preparação dos dados

- **Nenhuma linha removida.** As 1.081 linhas repetidas podem ser compras reais iguais, já que a base não tem identificador de transação, e os valores muito altos também são transações registradas.
- **Log do valor** com `np.log1p`, que reduz a assimetria de `Amount` de 16,98 para 0,16.
- **Hora do dia** calculada a partir de `Time`. A taxa de fraude é bem maior nas horas de pouco movimento.
- **Treino e teste** com 80% e 20% das transações, divididos com `stratify` para manter a mesma taxa de fraude nos dois.
- **Padronização** com `StandardScaler` dentro de um `Pipeline` com a regressão logística, para que a média e o desvio venham só do treino. Random Forest e XGBoost dispensam a padronização.

## Comparação dos modelos

Os modelos foram comparados por validação cruzada estratificada com 5 folds, só no treino, com limiar de 0,5. Métricas da classe fraude:

| Modelo | Recall | Precisão | F1 |
|---|---|---|---|
| Regressão logística (baseline) | 0,640 | 0,878 | 0,740 |
| Regressão logística com `class_weight="balanced"` | 0,911 | 0,059 | 0,111 |
| Random Forest com `class_weight="balanced"` | 0,734 | 0,935 | 0,822 |
| XGBoost com `scale_pos_weight` | 0,810 | 0,899 | **0,852** |

O critério de escolha foi encontrar pelo menos 80% das fraudes e, entre os modelos que conseguem, ficar com o de maior F1. A regressão logística balanceada tem o maior recall, mas marca tantas transações normais como fraude que a precisão cai para 0,059. **O XGBoost foi o escolhido.**

## Limiar de decisão e ajuste

O limiar decide a partir de qual probabilidade uma transação é marcada como fraude. Baixá-lo de 0,5 para 0,3 marca mais transações:

| Limiar | Fraudes encontradas | Alarmes falsos | Recall | Precisão | F1 |
|---|---|---|---|---|---|
| 0,5 | 319 de 394 | 36 | 0,810 | 0,899 | 0,852 |
| 0,3 | 320 de 394 | 49 | 0,812 | 0,867 | 0,839 |

**O limiar escolhido é 0,3.** O ganho é pequeno, mas deixar uma fraude passar custa o valor inteiro da transação, enquanto um alarme falso custa bem menos.

Com esse limiar, o `GridSearchCV` testou 18 combinações de profundidade, taxa de aprendizado e número de árvores do XGBoost, pelo mesmo critério. A escolhida (profundidade 6, taxa 0,1 e 300 árvores) subiu o F1 da validação cruzada de 0,839 para 0,851.

**No teste, usado só no final, o modelo encontra 83 das 98 fraudes e dá 13 alarmes falsos: recall de 0,847, precisão de 0,865 e F1 de 0,856.**

## O que o SHAP mostrou

O SHAP mede quanto cada variável empurrou cada decisão para fraude ou para normal.

![Impacto de cada variável nas decisões do modelo](reports/figures/shap_beeswarm.png)

- `V14` é a variável que mais pesa nas decisões, seguida por `V4`, `V12`, `V10` e `V11`.
- Valores baixos de `V14`, `V12` e `V10` empurram para fraude. Em `V4` e `V11` é o contrário: valores altos empurram para fraude.
- Como `V1` a `V28` são componentes de PCA sem significado publicado, as explicações mostram quais componentes pesam, mas não o que eles representam na transação.

Numa fraude detectada, o SHAP mostra a contribuição de cada variável até a decisão:

![Contribuição de cada variável numa fraude detectada](reports/figures/shap_waterfall.png)

## Undersampling e SMOTE

Como evolução, o XGBoost foi treinado também com undersampling e com SMOTE, sem o peso na fraude, na mesma validação cruzada e com limiar 0,3. O undersampling chegou ao maior recall (0,926), mas com precisão de 0,028. O SMOTE encontrou um pouco mais de fraudes (recall de 0,835 contra 0,815), com F1 menor (0,831 contra 0,850). O peso na fraude continuou sendo a melhor opção.

## O que mudou em relação ao que a Expert fez

- **Comparação sem usar o teste.** Os modelos foram comparados e ajustados por validação cruzada no treino. O teste ficou separado até a avaliação final.
- **Critério de escolha.** Em vez de escolher só pelo recall, o critério exige recall de pelo menos 0,80 e desempata pelo F1. Na busca de hiperparâmetros, o maior recall (0,911) vinha de uma combinação com precisão de 0,049.
- **Limiar dentro da busca.** O `GridSearchCV` avalia cada combinação já com o limiar de 0,3, usando `FixedThresholdClassifier`.
- **Hora do dia** como variável nova.
- **Base salva localmente.** A base é baixada do mesmo link uma única vez, e os cálculos demorados ficam num cache em disco.
- **Código num pacote Python.** O notebook só chama as funções de `src/fraud_detection/` e comenta os resultados. Os gráficos usam uma paleta validada para daltonismo.

## Estrutura

```
├── notebooks/
│   └── fraud_detection.ipynb   # análise completa, com as saídas salvas
├── src/fraud_detection/
│   ├── config.py               # constantes do projeto
│   ├── data.py                 # leitura e resumo da base, divisão treino e teste
│   ├── features.py             # log do valor e hora do dia
│   ├── models.py               # construção dos modelos
│   ├── evaluation.py           # validação cruzada e métricas
│   ├── tuning.py               # busca de hiperparâmetros
│   ├── explainability.py       # valores SHAP
│   └── viz/                    # tema visual e gráficos
└── reports/figures/            # gráficos usados neste README
```

## Como executar

**No Colab:** abra o notebook pelo botão no topo e execute todas as células. A primeira célula instala o pacote direto do GitHub.

**Localmente,** com Python 3.13 e [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/rafaeljc/deteccao-de-fraude-em-cartao-de-credito.git
cd deteccao-de-fraude-em-cartao-de-credito
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e . --group dev
```

Depois, abra a pasta do repositório no VS Code (ou no Jupyter) e escolha o ambiente `.venv` como kernel do notebook. Na primeira execução, a base é baixada para `data/` e os cálculos demorados são guardados em `.cache/`. As duas pastas ficam fora do Git, e as execuções seguintes levam cerca de 1 minuto.
