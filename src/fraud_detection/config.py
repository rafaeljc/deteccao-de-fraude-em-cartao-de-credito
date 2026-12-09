"""Constantes do projeto.

Centraliza os valores usados em mais de um módulo, para que nenhum número
ou nome de coluna fique espalhado pelo código.
"""

from typing import Final

# Fonte dos dados: lida direto pela URL, sem baixar o arquivo
DATA_URL: Final = (
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
)

# Reprodutibilidade e divisão entre treino e teste
RANDOM_STATE: Final = 42
TEST_SIZE: Final = 0.2

# Validação cruzada estratificada no treino, usada para comparar os modelos
CV_FOLDS: Final = 5

# Regra de escolha do modelo: entre os modelos que encontram pelo menos esta
# fração das fraudes com o limiar padrão, vence o de maior F1. É uma premissa
# do projeto, não um número dado pelo negócio
MIN_RECALL: Final = 0.80

# Limiar mais baixo pedido no desafio, para encontrar mais fraudes
LOWER_THRESHOLD: Final = 0.3

# Grade da busca de hiperparâmetros do XGBoost. Inclui os valores padrão da
# biblioteca: profundidade 6, taxa de aprendizado 0,3 e 100 árvores
XGBOOST_PARAM_GRID: Final = {
    "max_depth": (3, 6, 9),
    "learning_rate": (0.05, 0.1, 0.3),
    "n_estimators": (100, 300),
}

# Colunas da base
TARGET_COLUMN: Final = "Class"
NORMAL_CLASS: Final = 0
FRAUD_CLASS: Final = 1

# Limiar padrão: a transação vira fraude se a probabilidade prevista o atingir
DEFAULT_THRESHOLD: Final = 0.5
AMOUNT_COLUMN: Final = "Amount"
TIME_COLUMN: Final = "Time"

# Variáveis criadas na preparação dos dados
LOG_AMOUNT_COLUMN: Final = "Amount_log"
HOUR_COLUMN: Final = "Hour"

# Faixas de valor usadas para medir a taxa de fraude na exploração
AMOUNT_RANGE_EDGES: Final = (0, 1, 10, 50, 100, 500, 1_000, float("inf"))
AMOUNT_RANGE_LABELS: Final = (
    "até 1",
    "1 a 10",
    "10 a 50",
    "50 a 100",
    "100 a 500",
    "500 a 1.000",
    "acima de 1.000",
)

# Unidade de Time: segundos desde a primeira transação
SECONDS_PER_HOUR: Final = 3600
HOURS_PER_DAY: Final = 24
