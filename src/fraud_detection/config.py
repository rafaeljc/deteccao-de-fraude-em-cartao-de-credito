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

# Colunas da base
TARGET_COLUMN: Final = "Class"
FRAUD_CLASS: Final = 1
AMOUNT_COLUMN: Final = "Amount"
TIME_COLUMN: Final = "Time"

# Unidade de Time: segundos desde a primeira transação
SECONDS_PER_HOUR: Final = 3600
