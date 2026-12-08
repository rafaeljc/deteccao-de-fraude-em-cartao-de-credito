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

# Variáveis criadas na preparação dos dados
LOG_AMOUNT_COLUMN: Final = "Amount_log"
HOUR_COLUMN: Final = "Hour"

# Unidade de Time: segundos desde a primeira transação
SECONDS_PER_HOUR: Final = 3600
HOURS_PER_DAY: Final = 24
