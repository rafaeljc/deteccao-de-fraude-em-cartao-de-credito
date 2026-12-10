"""Criação de variáveis a partir das colunas originais da base."""

import numpy as np
import pandas as pd

from fraud_detection.config import (
    AMOUNT_COLUMN,
    HOUR_COLUMN,
    HOURS_PER_DAY,
    LOG_AMOUNT_COLUMN,
    SECONDS_PER_HOUR,
    TIME_COLUMN,
)


def add_log_amount(df: pd.DataFrame, column: str = AMOUNT_COLUMN) -> pd.DataFrame:
    """Cria a coluna com o log do valor da transação.

    Usa ``log1p`` (log de 1 + x) porque a base tem valores iguais a zero e o
    valor tem cauda longa à direita.

    Args:
        df: Base de transações.
        column: Nome da coluna de valor.

    Returns:
        Cópia da base com a coluna ``LOG_AMOUNT_COLUMN`` adicionada.
    """
    return df.assign(**{LOG_AMOUNT_COLUMN: np.log1p(df[column])})


def add_hour_of_day(df: pd.DataFrame, column: str = TIME_COLUMN) -> pd.DataFrame:
    """Cria a hora do dia, de 0 a 23, a partir dos segundos de ``Time``.

    A base não informa o horário da primeira transação, então a hora é contada
    a partir dela, e não do relógio. O ciclo de 24 horas é preservado.

    Args:
        df: Base de transações.
        column: Nome da coluna de tempo, em segundos.

    Returns:
        Cópia da base com a coluna ``HOUR_COLUMN`` adicionada.
    """
    hours = df[column] // SECONDS_PER_HOUR % HOURS_PER_DAY
    return df.assign(**{HOUR_COLUMN: hours.astype(int)})
