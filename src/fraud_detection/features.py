"""Criação e padronização de variáveis a partir das colunas originais da base."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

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


def standardize(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Padroniza as variáveis com média e desvio calculados só no treino.

    O teste recebe a mesma transformação, sem participar do cálculo: assim
    nenhuma informação das transações de avaliação entra no treino.

    Args:
        X_train: Variáveis do treino.
        X_test: Variáveis do teste.

    Returns:
        Treino e teste padronizados, com os mesmos nomes de coluna, e o scaler
        ajustado.
    """
    scaler = StandardScaler().set_output(transform="pandas").fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), scaler


def summarize_scaling(
    X_train: pd.DataFrame,
    X_train_scaled: pd.DataFrame,
    X_test_scaled: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Compara média e desvio padrão antes e depois da padronização.

    Args:
        X_train: Treino antes da padronização.
        X_train_scaled: Treino padronizado.
        X_test_scaled: Teste padronizado.
        columns: Variáveis a mostrar.

    Returns:
        Tabela com uma linha por variável e, para cada conjunto, a média e o
        desvio padrão, arredondados em 3 casas para leitura.
    """
    sets = {
        "Treino original": X_train,
        "Treino padronizado": X_train_scaled,
        "Teste padronizado": X_test_scaled,
    }
    stats = {}
    for name, frame in sets.items():
        stats[(name, "Média")] = frame[columns].mean()
        stats[(name, "Desvio")] = frame[columns].std()
    # Somar 0,0 troca o "-0,0" do arredondamento por "0,0"
    return pd.DataFrame(stats).round(3) + 0.0
