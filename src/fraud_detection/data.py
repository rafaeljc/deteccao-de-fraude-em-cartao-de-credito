"""Carregamento e inspeção da base de transações."""

import pandas as pd

from fraud_detection.config import DATA_URL, TARGET_COLUMN


def load_dataset(url: str = DATA_URL) -> pd.DataFrame:
    """Lê a base de transações direto da URL, sem salvar arquivo local.

    Args:
        url: Endereço do arquivo CSV.

    Returns:
        Base com uma linha por transação.
    """
    return pd.read_csv(url)


def summarize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Resume cada coluna com tipo, nulos, valores únicos e faixa de valores.

    Args:
        df: Base a resumir.

    Returns:
        Tabela com uma linha por coluna da base.
    """
    return pd.DataFrame(
        {
            "Tipo": df.dtypes.astype(str),
            "Nulos": df.isna().sum(),
            "Valores únicos": df.nunique(),
            "Mínimo": df.min(),
            "Máximo": df.max(),
        }
    )


def count_duplicates(df: pd.DataFrame) -> int:
    """Conta as linhas repetidas, sem considerar a primeira ocorrência.

    Args:
        df: Base a verificar.

    Returns:
        Quantidade de linhas idênticas a uma linha anterior.
    """
    return int(df.duplicated().sum())


def summarize_class_balance(
    df: pd.DataFrame, column: str = TARGET_COLUMN
) -> pd.DataFrame:
    """Conta as transações de cada classe e a proporção de cada uma na base.

    Args:
        df: Base de transações.
        column: Nome da coluna da classe.

    Returns:
        Tabela indexada pela classe, com as colunas ``Transações`` e
        ``Proporção`` (fração entre 0 e 1).
    """
    return pd.DataFrame(
        {
            "Transações": df[column].value_counts(),
            "Proporção": df[column].value_counts(normalize=True),
        }
    ).sort_index()
