"""Carregamento e inspeção da base de transações."""

from pathlib import Path
from typing import Final
from urllib.request import urlretrieve

import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_detection.config import (
    DATA_URL,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)

# Coluna da taxa de fraude nas tabelas por grupo
FRAUD_RATE_COLUMN: Final = "Taxa de fraude (%)"


def load_dataset_cached(local_path: Path, url: str = DATA_URL) -> pd.DataFrame:
    """Lê a base de uma cópia local, baixando-a da URL só se ela não existir.

    Na primeira execução, o arquivo é baixado para ``local_path``; nas
    seguintes, é lido de lá, sem novo download.

    Args:
        local_path: Arquivo CSV local da base.
        url: Endereço do arquivo CSV.

    Returns:
        Base com uma linha por transação.
    """
    if not local_path.exists():
        _download(url, local_path)
    return pd.read_csv(local_path)


def _download(url: str, path: Path) -> None:
    """Baixa o arquivo num nome temporário e só o renomeia ao final.

    Assim, um download interrompido não deixa um CSV incompleto no lugar do
    arquivo final.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.part")
    urlretrieve(url, partial)
    partial.replace(path)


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


def compute_fraud_rate(
    df: pd.DataFrame, groups: pd.Series, target: str = TARGET_COLUMN
) -> pd.DataFrame:
    """Calcula a taxa de fraude de cada grupo de transações.

    Args:
        df: Base de transações.
        groups: Grupo de cada transação, alinhado ao índice da base.
        target: Nome da coluna da classe.

    Returns:
        Tabela indexada pelo grupo, com as colunas ``Transações``, ``Fraudes``
        e ``FRAUD_RATE_COLUMN`` (percentual de fraudes no grupo).
    """
    grouped = df[target].groupby(groups, observed=True)
    return pd.DataFrame(
        {
            "Transações": grouped.size(),
            "Fraudes": grouped.sum(),
            FRAUD_RATE_COLUMN: grouped.mean() * 100,
        }
    )


def split_features_target(
    df: pd.DataFrame, target: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa as variáveis explicativas da classe.

    Args:
        df: Base de transações.
        target: Nome da coluna da classe.

    Returns:
        As variáveis (``X``) e a classe (``y``).
    """
    return df.drop(columns=target), df[target]


def split_train_test(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide as transações em treino e teste, com a mesma taxa de fraude.

    A divisão é aleatória e estratificada pela classe: sem isso, com tão
    poucas fraudes, o teste poderia ficar com proporção bem diferente da base.

    Args:
        X: Variáveis explicativas.
        y: Classe de cada transação.

    Returns:
        ``X_train``, ``X_test``, ``y_train`` e ``y_test``, nessa ordem.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test


def summarize_split(y_train: pd.Series, y_test: pd.Series) -> pd.DataFrame:
    """Compara a quantidade de transações e de fraudes no treino e no teste.

    Args:
        y_train: Classe das transações de treino.
        y_test: Classe das transações de teste.

    Returns:
        Tabela com uma linha por conjunto e as colunas ``Transações``,
        ``Fraudes`` e ``FRAUD_RATE_COLUMN``.
    """
    parts = {"Treino": y_train, "Teste": y_test}
    return pd.DataFrame(
        {
            "Transações": {name: len(y) for name, y in parts.items()},
            "Fraudes": {name: int(y.sum()) for name, y in parts.items()},
            FRAUD_RATE_COLUMN: {name: y.mean() * 100 for name, y in parts.items()},
        }
    )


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
