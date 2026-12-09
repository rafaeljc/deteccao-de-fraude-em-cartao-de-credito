"""Tabelas formatadas para o notebook."""

from typing import Final

import pandas as pd
from pandas.io.formats.style import Styler

from fraud_detection.viz.theme import HIGHLIGHT_BACKGROUND, TEXT_PRIMARY

# Negrito e fundo claro: o destaque não depende só da cor
HIGHLIGHT_STYLE: Final = (
    f"font-weight: bold; background-color: {HIGHLIGHT_BACKGROUND}; "
    f"color: {TEXT_PRIMARY}"
)


def highlight_best(frame: pd.DataFrame, decimals: int = 3) -> Styler:
    """Destaca o maior valor de cada coluna, com números no formato brasileiro.

    Serve para métricas em que maior é melhor, como recall, precisão e F1.
    Empates são todos destacados.

    Args:
        frame: Tabela só com colunas numéricas.
        decimals: Casas decimais exibidas.

    Returns:
        Tabela formatada para exibição no notebook.
    """
    return frame.style.format(
        precision=decimals, decimal=",", thousands="."
    ).highlight_max(axis=0, props=HIGHLIGHT_STYLE)


def format_table(frame: pd.DataFrame, decimals: int = 3) -> Styler:
    """Formata a tabela com números no formato brasileiro, sem destaque.

    Args:
        frame: Tabela a exibir.
        decimals: Casas decimais dos números não inteiros.

    Returns:
        Tabela formatada para exibição no notebook.
    """
    return frame.style.format(precision=decimals, decimal=",", thousands=".")
