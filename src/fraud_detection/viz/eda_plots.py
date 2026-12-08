"""Gráficos da exploração dos dados."""

from typing import Final

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from fraud_detection.config import FRAUD_CLASS
from fraud_detection.viz.theme import (
    CLASS_COLORS,
    CLASS_LABELS,
    TEXT_PRIMARY,
    format_number_br,
    format_percent_br,
    set_title,
)

# Folga à direita da maior barra para caber o rótulo direto
LABEL_MARGIN: Final = 1.25
PERCENT_DECIMALS: Final = 2


def plot_class_balance(balance: pd.DataFrame) -> Figure:
    """Desenha uma barra horizontal por classe, com contagem e proporção.

    Args:
        balance: Tabela de ``data.summarize_class_balance``, indexada pela
            classe, com as colunas ``Transações`` e ``Proporção``.

    Returns:
        Figura com o título já trazendo a proporção de fraudes.
    """
    classes = balance.index.tolist()
    counts = balance["Transações"].tolist()
    shares = balance["Proporção"].tolist()
    positions = range(len(classes))

    fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
    ax.barh(positions, counts, height=0.6, color=[CLASS_COLORS[c] for c in classes])
    for position, label, count, share in zip(
        positions, classes, counts, shares, strict=True
    ):
        ax.annotate(
            f"{format_number_br(count)} · {format_percent_br(share, PERCENT_DECIMALS)}",
            xy=(count, position),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT_PRIMARY,
            fontweight="bold" if label == FRAUD_CLASS else "normal",
        )
    ax.set_yticks(positions, [CLASS_LABELS[c] for c in classes])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(counts) * LABEL_MARGIN)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_number_br(value))
    )
    ax.set_xlabel("Transações")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    fraud_share = shares[classes.index(FRAUD_CLASS)]
    set_title(
        ax,
        f"Só {format_percent_br(fraud_share, PERCENT_DECIMALS)} das transações "
        "são fraude",
        "Quantidade de transações por classe na base completa",
    )
    return fig
