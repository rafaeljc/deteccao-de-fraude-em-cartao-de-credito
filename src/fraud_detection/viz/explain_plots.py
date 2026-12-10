"""Gráficos de explicação do modelo com SHAP."""

from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import shap
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from fraud_detection.config import RANDOM_STATE
from fraud_detection.explainability import probability_to_log_odds
from fraud_detection.viz.theme import (
    DIVERGING_CMAP,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    format_number_br,
    set_title,
)

MAX_DISPLAY: Final = 15
WATERFALL_DISPLAY: Final = 10
VALUE_DECIMALS: Final = 2
AXIS_DECIMALS: Final = 1

# Polos da escala divergente: vermelho empurra para fraude, azul para normal
TOWARD_FRAUD: Final = DIVERGING_CMAP(1.0)
TOWARD_NORMAL: Final = DIVERGING_CMAP(0.0)
LABEL_GAP_FRACTION: Final = 0.01


def plot_shap_beeswarm(
    explanation: shap.Explanation, title: str, max_display: int = MAX_DISPLAY
) -> Figure:
    """Mostra o impacto de cada variável em todas as decisões, um ponto por transação.

    As variáveis vêm ordenadas pelo impacto médio, em valor absoluto. A cor do
    ponto é o valor da variável na transação, na escala divergente do projeto.

    Args:
        explanation: Valores SHAP de ``explainability.compute_shap_values``.
        title: Frase com a conclusão do gráfico.
        max_display: Quantidade de linhas; as demais variáveis somam numa só.

    Returns:
        Figura com uma linha por variável.
    """
    fig, ax = plt.subplots(figsize=(9, 0.4 * max_display + 1.8), layout="constrained")
    # O beeswarm sorteia a posição dos pontos com o gerador global do NumPy e
    # não aceita semente própria; sem fixá-la, a figura muda a cada execução
    np.random.seed(RANDOM_STATE)
    shap.plots.beeswarm(
        explanation,
        max_display=max_display,
        color=DIVERGING_CMAP,
        ax=ax,
        show=False,
        plot_size=None,
        color_bar_label="Valor da variável na transação",
    )
    n_features = np.asarray(explanation.values).shape[1]
    _translate_beeswarm(fig, ax, n_features - max_display + 1)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_number_br(value, AXIS_DECIMALS))
    )
    ax.set_xlabel("Valor SHAP, em log-odds: positivo empurra para fraude")
    set_title(ax, title, "Um ponto por transação do teste")
    return fig


def _translate_beeswarm(fig: Figure, ax: Axes, n_grouped: int) -> None:
    """Troca os textos em inglês que o SHAP escreve no beeswarm."""
    labels = [label.get_text() for label in ax.get_yticklabels()]
    labels[0] = f"Outras {n_grouped} variáveis somadas"
    ax.set_yticks(ax.get_yticks(), labels)
    color_bar = fig.axes[-1]
    color_bar.set_yticks(color_bar.get_yticks(), ["Baixo", "Alto"])


def plot_shap_waterfall(
    explanation: shap.Explanation, title: str, subtitle: str, threshold: float
) -> Figure:
    """Mostra como cada variável levou uma transação do valor base à decisão.

    De baixo para cima, cada barra soma a contribuição de uma variável, a
    partir do valor base, até chegar à saída do modelo para a transação. As
    variáveis com as maiores contribuições ficam no alto, e as demais somam
    numa barra só, embaixo.

    Args:
        explanation: Valores SHAP de uma única transação.
        title: Frase com a conclusão do gráfico.
        subtitle: Contexto da transação.
        threshold: Limiar de decisão, em probabilidade.

    Returns:
        Figura com uma barra por variável.
    """
    labels, values = _waterfall_rows(explanation)
    base = float(np.asarray(explanation.base_values))
    starts = base + np.concatenate(([0.0], np.cumsum(values[::-1])[:-1]))[::-1]
    output = base + values.sum()
    positions = np.arange(len(values))

    fig, ax = plt.subplots(figsize=(9, 0.45 * len(values) + 1.8), layout="constrained")
    colors = [TOWARD_FRAUD if value > 0 else TOWARD_NORMAL for value in values]
    ax.barh(positions, values, left=starts, color=colors, height=0.7)
    span = max(starts.max(), output, base) - min(starts.min(), output, base)
    for position, (start, value) in enumerate(zip(starts, values, strict=True)):
        end = start + value
        gap = span * LABEL_GAP_FRACTION
        ax.text(
            max(start, end) + gap,
            position,
            f"{'+' if value > 0 else ''}{format_number_br(value, VALUE_DECIMALS)}",
            va="center",
            color=TEXT_PRIMARY,
        )
    for value, name, style in (
        (base, "Valor base", ":"),
        (probability_to_log_odds(threshold), "Limiar", "--"),
        (output, "Saída para a transação", "-"),
    ):
        ax.axvline(
            value,
            color=TEXT_SECONDARY,
            linewidth=1,
            linestyle=style,
            label=f"{name}: {format_number_br(value, VALUE_DECIMALS)}",
        )
    ax.legend(loc="best", labelcolor=TEXT_PRIMARY)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_number_br(value, AXIS_DECIMALS))
    )
    ax.set_xlabel("Saída do modelo, em log-odds de fraude")
    set_title(ax, title, subtitle)
    return fig


def _waterfall_rows(explanation: shap.Explanation) -> tuple[list[str], np.ndarray]:
    """Separa as maiores contribuições e soma as demais numa linha só."""
    values = np.asarray(explanation.values)
    order = np.argsort(-np.abs(values))
    shown = order[: WATERFALL_DISPLAY - 1]
    rest = order[WATERFALL_DISPLAY - 1 :]
    labels = [
        f"{explanation.feature_names[i]} = "
        f"{format_number_br(explanation.data[i], VALUE_DECIMALS)}"
        for i in shown
    ]
    labels.append(f"Outras {len(rest)} variáveis")
    return labels, np.append(values[shown], values[rest].sum())
