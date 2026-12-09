"""Gráficos de avaliação: matriz de confusão e curvas ROC e de precisão e recall."""

from collections.abc import Callable
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from numpy.typing import NDArray
from sklearn.metrics import precision_recall_curve, roc_curve

from fraud_detection.config import FRAUD_CLASS, NORMAL_CLASS
from fraud_detection.evaluation import ModelResult
from fraud_detection.viz.theme import (
    BACKGROUND,
    CLASS_LABELS,
    FONT_SIZE,
    MODEL_COLORS,
    NEUTRAL_GRAY,
    SEQUENTIAL_CMAP,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    format_number_br,
    format_percent_br,
    set_figure_title,
    set_title,
)

# Curvas sobrepostas: só as 3 primeiras cores passam em todos os pares
MAX_HIGHLIGHTED: Final = 3
LINE_STYLES: Final = ("-", "--", "-.")
REFERENCE_STYLE: Final = {"color": TEXT_SECONDARY, "linewidth": 1, "linestyle": ":"}
METRIC_DECIMALS: Final = 3
AXIS_DECIMALS: Final = 1

# Duas casas: com classes tão desbalanceadas, 0,02% não pode virar "0,0%"
PERCENT_DECIMALS: Final = 2

# Matriz de confusão: texto branco nas células escuras
DARK_CELL_THRESHOLD: Final = 0.5

# Largura, em polegadas, de cada painel na comparação de matrizes
PANEL_WIDTH: Final = 3.8


def plot_confusion_matrix(result: ModelResult) -> Figure:
    """Desenha a matriz de confusão normalizada por classe real.

    Cada célula traz a contagem e o percentual da sua linha; a cor segue o
    percentual, então a leitura é a mesma para as duas classes, apesar de a
    fraude ser muito mais rara.

    Args:
        result: Resultado do modelo.

    Returns:
        Figura com a matriz 2 x 2.
    """
    fig, ax = plt.subplots(figsize=(6, 4.8), layout="constrained")
    _draw_confusion_matrix(ax, result)
    set_title(
        ax,
        f"{result.name} encontra {_frauds_found(result)} fraudes",
        f"Limiar {format_number_br(result.threshold, 2)} · percentual e cor "
        "por classe real",
    )
    return fig


def plot_confusion_matrices(results: list[ModelResult], title: str) -> Figure:
    """Coloca as matrizes de confusão de vários modelos numa figura só.

    Os painéis compartilham os eixos: as classes reais aparecem só no
    primeiro painel, e o rótulo da classe prevista, uma vez para todos.

    Args:
        results: Resultados dos modelos, na ordem dos painéis.
        title: Frase com a conclusão da comparação.

    Returns:
        Figura com uma matriz por modelo.
    """
    fig, axes = plt.subplots(
        1,
        len(results),
        figsize=(PANEL_WIDTH * len(results) + 1, 4.8),
        layout="constrained",
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    # Limiar único vai no subtítulo; limiares diferentes, no título de cada painel
    thresholds = {result.threshold for result in results}
    same_threshold = len(thresholds) == 1
    for ax, result in zip(axes[0], results, strict=True):
        _draw_confusion_matrix(ax, result)
        ax.set_xlabel("")
        ax.label_outer()
        threshold = (
            ""
            if same_threshold
            else f" · limiar {format_number_br(result.threshold, 2)}"
        )
        ax.set_title(
            f"{result.name}{threshold}\nencontra {_frauds_found(result)} fraudes",
            fontsize=FONT_SIZE,
            fontweight="bold",
        )
    fig.supxlabel(
        "Classe prevista", fontsize=FONT_SIZE, color=plt.rcParams["axes.labelcolor"]
    )
    threshold_note = (
        f"Limiar {format_number_br(min(thresholds), 2)} em todos os modelos · "
        if same_threshold
        else ""
    )
    set_figure_title(fig, title, f"{threshold_note}percentual e cor por classe real")
    return fig


def _draw_confusion_matrix(ax: Axes, result: ModelResult) -> None:
    """Desenha a matriz 2 x 2 com contagem e percentual em cada célula."""
    m = result.metrics
    counts = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    shares = counts / counts.sum(axis=1, keepdims=True)
    labels = [CLASS_LABELS[NORMAL_CLASS], CLASS_LABELS[FRAUD_CLASS]]

    ax.imshow(shares, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1)
    for row in range(2):
        for col in range(2):
            dark = shares[row, col] > DARK_CELL_THRESHOLD
            ax.text(
                col,
                row,
                f"{format_number_br(counts[row, col])}\n"
                f"{format_percent_br(shares[row, col], PERCENT_DECIMALS)}",
                ha="center",
                va="center",
                fontsize=12,
                color=BACKGROUND if dark else TEXT_PRIMARY,
            )
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _frauds_found(result: ModelResult) -> str:
    """Texto "X de Y" com as fraudes encontradas e o total de fraudes."""
    found = result.metrics["tp"]
    total = found + result.metrics["fn"]
    return f"{format_number_br(found)} de {format_number_br(total)}"


def plot_roc_curves(
    results: list[ModelResult], highlight: list[str] | None = None
) -> Figure:
    """Sobrepõe as curvas ROC dos modelos, com a diagonal de referência.

    Args:
        results: Resultados dos modelos.
        highlight: Modelos coloridos, no máximo 3; os demais ficam em cinza.
            Sem valor, os 3 primeiros são destacados.

    Returns:
        Figura com uma curva por modelo e a área sob cada curva na legenda.
    """
    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    ax.plot([0, 1], [0, 1], label="Modelo aleatório", **REFERENCE_STYLE)
    best = _draw_curves(ax, results, highlight, _roc_points, "roc_auc", "AUC")
    ax.set(xlim=(0, 1), ylim=(0, 1.01))
    ax.set_xlabel("Taxa de falsos positivos (normais marcadas como fraude)")
    ax.set_ylabel("Recall (fraudes encontradas)")
    ax.legend(loc="lower right")
    set_title(
        ax,
        f"{best.name} tem a maior área sob a curva ROC",
        "Cada ponto da curva é um limiar de decisão",
    )
    return fig


def plot_pr_curves(
    results: list[ModelResult], highlight: list[str] | None = None
) -> Figure:
    """Sobrepõe as curvas de precisão e recall, com a proporção de fraude.

    A linha de referência é a precisão de um modelo que marca transações ao
    acaso: igual à proporção de fraudes no conjunto.

    Args:
        results: Resultados dos modelos.
        highlight: Modelos coloridos, no máximo 3; os demais ficam em cinza.
            Sem valor, os 3 primeiros são destacados.

    Returns:
        Figura com uma curva por modelo e a precisão média na legenda.
    """
    prevalence = float(np.mean(results[0].y_true == FRAUD_CLASS))
    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    ax.axhline(
        prevalence,
        label=f"Ao acaso ({format_percent_br(prevalence, 2)} de fraudes)",
        **REFERENCE_STYLE,
    )
    best = _draw_curves(
        ax, results, highlight, _pr_points, "average_precision", "precisão média"
    )
    ax.set(xlim=(0, 1), ylim=(0, 1.01))
    ax.set_xlabel("Recall (fraudes encontradas)")
    ax.set_ylabel("Precisão (alertas que eram fraude)")
    ax.legend(loc="lower left")
    set_title(
        ax,
        f"{best.name} tem a maior precisão média",
        "Cada ponto da curva é um limiar de decisão",
    )
    return fig


def _draw_curves(
    ax: Axes,
    results: list[ModelResult],
    highlight: list[str] | None,
    points: Callable[[ModelResult], tuple[NDArray, NDArray]],
    metric: str,
    metric_label: str,
) -> ModelResult:
    """Desenha uma curva por modelo e devolve o de melhor métrica.

    Os destacados recebem a cor fixa do modelo e um estilo de linha próprio;
    os demais ficam em cinza, atrás deles.
    """
    names = [result.name for result in results]
    highlighted = (highlight or names)[:MAX_HIGHLIGHTED]
    for result in results:
        x, y = points(result)
        value = format_number_br(result.metrics[metric], METRIC_DECIMALS)
        label = f"{result.name} ({metric_label} {value})"
        if result.name in highlighted:
            order = highlighted.index(result.name)
            ax.plot(
                x,
                y,
                color=_model_color(result.name),
                linestyle=LINE_STYLES[order],
                linewidth=2,
                label=label,
                zorder=3,
            )
        else:
            ax.plot(x, y, color=NEUTRAL_GRAY, linewidth=1.2, label=label, zorder=2)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(
            FuncFormatter(lambda value, _: format_number_br(value, AXIS_DECIMALS))
        )
    return max(results, key=lambda result: result.metrics[metric])


def _roc_points(result: ModelResult) -> tuple[NDArray, NDArray]:
    """Taxa de falsos positivos e recall para cada limiar."""
    fpr, tpr, _ = roc_curve(result.y_true, result.y_proba, pos_label=FRAUD_CLASS)
    return fpr, tpr


def _pr_points(result: ModelResult) -> tuple[NDArray, NDArray]:
    """Recall e precisão para cada limiar."""
    precision, recall, _ = precision_recall_curve(
        result.y_true, result.y_proba, pos_label=FRAUD_CLASS
    )
    return recall, precision


def _model_color(name: str) -> str:
    """Cor fixa do modelo; modelo sem cor registrada em ``MODEL_COLORS`` é cinza.

    A cor depende só do nome, nunca da ordem ou de quais modelos estão no
    gráfico, para o mesmo modelo ter a mesma cor em todo o projeto.
    """
    return MODEL_COLORS.get(name, NEUTRAL_GRAY)
