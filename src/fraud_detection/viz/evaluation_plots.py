"""Gráficos de avaliação: matrizes, métricas, curvas e busca de hiperparâmetros."""

from collections.abc import Callable
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MultipleLocator
from numpy.typing import NDArray
from sklearn.metrics import precision_recall_curve, roc_curve

from fraud_detection.config import FRAUD_CLASS, NORMAL_CLASS
from fraud_detection.evaluation import METRIC_LABELS, ModelResult
from fraud_detection.tuning import PARAM_LABELS, RECALL_STD_COLUMN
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

# Busca de hiperparâmetros: marcas do eixo de 0,05 em 0,05, exatas com 2 casas
SEARCH_TICK_STEP: Final = 0.05

# Comparação de métricas: um painel por métrica, barras horizontais por modelo
COMPARED_METRICS: Final = {"recall": "Recall", "precision": "Precisão", "f1": "F1"}
BAR_HEIGHT_INCHES: Final = 0.55
VALUE_LABEL_GAP: Final = 0.02
METRIC_AXIS_LIMIT: Final = 1.2  # espaço à direita para o valor da barra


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
    set_figure_title(
        fig, title, f"{_threshold_note(results)} · percentual e cor por classe real"
    )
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


def plot_metric_comparison(results: list[ModelResult], title: str) -> Figure:
    """Compara recall, precisão e F1 dos modelos, um painel por métrica.

    Os painéis compartilham os eixos: os modelos aparecem só no primeiro, e a
    escala vai de 0 a 1 em todos. Cada barra tem a cor fixa do modelo e o
    valor escrito na ponta.

    Args:
        results: Resultados dos modelos, na ordem das linhas.
        title: Frase com a conclusão da comparação.

    Returns:
        Figura com um painel por métrica.
    """
    names = [result.name for result in results]
    positions = np.arange(len(results))
    colors = [_model_color(name) for name in names]
    fig, axes = plt.subplots(
        1,
        len(COMPARED_METRICS),
        figsize=(12, BAR_HEIGHT_INCHES * len(results) + 1.6),
        layout="constrained",
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax, (metric, label) in zip(axes[0], COMPARED_METRICS.items(), strict=True):
        values = [result.metrics[metric] for result in results]
        ax.barh(positions, values, color=colors, height=0.6)
        for position, value in zip(positions, values, strict=True):
            ax.text(
                value + VALUE_LABEL_GAP,
                position,
                format_number_br(value, METRIC_DECIMALS),
                va="center",
                color=TEXT_PRIMARY,
            )
        ax.set_title(label, fontsize=FONT_SIZE, fontweight="bold", loc="left")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.tick_params(axis="y", length=0)
        ax.label_outer()
    first = axes[0][0]
    first.set_yticks(positions, names)
    first.invert_yaxis()
    first.set_xlim(0, METRIC_AXIS_LIMIT)
    first.set_xticks(np.linspace(0, 1, 5))
    first.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_number_br(value, 2))
    )
    set_figure_title(
        fig, title, f"{_threshold_note(results)} · valor na ponta da barra"
    )
    return fig


def plot_roc_pr_curves(
    results: list[ModelResult], title: str, highlight: list[str] | None = None
) -> Figure:
    """Coloca a curva ROC e a de precisão e recall lado a lado.

    Os eixos não são compartilhados: o painel ROC tem a taxa de falsos
    positivos na horizontal, e o de precisão e recall, o recall.

    Args:
        results: Resultados dos modelos.
        title: Frase com a conclusão da comparação.
        highlight: Modelos coloridos, no máximo 3; os demais ficam em cinza.
            Sem valor, são destacados os modelos com cor registrada em
            ``MODEL_COLORS``.

    Returns:
        Figura com os dois painéis, com a métrica de cada modelo na legenda.
    """
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")

    ax_roc.plot([0, 1], [0, 1], label="Ao acaso", **REFERENCE_STYLE)
    _draw_curves(ax_roc, results, highlight, _roc_points, "roc_auc", "AUC")
    ax_roc.set_xlabel("Taxa de falsos positivos (normais marcadas como fraude)")
    ax_roc.set_ylabel("Recall (fraudes encontradas)")
    ax_roc.legend(loc="lower right")
    ax_roc.set_title("Curva ROC", fontsize=FONT_SIZE, fontweight="bold", loc="left")

    prevalence = float(np.mean(results[0].y_true == FRAUD_CLASS))
    ax_pr.axhline(
        prevalence,
        label=f"Ao acaso ({format_percent_br(prevalence, 2)} de fraudes)",
        **REFERENCE_STYLE,
    )
    _draw_curves(
        ax_pr, results, highlight, _pr_points, "average_precision", "precisão média"
    )
    ax_pr.set_xlabel("Recall (fraudes encontradas)")
    ax_pr.set_ylabel("Precisão (alertas que eram fraude)")
    ax_pr.legend(loc="lower left")
    ax_pr.set_title(
        "Curva de precisão e recall", fontsize=FONT_SIZE, fontweight="bold", loc="left"
    )

    for ax in (ax_roc, ax_pr):
        ax.set(xlim=(0, 1), ylim=(0, 1.01))
    set_figure_title(fig, title, "Cada ponto de uma curva é um limiar de decisão")
    return fig


def plot_search_results(
    summary: pd.DataFrame, min_recall: float, title: str, model_name: str
) -> Figure:
    """Mostra o recall médio de cada combinação, com o desvio entre os folds.

    Cada linha é uma combinação de hiperparâmetros, na ordem da tabela da
    busca; a primeira, a escolhida, recebe a cor do modelo e as demais ficam
    em cinza. A barra de erro vai de um desvio abaixo a um desvio acima da
    média.

    Args:
        summary: Tabela de ``tuning.summarize_search``.
        min_recall: Recall mínimo da regra de escolha.
        title: Frase com a conclusão da busca.
        model_name: Nome do modelo, que define a cor da combinação escolhida.

    Returns:
        Figura com um ponto e uma barra de erro por combinação.
    """
    recall = summary[METRIC_LABELS["recall"]]
    std = summary[RECALL_STD_COLUMN]
    labels = [_combination_label(row) for _, row in summary.iterrows()]
    positions = np.arange(len(summary))
    colors = [_model_color(model_name)] + [NEUTRAL_GRAY] * (len(summary) - 1)

    fig, ax = plt.subplots(
        figsize=(9, BAR_HEIGHT_INCHES * 0.7 * len(summary) + 1.6),
        layout="constrained",
    )
    for position, mean, deviation, color in zip(
        positions, recall, std, colors, strict=True
    ):
        ax.errorbar(
            mean,
            position,
            xerr=deviation,
            fmt="o",
            color=color,
            markersize=7,
            capsize=3,
            linewidth=1.5,
        )
    ax.axvline(
        min_recall,
        label=f"Recall mínimo ({format_number_br(min_recall, 2)})",
        **REFERENCE_STYLE,
    )
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_locator(MultipleLocator(SEARCH_TICK_STEP))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_number_br(value, 2))
    )
    ax.set_xlabel("Recall médio entre os folds")
    ax.legend(loc="lower left")
    set_title(ax, title, "Primeira linha: combinação escolhida · barra: ±1 desvio")
    return fig


def _combination_label(row: pd.Series) -> str:
    """Texto curto com os hiperparâmetros de uma combinação."""
    depth = int(row[PARAM_LABELS["max_depth"]])
    rate = format_number_br(row[PARAM_LABELS["learning_rate"]], 2)
    trees = int(row[PARAM_LABELS["n_estimators"]])
    return f"profundidade {depth} · taxa {rate} · {trees} árvores"


def _threshold_note(results: list[ModelResult]) -> str:
    """Frase com o limiar usado, quando ele é o mesmo em todos os modelos."""
    thresholds = {result.threshold for result in results}
    if len(thresholds) > 1:
        return "Limiar de cada painel no título"
    return f"Limiar {format_number_br(thresholds.pop(), 2)} em todos os modelos"


def _draw_curves(
    ax: Axes,
    results: list[ModelResult],
    highlight: list[str] | None,
    points: Callable[[ModelResult], tuple[NDArray, NDArray]],
    metric: str,
    metric_label: str,
) -> None:
    """Desenha uma curva por modelo, com o valor da métrica na legenda.

    Os destacados recebem a cor fixa do modelo e um estilo de linha próprio;
    os demais ficam em cinza, atrás deles.
    """
    names = [result.name for result in results]
    default = [name for name in names if name in MODEL_COLORS]
    highlighted = (highlight or default)[:MAX_HIGHLIGHTED]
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
