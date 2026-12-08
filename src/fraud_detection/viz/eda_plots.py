"""Gráficos da exploração dos dados."""

import math
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from fraud_detection.config import (
    AMOUNT_COLUMN,
    FRAUD_CLASS,
    LOG_AMOUNT_COLUMN,
    TARGET_COLUMN,
)
from fraud_detection.data import FRAUD_RATE_COLUMN
from fraud_detection.viz.theme import (
    AXIS_COLOR,
    BACKGROUND,
    CLASS_COLORS,
    CLASS_LABELS,
    DIVERGING_CMAP,
    FONT_SIZE,
    NEUTRAL_GRAY,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    format_number_br,
    format_percent_br,
    set_figure_title,
    set_title,
)

# Folga à direita da maior barra para caber o rótulo direto
LABEL_MARGIN: Final = 1.25
PERCENT_DECIMALS: Final = 2

# Eixos das variáveis com unidade conhecida
AXIS_LABELS: Final = {AMOUNT_COLUMN: "Valor da transação"}
LOG_TICKS: Final = (0, 1, 10, 100, 1_000, 10_000)

# Densidades sobrepostas: preenchimento leve para as duas classes aparecerem
FILL_ALPHA: Final = 0.15
SMALL_MULTIPLES_COLUMNS: Final = 3
TOP_FEATURES_IN_TITLE: Final = 3
HISTOGRAM_BINS: Final = 80
SKEW_DECIMALS: Final = 2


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
    _use_vertical_grid(ax)
    fraud_share = shares[classes.index(FRAUD_CLASS)]
    set_title(
        ax,
        f"Só {format_percent_br(fraud_share, PERCENT_DECIMALS)} das transações "
        "são fraude",
        "Quantidade de transações por classe na base completa",
    )
    return fig


def plot_fraud_rate(rates: pd.DataFrame, title: str, xlabel: str) -> Figure:
    """Desenha a taxa de fraude de cada grupo, com a taxa geral como referência.

    Acima de cada barra vai o número de fraudes do grupo: uma taxa calculada
    com poucas fraudes é menos estável.

    Args:
        rates: Tabela de ``data.compute_fraud_rate``, com os grupos na ordem
            em que devem aparecer.
        title: Frase com a conclusão do gráfico.
        xlabel: Nome do agrupamento, para o eixo x.

    Returns:
        Figura com uma barra por grupo e a linha da taxa geral.
    """
    values = rates[FRAUD_RATE_COLUMN].tolist()
    frauds = rates["Fraudes"].tolist()
    overall = sum(frauds) / rates["Transações"].sum() * 100
    positions = range(len(values))

    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.bar(positions, values, width=0.7, color=CLASS_COLORS[FRAUD_CLASS])
    for position, value, count in zip(positions, values, frauds, strict=True):
        ax.annotate(
            format_number_br(count),
            xy=(position, value),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT_SECONDARY,
            # Fundo branco para a linha de referência não cortar o número
            bbox={"facecolor": BACKGROUND, "edgecolor": "none", "pad": 1},
        )
    ax.axhline(overall, color=TEXT_PRIMARY, linewidth=1, zorder=1)
    ax.set_xticks(positions, [str(group) for group in rates.index])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_percent_br(value / 100, PERCENT_DECIMALS))
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Taxa de fraude")
    set_title(
        ax,
        title,
        f"Linha: taxa geral de {format_percent_br(overall / 100, PERCENT_DECIMALS)}"
        " · número acima da barra: fraudes no grupo",
    )
    return fig


def plot_boxplot_by_class(
    df: pd.DataFrame, column: str, title: str, log_scale: bool = False
) -> Figure:
    """Desenha um boxplot horizontal por classe, com os valores atípicos.

    Args:
        df: Base de transações.
        column: Variável a comparar.
        title: Frase com a conclusão do gráfico.
        log_scale: Se verdadeiro, usa ``log(1 + x)`` no eixo.

    Returns:
        Figura com um boxplot por classe.
    """
    classes = sorted(CLASS_LABELS)
    values = _scale(df[column], log_scale)
    groups = [values[df[TARGET_COLUMN] == label] for label in classes]

    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    boxes = ax.boxplot(
        groups,
        orientation="horizontal",
        tick_labels=[CLASS_LABELS[label] for label in classes],
        widths=0.5,
        patch_artist=True,
        medianprops={"color": TEXT_PRIMARY, "linewidth": 2},
        whiskerprops={"color": TEXT_SECONDARY},
        capprops={"color": TEXT_SECONDARY},
    )
    for label, box, fliers in zip(
        classes, boxes["boxes"], boxes["fliers"], strict=True
    ):
        box.set(facecolor=CLASS_COLORS[label], edgecolor=CLASS_COLORS[label])
        fliers.set(
            marker="o",
            markersize=3,
            markerfacecolor="none",
            markeredgecolor=CLASS_COLORS[label],
            alpha=0.4,
        )
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    _format_value_axis(ax, column, log_scale)
    _use_vertical_grid(ax)
    set_title(
        ax, title, "Caixa: 50% centrais · linha: mediana · círculos: valores atípicos"
    )
    return fig


def plot_target_correlation(correlation: pd.Series) -> Figure:
    """Desenha a correlação de cada variável com a classe em barras horizontais.

    Args:
        correlation: Série de ``data.compute_target_correlation``.

    Returns:
        Figura com uma barra por variável, colorida pela escala divergente.
    """
    limit = correlation.abs().max()
    colors = DIVERGING_CMAP(Normalize(-limit, limit)(correlation.to_numpy()))

    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    ax.barh(correlation.index, correlation.to_numpy(), height=0.7, color=colors)
    ax.axvline(0, color=AXIS_COLOR, linewidth=1)
    ax.margins(y=0.01)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: format_number_br(value, 1))
    )
    ax.set_xlabel("Correlação com a classe (fraude = 1)")
    _use_vertical_grid(ax)
    strongest = correlation.abs().nlargest(TOP_FEATURES_IN_TITLE).index.tolist()
    set_title(
        ax,
        f"{_join_names(strongest)} têm a correlação mais forte com a fraude",
        "Correlação de Pearson de cada variável com a classe, na base completa",
    )
    return fig


def plot_top_features_by_class(
    df: pd.DataFrame, features: list[str], title: str
) -> Figure:
    """Compara a densidade de várias variáveis por classe, uma por painel.

    Args:
        df: Base de transações.
        features: Variáveis a mostrar, na ordem dos painéis.
        title: Frase com a conclusão do gráfico.

    Returns:
        Figura com um painel por variável e uma legenda no primeiro painel.
    """
    rows = math.ceil(len(features) / SMALL_MULTIPLES_COLUMNS)
    fig, axes = plt.subplots(
        rows,
        SMALL_MULTIPLES_COLUMNS,
        figsize=(10, 2.8 * rows + 0.8),
        layout="constrained",
        squeeze=False,
    )
    panels = axes.flatten()
    for ax, feature in zip(panels, features, strict=False):
        _draw_class_densities(ax, df[feature], df[TARGET_COLUMN])
        ax.set_title(feature, fontsize=FONT_SIZE, fontweight="bold")
        ax.set(xlabel="", ylabel="")
    for ax in panels[len(features) :]:
        ax.axis("off")
    panels[0].legend()
    set_figure_title(
        fig, title, "Densidade normalizada dentro de cada classe, na base completa"
    )
    return fig


def plot_log_transform(
    df: pd.DataFrame,
    title: str,
    column: str = AMOUNT_COLUMN,
    log_column: str = LOG_AMOUNT_COLUMN,
) -> Figure:
    """Compara a distribuição de uma variável antes e depois do ``log1p``.

    Cada painel mostra a assimetria da distribuição: quanto mais perto de zero,
    mais simétrica ela é.

    Args:
        df: Base com a coluna original e a coluna em log.
        title: Frase com a conclusão do gráfico.
        column: Coluna original.
        log_column: Coluna com ``log(1 + x)``.

    Returns:
        Figura com dois histogramas lado a lado.
    """
    label = AXIS_LABELS.get(column, column)
    panels = (
        (df[column], label, "Antes"),
        (df[log_column], f"log(1 + {label.lower()})", "Depois do log"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, (values, xlabel, name) in zip(axes, panels, strict=True):
        ax.hist(
            values,
            bins=HISTOGRAM_BINS,
            color=NEUTRAL_GRAY,
            edgecolor=BACKGROUND,
            linewidth=0.5,
        )
        skew = format_number_br(float(values.skew()), SKEW_DECIMALS)
        ax.set_title(f"{name} · assimetria {skew}", fontsize=FONT_SIZE)
        ax.set_xlabel(xlabel)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(
                FuncFormatter(lambda value, _: format_number_br(value))
            )
    axes[0].set_ylabel("Transações")
    set_figure_title(fig, title, "Distribuição de todas as transações da base")
    return fig


def _draw_class_densities(ax: Axes, values: pd.Series, classes: pd.Series) -> None:
    """Desenha uma curva de densidade por classe, sem passar dos dados reais.

    A altura da densidade não tem unidade de leitura direta, por isso os
    números do eixo y ficam ocultos; o que importa é a forma das curvas.
    """
    for label, color in CLASS_COLORS.items():
        sns.kdeplot(
            x=values[classes == label],
            ax=ax,
            color=color,
            fill=True,
            alpha=FILL_ALPHA,
            linewidth=2,
            cut=0,
            label=CLASS_LABELS[label],
        )
    ax.tick_params(axis="y", labelleft=False, length=0)


def _scale(values: pd.Series, log_scale: bool) -> pd.Series:
    """Aplica ``log(1 + x)`` quando pedido, preservando os valores iguais a zero."""
    if not log_scale:
        return values
    return pd.Series(np.log1p(values.to_numpy()), index=values.index, name=values.name)


def _format_value_axis(ax: Axes, column: str, log_scale: bool) -> None:
    """Escreve o eixo x em valores reais, mesmo quando a escala é log."""
    label = AXIS_LABELS.get(column, column)
    if log_scale:
        ax.set_xticks(np.log1p(LOG_TICKS), [format_number_br(t) for t in LOG_TICKS])
        label = f"{label} (escala log)"
    else:
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: format_number_br(value))
        )
    ax.set_xlabel(label)


def _use_vertical_grid(ax: Axes) -> None:
    """Troca a grade horizontal do tema pela vertical, para barras deitadas."""
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)


def _join_names(names: list[str]) -> str:
    """Junta nomes como em português: "A, B e C"."""
    return f"{', '.join(names[:-1])} e {names[-1]}" if len(names) > 1 else names[0]
