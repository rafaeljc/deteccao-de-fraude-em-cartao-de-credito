"""Tema visual do projeto: paleta acessível, estilo do matplotlib e utilitários.

As cores categóricas seguem uma ordem validada para daltonismo (protanopia,
deuteranopia e tritanopia). Todo gráfico do projeto deve usar as constantes
deste módulo em vez de cores escritas diretamente no código.
"""

from pathlib import Path
from typing import Final

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import cycler
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.transforms import ScaledTranslation

# Cores de texto e estrutura
BACKGROUND: Final = "#ffffff"
TEXT_PRIMARY: Final = "#191919"
TEXT_SECONDARY: Final = "#666666"
GRID_COLOR: Final = "#e7e7e7"
AXIS_COLOR: Final = "#c2c2c2"
NEUTRAL_GRAY: Final = "#b0b0b0"

# Fundo das células destacadas em tabelas: o tom mais claro da escala sequencial
HIGHLIGHT_BACKGROUND: Final = "#cce3fd"

# Paleta categórica na ordem validada; nunca reordenar nem gerar cores extras
CATEGORICAL_COLORS: Final = (
    "#257de0",  # azul
    "#f47230",  # laranja
    "#00b894",  # verde-água
    "#f2a600",  # amarelo
    "#ee7fac",  # magenta
    "#008a17",  # verde
    "#6a4ce2",  # violeta
    "#ec4647",  # vermelho
)

# Classes: azul para transação normal, laranja para fraude
CLASS_COLORS: Final = {0: CATEGORICAL_COLORS[0], 1: CATEGORICAL_COLORS[1]}
CLASS_LABELS: Final = {0: "Normal", 1: "Fraude"}

# Cada modelo mantém a mesma cor em todos os gráficos
MODEL_COLORS: Final = {
    "Regressão Logística": CATEGORICAL_COLORS[0],
    "Random Forest": CATEGORICAL_COLORS[1],
    "XGBoost": CATEGORICAL_COLORS[2],
}

# Escalas contínuas: magnitude (um tom só) e polaridade (dois polos e centro neutro)
SEQUENTIAL_CMAP: Final[Colormap] = LinearSegmentedColormap.from_list(
    "fraud_sequential", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIVERGING_CMAP: Final[Colormap] = LinearSegmentedColormap.from_list(
    "fraud_diverging", ["#257de0", "#efefef", "#ec4647"]
)

# Tipografia e exportação
FONT_SIZE: Final = 10
TITLE_SIZE: Final = 13
SUBTITLE_SIZE: Final = 10
TITLE_PAD: Final = 8
TITLE_PAD_WITH_SUBTITLE: Final = 26
SUBTITLE_OFFSET: Final = 8
FIGURE_HEADER_HEIGHT: Final = 44  # em pontos: título, subtítulo e respiro
POINTS_PER_INCH: Final = 72
SCREEN_DPI: Final = 110
EXPORT_DPI: Final = 200


def apply_theme() -> None:
    """Aplica o tema do projeto a todos os gráficos do matplotlib e do seaborn."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": FONT_SIZE,
            "text.color": TEXT_PRIMARY,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.edgecolor": AXIS_COLOR,
            "axes.facecolor": BACKGROUND,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "axes.titlelocation": "left",
            "axes.prop_cycle": cycler(color=CATEGORICAL_COLORS),
            "grid.color": GRID_COLOR,
            "grid.linestyle": "-",
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "figure.facecolor": BACKGROUND,
            "figure.dpi": SCREEN_DPI,
            "savefig.facecolor": BACKGROUND,
        }
    )


def set_title(ax: Axes, title: str, subtitle: str | None = None) -> None:
    """Escreve o título alinhado à esquerda e, se houver, o subtítulo abaixo dele.

    Args:
        ax: Eixo que recebe o título.
        title: Frase com a conclusão do gráfico.
        subtitle: Contexto do gráfico (métrica, conjunto de dados, limiar).
    """
    pad = TITLE_PAD_WITH_SUBTITLE if subtitle else TITLE_PAD
    ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold", pad=pad)
    if subtitle:
        ax.annotate(
            subtitle,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, SUBTITLE_OFFSET),
            textcoords="offset points",
            fontsize=SUBTITLE_SIZE,
            color=TEXT_SECONDARY,
            va="bottom",
        )


def set_figure_title(fig: Figure, title: str, subtitle: str) -> None:
    """Escreve título e subtítulo no topo de uma figura com vários painéis.

    Reserva o espaço do cabeçalho no layout, para os painéis não invadirem o
    texto. A figura precisa usar ``layout="constrained"``.

    Args:
        fig: Figura que recebe o cabeçalho.
        title: Frase com a conclusão do gráfico.
        subtitle: Contexto do gráfico.
    """
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        header = FIGURE_HEADER_HEIGHT / (fig.get_figheight() * POINTS_PER_INCH)
        engine.set(rect=(0, 0, 1, 1 - header))
    fig.text(0, 1, title, fontsize=TITLE_SIZE, fontweight="bold", va="top")
    below_title = ScaledTranslation(
        0, -(TITLE_SIZE + SUBTITLE_OFFSET) / POINTS_PER_INCH, fig.dpi_scale_trans
    )
    fig.text(
        0,
        1,
        subtitle,
        fontsize=SUBTITLE_SIZE,
        color=TEXT_SECONDARY,
        va="top",
        transform=fig.transFigure + below_title,
    )


def format_number_br(value: float, decimals: int = 0) -> str:
    """Formata um número no padrão brasileiro (ex.: 1234.5 vira "1.234,5").

    Args:
        value: Número a formatar.
        decimals: Quantidade de casas decimais.

    Returns:
        Texto com ponto como separador de milhar e vírgula decimal.
    """
    text = f"{value:,.{decimals}f}"
    return text.translate(str.maketrans(",.", ".,"))


def format_percent_br(fraction: float, decimals: int = 1) -> str:
    """Formata uma fração como percentual brasileiro (ex.: 0.1234 vira "12,3%").

    Args:
        fraction: Valor entre 0 e 1.
        decimals: Quantidade de casas decimais.

    Returns:
        Texto do percentual com vírgula decimal.
    """
    return f"{format_number_br(fraction * 100, decimals)}%"


def save_figure(fig: Figure, name: str, output_dir: Path) -> Path:
    """Exporta a figura em PNG, criando a pasta de saída se necessário.

    Args:
        fig: Figura a exportar.
        name: Nome do arquivo, sem extensão.
        output_dir: Pasta de destino.

    Returns:
        Caminho do arquivo gerado.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.png"
    fig.savefig(path, dpi=EXPORT_DPI, bbox_inches="tight")
    return path


def plot_palette() -> Figure:
    """Mostra as cores das classes, dos modelos e as escalas contínuas do projeto.

    Returns:
        Figura com as amostras de cor, cada uma com nome e código hexadecimal.
    """
    swatches = {
        **{f"Classe\n{CLASS_LABELS[k]}": c for k, c in CLASS_COLORS.items()},
        **{f"Modelo\n{name}": color for name, color in MODEL_COLORS.items()},
        "Neutro\nsem destaque": NEUTRAL_GRAY,
    }
    fig, (ax_swatch, ax_seq, ax_div) = plt.subplots(
        3, 1, figsize=(9, 4), height_ratios=[3, 0.6, 0.6], layout="constrained"
    )
    _draw_swatches(ax_swatch, swatches)
    set_title(ax_swatch, "Paleta do projeto", "Cores validadas para daltonismo")
    _draw_gradient(ax_seq, SEQUENTIAL_CMAP, "Escala sequencial: magnitude")
    _draw_gradient(
        ax_div, DIVERGING_CMAP, "Escala divergente: negativo, zero e positivo"
    )
    return fig


def _draw_swatches(ax: Axes, swatches: dict[str, str]) -> None:
    """Desenha uma amostra por cor, com o nome e o hexadecimal abaixo."""
    for position, (label, color) in enumerate(swatches.items()):
        ax.add_patch(plt.Rectangle((position, 0.45), 0.9, 0.55, color=color))
        ax.text(position, 0.38, label, fontsize=8, va="top")
        ax.annotate(
            color,
            xy=(position, 0.38),
            xytext=(0, -24),
            textcoords="offset points",
            fontsize=8,
            va="top",
            color=TEXT_SECONDARY,
        )
    ax.set_xlim(0, len(swatches))
    ax.set_ylim(0, 1)
    ax.axis("off")


def _draw_gradient(ax: Axes, cmap: Colormap, label: str) -> None:
    """Desenha a escala contínua como uma faixa horizontal com legenda à esquerda."""
    ax.imshow([[i / 255 for i in range(256)]], aspect="auto", cmap=cmap)
    ax.set_title(label, fontsize=FONT_SIZE, pad=4)
    ax.axis("off")
