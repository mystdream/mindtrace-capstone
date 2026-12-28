"""Shared matplotlib styling and export helpers for MindTrace figures."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

WHITE, SLATE_DARK, SLATE, SLATE_MUTED = "#FFFFFF", "#1E293B", "#475569", "#94A3B8"
SLATE_LIGHT, BORDER, GRID = "#F1F5F9", "#CBD5E1", "#E2E8F0"
COBALT_DARK, COBALT, COBALT_SOFT = "#1D4ED8", "#2563EB", "#DBEAFE"
AMBER, AMBER_DARK, AMBER_SOFT = "#D97706", "#92400E", "#FEF3C7"

PALETTE: dict[str, str] = {
    "white": WHITE, "bg": WHITE, "slate_dark": SLATE_DARK, "slate": SLATE,
    "slate_muted": SLATE_MUTED, "slate_light": SLATE_LIGHT, "border": BORDER,
    "grid": GRID, "cobalt_dark": COBALT_DARK, "cobalt": COBALT,
    "cobalt_soft": COBALT_SOFT, "amber": AMBER, "amber_dark": AMBER_DARK,
    "amber_soft": AMBER_SOFT, "primary": COBALT, "secondary": SLATE,
    "warning": AMBER, "muted": SLATE_MUTED,
}

FONT_STACK = ["Arial", "Liberation Sans", "DejaVu Sans"]

SOURCE_PILLS: tuple[str, ...] = (
    "Frozen bank (24 Dec)",
    "Site logs (24 Dec)",
    "Constructed set",
    "Simulated students",
    "Public records",
)

_PILL_STYLES: dict[str, dict[str, str]] = {
    "slate": {"facecolor": SLATE_LIGHT, "edgecolor": BORDER, "color": SLATE},
    "cobalt": {"facecolor": COBALT_SOFT, "edgecolor": COBALT, "color": COBALT_DARK},
    "amber": {"facecolor": AMBER_SOFT, "edgecolor": AMBER, "color": AMBER_DARK},
}

_PILL_LOCATIONS: dict[str, tuple[float, float, str, str]] = {
    "upper right": (0.985, 0.965, "right", "top"),
    "upper left": (0.015, 0.965, "left", "top"),
    "lower right": (0.985, 0.035, "right", "bottom"),
    "lower left": (0.015, 0.035, "left", "bottom"),
    "above right": (1.0, 1.06, "right", "bottom"),
    "above left": (0.0, 1.06, "left", "bottom"),
}

DEFAULT_FIGURES_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"


def resolve_font_family() -> str:
    """Return the first installed sans-serif font from FONT_STACK."""
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    for candidate in FONT_STACK:
        if candidate in installed:
            return candidate
    return "DejaVu Sans"


def apply_theme(dpi: int = 115, base_size: float = 10.5) -> str:
    """Apply the unified MindTrace matplotlib theme and return the active font."""
    active_font = resolve_font_family()
    scale = base_size / 10.5
    plt.rcParams.update({
        "figure.facecolor": WHITE, "figure.edgecolor": WHITE, "figure.dpi": dpi,
        "axes.facecolor": WHITE, "axes.edgecolor": BORDER, "axes.linewidth": 0.8,
        "axes.labelcolor": SLATE_DARK, "axes.labelsize": 10.0 * scale, "axes.labelpad": 6.0,
        "axes.titlecolor": SLATE_DARK, "axes.titlesize": 12.5 * scale,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "axes.unicode_minus": False,
        "axes.prop_cycle": cycler(color=[COBALT, SLATE, AMBER, COBALT_DARK, SLATE_MUTED]),
        "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
        "font.family": "sans-serif", "font.sans-serif": list(FONT_STACK),
        "font.size": base_size, "text.color": SLATE_DARK,
        "xtick.color": SLATE, "ytick.color": SLATE,
        "xtick.labelsize": 9.5 * scale, "ytick.labelsize": 9.5 * scale,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 6.0, "ytick.major.pad": 6.0,
        "legend.frameon": False, "legend.fontsize": 9.0 * scale,
        "legend.title_fontsize": 9.5 * scale,
        "savefig.facecolor": WHITE, "savefig.edgecolor": WHITE,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.16,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return active_font


def style_axes(
    ax: Axes, *, grid_axis: str = "y", title: str | None = None,
    xlabel: str | None = None, ylabel: str | None = None,
) -> Axes:
    """Apply consistent gridlines, spines, and labels to one Axes object."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7)
    else:
        ax.grid(False)
    if title is not None:
        ax.set_title(title, loc="left", color=SLATE_DARK, fontweight="bold")
    if xlabel is not None:
        ax.set_xlabel(xlabel, color=SLATE_DARK)
    if ylabel is not None:
        ax.set_ylabel(ylabel, color=SLATE_DARK)
    return ax


def add_source_pill(
    ax: Axes, label: str, loc: str = "above right", *,
    x: float | None = None, y: float | None = None,
    tone: str = "slate", fontsize: float = 8.5, strict: bool = False,
):
    """Add a compact rounded evidence badge anchored in axes coordinates."""
    if strict and label not in SOURCE_PILLS:
        raise ValueError(f"Unknown source pill {label!r}; expected one of {SOURCE_PILLS}")
    if tone not in _PILL_STYLES:
        raise ValueError(f"Unknown pill tone {tone!r}; expected one of {tuple(_PILL_STYLES)}")
    if loc not in _PILL_LOCATIONS:
        raise ValueError(f"Unknown pill loc {loc!r}; expected one of {tuple(_PILL_LOCATIONS)}")
    px, py, ha, va = _PILL_LOCATIONS[loc]
    px = px if x is None else x
    py = py if y is None else y
    style = _PILL_STYLES[tone]
    return ax.text(
        px, py, label, transform=ax.transAxes, ha=ha, va=va,
        fontsize=fontsize, fontweight="bold", color=style["color"], clip_on=False,
        bbox={
            "boxstyle": "round,pad=0.32,rounding_size=0.45",
            "facecolor": style["facecolor"],
            "edgecolor": style["edgecolor"],
            "linewidth": 0.9,
        },
    )


def add_footer(
    fig: Figure, text: str, *, x: float = 0.01, y: float = -0.03,
    fontsize: float = 8.2, color: str = SLATE,
):
    """Attach a quiet left-aligned source footer below a figure."""
    return fig.text(x, y, text, ha="left", va="top", fontsize=fontsize, color=color)


def annotate_bars(
    ax: Axes, bars: Iterable, fmt: str = "{:.0f}", *, orientation: str = "v",
    offset: float = 4.0, fontsize: float = 9.0, color: str = SLATE_DARK,
    fontweight: str = "bold",
) -> None:
    """Place direct numeric labels on vertical or horizontal matplotlib bars."""
    for bar in bars:
        if orientation == "h":
            val = bar.get_width()
            xy = (val, bar.get_y() + bar.get_height() / 2.0)
            xytext = (offset if val >= 0 else -offset, 0)
            ha, va = ("left" if val >= 0 else "right"), "center"
        else:
            val = bar.get_height()
            xy = (bar.get_x() + bar.get_width() / 2.0, val)
            xytext = (0, offset if val >= 0 else -offset)
            ha, va = "center", ("bottom" if val >= 0 else "top")
        ax.annotate(
            fmt.format(val), xy=xy, xytext=xytext, textcoords="offset points",
            ha=ha, va=va, fontsize=fontsize, color=color, fontweight=fontweight,
        )


def make_cobalt_cmap(name: str = "mindtrace_cobalt") -> LinearSegmentedColormap:
    """Return a clean white-to-cobalt sequential colormap for heatmaps."""
    return LinearSegmentedColormap.from_list(
        name, ["#F8FAFC", COBALT_SOFT, "#93C5FD", COBALT, COBALT_DARK]
    )


def save_figure(
    fig: Figure, path: str | Path | None = None, *, dpi: int = 300,
    pad_inches: float = 0.18, figures_dir: str | Path | None = None,
    show: bool = False, close: bool = False,
) -> Path | None:
    """Save a figure with tight bounds (no clipped labels) and optional display."""
    out_path: Path | None = None
    if path is not None:
        out_path = Path(path)
        if not out_path.is_absolute():
            if figures_dir is not None:
                out_path = Path(figures_dir) / out_path
            elif out_path.parent == Path("."):
                out_path = DEFAULT_FIGURES_DIR / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            out_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches,
            facecolor=fig.get_facecolor(),
        )
    if show:
        plt.show()
    if close:
        plt.close(fig)
    return out_path
