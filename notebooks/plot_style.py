"""Shared matplotlib style for DR-Gym publication figures.

Import this module at the top of notebooks to get consistent styling:
    from plot_style import apply_style, COLORS, save_pub_figure
"""

from pathlib import Path
from typing import Optional

import matplotlib as mpl
import matplotlib.pyplot as plt

# Color palette (colorblind-friendly)
COLORS = {
    "no_credit": "#999999",
    "uniform": "#4477AA",
    "rule_based": "#EE6677",
    "budget_aware": "#228833",
    "forecast_aware": "#BB5566",
    "ppo": "#CCBB44",
    "cvar_ppo": "#66CCEE",
    "wcsac": "#AA3377",
    # Customer types
    "price_sensitive": "#E69F00",
    "eco_conscious": "#56B4E9",
    "neutral": "#009E73",
    "reluctant": "#F0E442",
    # General
    "primary": "#4477AA",
    "secondary": "#EE6677",
    "accent": "#228833",
}

FIGURE_DIR = Path(__file__).parent.parent / "figures"


def apply_style() -> None:
    """Apply publication-quality matplotlib style."""
    plt.style.use("seaborn-v0_8-whitegrid")
    mpl.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.figsize": (7, 4.5),
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "lines.linewidth": 1.5,
            "lines.markersize": 6,
        }
    )


def save_pub_figure(
    fig,
    name: str,
    fig_dir: Optional[Path] = None,
    formats: tuple = ("pdf", "png"),
    dpi: int = 300,
) -> None:
    """Save figure in publication formats (PDF + PNG).

    Args:
        fig: Matplotlib figure.
        name: Base filename (without extension).
        fig_dir: Output directory (defaults to FIGURE_DIR).
        formats: Tuple of output format strings.
        dpi: Resolution for raster formats.
    """
    out_dir = fig_dir or FIGURE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(out_dir / f"{name}.{fmt}", dpi=dpi, bbox_inches="tight")
