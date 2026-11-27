"""Matplotlib settings shared by all the figures in the paper.

Figures are made at the size they're printed at, so the fonts end up the
same size everywhere.
"""
from pathlib import Path

import matplotlib.pyplot as plt

# \linewidth of the paper, from \showthe\linewidth in Overleaf
LINEWIDTH_PT = 382.56496
PT_PER_IN = 72.27

ROW_HEIGHT_IN = 1.9
MARGINS_IN = dict(left=0.48, right=0.08, bottom=0.40, top=0.08)  # inches

BASE_PT = 6
SMALL_PT = 6

STYLE = {
    "font.size": BASE_PT,
    "axes.labelsize": BASE_PT,
    "axes.titlesize": BASE_PT,
    "figure.labelsize": BASE_PT,
    "legend.fontsize": SMALL_PT,
    "xtick.labelsize": SMALL_PT,
    "ytick.labelsize": SMALL_PT,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.formatter.use_mathtext": True,
    "pdf.fonttype": 42,
    "savefig.format": "pdf",
    "lines.linewidth": 1.2,
    "axes.linewidth": 0.6,
    "axes.grid": False,
    "axes.labelpad": 2.0,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "legend.frameon": False,
}


def apply_style():
    plt.rcParams.update(STYLE)


def width_in(fraction=1.0):
    """Width in inches of a fraction of \\linewidth."""
    return LINEWIDTH_PT * fraction / PT_PER_IN


def panel(fraction=1.0, height_in=ROW_HEIGHT_IN, margins=None, **subplot_kw):
    """plt.subplots, but the figure is `fraction` of \\linewidth wide and the
    margins are fixed in inches so panels in the same row line up.
    """
    m = {**MARGINS_IN, **(margins or {})}
    w = width_in(fraction)
    fig, ax = plt.subplots(figsize=(w, height_in), layout=None, **subplot_kw)
    fig.subplots_adjust(
        left=m["left"] / w,
        right=1 - m["right"] / w,
        bottom=m["bottom"] / height_in,
        top=1 - m["top"] / height_in,
    )
    return fig, ax


def save(fig, path):
    # no bbox_inches="tight" here, it would change the figure size
    path = Path(path)
    if path.suffix != ".pdf":
        path = path.with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def caption_margin(margins=None):
    """\\captionsetup line that centres the subfigure label under the axes."""
    m = {**MARGINS_IN, **(margins or {})}
    return f"\\captionsetup{{margin={{{m['left']}in,{m['right']}in}}}}"


# Rows of panels that sit next to each other need the same height and
# top/bottom margins.

# Fig. 6: degree stats (0.56) + degree distribution (0.42)
DEG_ROW_HEIGHT = width_in(0.56) * 5 / 7
DEG_ROW_TOP_IN = 0.17  # legend goes here
DEG_ROW_BOTTOM_IN = 0.34

# Fig. 7 and 8
PROP_FRACTION = 0.48
PROP_ROW_HEIGHT = width_in(PROP_FRACTION) * 0.62
PROP_MARGINS_IN = dict(left=0.52, right=0.04, top=0.04, bottom=0.30)
