"""Shared figure settings for the paper.

Usage in a notebook:

    import figstyle as fs
    fs.apply_style()

    fig, ax = fs.panel(0.56)          # 56% of \\linewidth, default row height
    ...
    fs.save(fig, "figures/final/deg_stats")

Every panel is created at its exact printed size, so LaTeX never rescales it
and fonts come out at the sizes set below in every figure.
"""
from pathlib import Path

import matplotlib.pyplot as plt

# --- Document geometry ----------------------------------------------------
# Measure once in Overleaf: put \showthe\linewidth inside a figure environment
# (before any subfigure) and copy the value here, in pt.
LINEWIDTH_PT = 382.56496
PT_PER_IN = 72.27

# Default height for a row of side-by-side panels, in inches.
ROW_HEIGHT_IN = 1.9

# Fixed margins around the axes box, in inches. Same values in every panel
# keep the axes aligned across panels of different widths.
MARGINS_IN = dict(left=0.48, right=0.08, bottom=0.40, top=0.08)

# --- Fonts ------------------------------------------------------------------
BASE_PT = 6    # body text of the paper is usually 10pt; ~9 in figures reads well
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
    "pdf.fonttype": 42,        # embed TrueType fonts; text stays selectable
    "savefig.format": "pdf",
    "lines.linewidth": 1.2,
    "axes.linewidth": 0.6,
    "legend.frameon": False,
}


def apply_style():
    """Apply the shared rcParams. Call once at the top of each notebook."""
    plt.rcParams.update(STYLE)


def width_in(fraction=1.0):
    """Width in inches of `fraction` of \\linewidth."""
    return LINEWIDTH_PT * fraction / PT_PER_IN


def panel(fraction=1.0, height_in=ROW_HEIGHT_IN, margins=None, **subplot_kw):
    """Create a figure that is exactly `fraction` of \\linewidth wide.

    Margins are fixed in inches (see MARGINS_IN), so panels of different
    widths in the same row have their x-axes at the same height.
    Extra keyword arguments go to plt.subplots (e.g. ncols=2, sharey=True).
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
    """Save as PDF at the exact figure size (no tight cropping).

    `path` can be a str or a pathlib.Path; ".pdf" is added if missing and
    the parent folder is created if needed.
    """
    path = Path(path)
    if path.suffix != ".pdf":
        path = path.with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)  # deliberately no bbox_inches="tight"
    return path


def caption_margin(margins=None):
    """LaTeX \\captionsetup margin that centres "(a)" under the axes box."""
    m = {**MARGINS_IN, **(margins or {})}
    return f"\\captionsetup{{margin={{{m['left']}in,{m['right']}in}}}}"

# --- Shared rows -------------------------------------------------------------
# Panels shown side by side must share height and top/bottom margins so their
# axes line up. Define each row once here and use it from every notebook.

# Degree figure: (a) statistics vs alpha (0.56) + (b) degree distribution (0.42)
DEG_ROW_HEIGHT = width_in(0.56) * 5 / 7
DEG_ROW_TOP_IN = 0.17       # room for the legend above panel (a)
DEG_ROW_BOTTOM_IN = 0.34