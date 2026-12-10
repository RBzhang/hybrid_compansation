r"""Unified plotting style for the final paper figures (third round).

Palette and marker/line rules come from docs/PAPER_FIGURE_PRESENTATION_STANDARD.md:
    Raw            #586779  square,  dashed
    SFP            #087E83  triangle, dashed
    Gated-Fusion   #2458A6  diamond, dash-dot
    PRAF / PRAF-S  #7052A0  circle, solid
    Specialist     #B66B18  square, dash-dot
PRAF-DA and PRAF-Ens get their own colours in the same family.
Oracle/GT diagnostics are a separate semantic group (green) and always labelled.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = {
    "Raw": {"color": "#586779", "marker": "s", "linestyle": "--"},
    "SFP": {"color": "#087E83", "marker": "^", "linestyle": "--"},
    "Gated-Fusion": {"color": "#2458A6", "marker": "D", "linestyle": "-."},
    "PRAF": {"color": "#7052A0", "marker": "o", "linestyle": "-"},
    "PRAF-DA": {"color": "#B66B18", "marker": "s", "linestyle": "-."},
    "PRAF-Ens": {"color": "#A04E8C", "marker": "P", "linestyle": "-"},
    "Specialist": {"color": "#B66B18", "marker": "s", "linestyle": "-."},
    "GT-oracle": {"color": "#3E8E41", "marker": "*", "linestyle": ":"},
}

FONT = {"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "figure.dpi": 300, "savefig.dpi": 300}


def apply() -> None:
    plt.rcParams.update(FONT)
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["grid.linewidth"] = 0.6
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["pdf.fonttype"] = 42


def style_of(name: str) -> dict:
    return METHODS.get(name, {"color": "#444444", "marker": "o", "linestyle": "-"})


def asymmetric_errors(means, lowers, uppers):
    return [[m - l for m, l in zip(means, lowers)], [u - m for m, u in zip(means, uppers)]]


def save(fig, path_stem) -> None:
    """Save a 300-dpi PNG and a vector PDF with the same stem."""
    fig.savefig(str(path_stem) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(path_stem) + ".pdf", bbox_inches="tight")
    plt.close(fig)
