from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch


ROOT = Path(__file__).resolve().parent


COLORS = {
    "input": "#DCEBFA",
    "target": "#E7F4E4",
    "key": "#FDE8D7",
    "feature": "#EDE3F7",
    "align": "#F8E3EE",
    "fusion": "#FCEFC7",
    "output": "#DDF2EF",
    "text": "#20252B",
    "edge": "#56616B",
    "muted": "#66727D",
}


def box(ax, xy, width, height, text, color, *, fontsize=9, weight="normal", lw=1.2):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=lw,
        edgecolor=COLORS["edge"],
        facecolor=color,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        color=COLORS["text"],
        fontsize=fontsize,
        fontweight=weight,
        linespacing=1.15,
        zorder=4,
    )
    return patch


def arrow(ax, start, end, *, color=COLORS["edge"], lw=1.25, style="-|>", rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=11,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            zorder=2,
        )
    )


def label(ax, xy, text, *, fontsize=8, color=COLORS["muted"], ha="center", va="center"):
    ax.text(xy[0], xy[1], text, fontsize=fontsize, color=color, ha=ha, va=va, zorder=5)


def setup_axis(ax, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(
        0.02,
        0.97,
        title,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color=COLORS["text"],
    )


def draw_reference_warp(ax):
    setup_axis(ax, "(a) ReferenceWarpNet: bidirectional Clean-Key restoration")

    # Inputs.
    box(ax, (0.02, 0.44), 0.12, 0.10, "No-Key\n$y_t$", COLORS["input"], weight="bold")
    box(ax, (0.02, 0.72), 0.12, 0.10, "Prev Clean-Key\n$x_{k^-}$", COLORS["key"])
    box(ax, (0.02, 0.16), 0.12, 0.10, "Next Clean-Key\n$x_{k^+}$", COLORS["key"])

    # Encoders.
    box(ax, (0.19, 0.44), 0.14, 0.10, "Target encoder\n$f_t^1,f_t^2,f_t^3$", COLORS["feature"])
    box(ax, (0.19, 0.72), 0.14, 0.10, "Shared Key encoder\n$f_k^1,f_k^2,f_k^3$", COLORS["feature"])
    box(ax, (0.19, 0.16), 0.14, 0.10, "Shared Key encoder\n$f_k^1,f_k^2,f_k^3$", COLORS["feature"])

    arrow(ax, (0.14, 0.49), (0.19, 0.49))
    arrow(ax, (0.14, 0.77), (0.19, 0.77))
    arrow(ax, (0.14, 0.21), (0.19, 0.21))

    # Alignment paths.
    box(ax, (0.39, 0.66), 0.17, 0.12, "Flow / offset warp\nat 1/4, 1/8 scale", COLORS["align"], fontsize=8)
    box(ax, (0.39, 0.22), 0.17, 0.12, "Flow / offset warp\nat 1/4, 1/8 scale", COLORS["align"], fontsize=8)
    arrow(ax, (0.33, 0.77), (0.39, 0.72))
    arrow(ax, (0.33, 0.49), (0.39, 0.72), rad=0.16)
    arrow(ax, (0.33, 0.21), (0.39, 0.28))
    arrow(ax, (0.33, 0.49), (0.39, 0.28), rad=-0.16)
    label(ax, (0.365, 0.61), "$f_t^2,f_t^3$", fontsize=7)
    label(ax, (0.365, 0.36), "$f_t^2,f_t^3$", fontsize=7)

    # Fusion/gating.
    box(ax, (0.62, 0.40), 0.15, 0.20, "Similarity +\nmetadata gate\n$w^-,w^+$", COLORS["fusion"], fontsize=8, weight="bold")
    arrow(ax, (0.56, 0.72), (0.62, 0.51))
    arrow(ax, (0.56, 0.28), (0.62, 0.49))
    box(ax, (0.39, 0.43), 0.17, 0.10, "Target feature\n$f_t^3$", COLORS["feature"], fontsize=8)
    arrow(ax, (0.33, 0.49), (0.39, 0.48))
    arrow(ax, (0.56, 0.48), (0.62, 0.48))

    box(ax, (0.81, 0.40), 0.14, 0.20, "Key memory\nfusion\n$\\hat f^3$", COLORS["fusion"], fontsize=8, weight="bold")
    arrow(ax, (0.77, 0.50), (0.81, 0.50))

    # Decoder and output.
    box(ax, (0.81, 0.70), 0.14, 0.10, "Pyramid decoder\n+ skip $f_t^2,f_t^1$", COLORS["feature"], fontsize=8)
    arrow(ax, (0.88, 0.60), (0.88, 0.70))
    box(ax, (0.81, 0.16), 0.14, 0.10, "Residual head\n$\\Delta_t$", COLORS["output"], fontsize=8)
    arrow(ax, (0.88, 0.40), (0.88, 0.26))
    box(ax, (0.81, 0.02), 0.14, 0.08, "Restored\n$\\hat x_t$", COLORS["output"], fontsize=8, weight="bold")
    arrow(ax, (0.88, 0.16), (0.88, 0.10))
    arrow(ax, (0.14, 0.49), (0.81, 0.06), color=COLORS["muted"], lw=1.0, rad=-0.28)
    label(ax, (0.48, 0.08), "global residual:  $\\hat x_t = clip(y_t + \\Delta_t)$", fontsize=7)

    # Scale annotations.
    label(ax, (0.255, 0.36), "1× / 1⁄2× / 1⁄4×", fontsize=7)
    label(ax, (0.695, 0.34), "confidence-weighted\nbidirectional memory", fontsize=7)


def draw_nafnet(ax):
    setup_axis(ax, "(b) NAFNet baseline: single-frame denoising")

    box(ax, (0.03, 0.44), 0.13, 0.11, "Noisy No-Key\n$y_t$", COLORS["input"], weight="bold")
    box(ax, (0.22, 0.44), 0.15, 0.11, "Intro conv\n$1\\rightarrow C$", COLORS["feature"])
    arrow(ax, (0.16, 0.495), (0.22, 0.495))

    box(ax, (0.42, 0.68), 0.16, 0.11, "Encoder 1\nNAFBlocks ×2\n$H\\times W$", COLORS["feature"], fontsize=8)
    box(ax, (0.42, 0.44), 0.16, 0.11, "Encoder 2\nNAFBlocks ×2\n$H/2\\times W/2$", COLORS["feature"], fontsize=8)
    box(ax, (0.42, 0.20), 0.16, 0.11, "Encoder 3\nNAFBlocks ×4\n$H/4\\times W/4$", COLORS["feature"], fontsize=8)
    arrow(ax, (0.37, 0.495), (0.42, 0.495))
    arrow(ax, (0.50, 0.68), (0.50, 0.555))
    arrow(ax, (0.50, 0.44), (0.50, 0.31))

    box(ax, (0.65, 0.20), 0.16, 0.11, "Middle\nNAFBlocks ×4", COLORS["align"], fontsize=8, weight="bold")
    arrow(ax, (0.58, 0.255), (0.65, 0.255))

    box(ax, (0.65, 0.44), 0.16, 0.11, "Upsample + skip\nDecoder 1", COLORS["feature"], fontsize=8)
    box(ax, (0.65, 0.68), 0.16, 0.11, "Upsample + skip\nDecoder 2/3", COLORS["feature"], fontsize=8)
    arrow(ax, (0.73, 0.31), (0.73, 0.44))
    arrow(ax, (0.73, 0.55), (0.73, 0.68))
    arrow(ax, (0.58, 0.735), (0.65, 0.735), color=COLORS["muted"], lw=1.0)
    arrow(ax, (0.58, 0.495), (0.65, 0.495), color=COLORS["muted"], lw=1.0)
    label(ax, (0.60, 0.63), "skip", fontsize=7)
    label(ax, (0.60, 0.39), "skip", fontsize=7)

    box(ax, (0.86, 0.44), 0.11, 0.11, "Ending conv\n$\\Delta_t$", COLORS["output"], fontsize=8)
    arrow(ax, (0.81, 0.495), (0.86, 0.495))
    box(ax, (0.86, 0.20), 0.11, 0.11, "Residual add\n+ clamp", COLORS["fusion"], fontsize=8)
    arrow(ax, (0.915, 0.44), (0.915, 0.31))
    box(ax, (0.86, 0.02), 0.11, 0.08, "Restored\n$\\hat x_t$", COLORS["output"], fontsize=8, weight="bold")
    arrow(ax, (0.915, 0.20), (0.915, 0.10))
    arrow(ax, (0.16, 0.495), (0.86, 0.06), color=COLORS["muted"], lw=1.0, rad=-0.22)
    label(ax, (0.52, 0.08), "no Key encoder, no temporal fusion", fontsize=7)

    # Block legend inside panel.
    ax.text(
        0.03,
        0.88,
        "NAFBlock = LayerNorm2d → depthwise conv → SimpleGate → SCA → FFN",
        fontsize=7.2,
        color=COLORS["muted"],
        ha="left",
        va="center",
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.4), gridspec_kw={"wspace": 0.04})
    draw_reference_warp(axes[0])
    draw_nafnet(axes[1])

    legend_handles = [
        Patch(facecolor=COLORS["input"], edgecolor=COLORS["edge"], label="received frame"),
        Patch(facecolor=COLORS["key"], edgecolor=COLORS["edge"], label="lossless Key"),
        Patch(facecolor=COLORS["feature"], edgecolor=COLORS["edge"], label="feature transform"),
        Patch(facecolor=COLORS["align"], edgecolor=COLORS["edge"], label="alignment / NAF blocks"),
        Patch(facecolor=COLORS["fusion"], edgecolor=COLORS["edge"], label="fusion / residual"),
        Patch(facecolor=COLORS["output"], edgecolor=COLORS["edge"], label="restored output"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.text(
        0.5,
        0.035,
        "Figure: Architecture overview under the non-key-only evaluation protocol.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.98, bottom=0.10)

    fig.savefig(ROOT / "architecture_overview.png", dpi=300, bbox_inches="tight")
    fig.savefig(ROOT / "architecture_overview.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

