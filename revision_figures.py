r"""Revision figures with their numeric sources (P0-B1 density, P1-A source ablation)."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
M = REV / "metrics"
FIG = REV / "figures"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def figure_density() -> None:
    rows = read(M / "u1_per_condition.csv")
    fig, axis = plt.subplots(figsize=(5.0, 3.4))
    for label, prefix, color in (("U1 new five", "att_", "tab:blue"),
                                 ("U1 old five", "orig_", "tab:green")):
        means = []
        for level in (5, 10, 20):
            selected = [float(r["psnr_mean"]) for r in rows
                        if r["L"] == str(level) and r["method"] == "praf"
                        and r["condition_id"].startswith(prefix)]
            means.append(np.mean(selected))
        axis.plot([5, 10, 20], means, marker="o", color=color, label=label)
        for level, value in zip((5, 10, 20), means):
            axis.annotate(f"{value:.2f}", (level, value), textcoords="offset points",
                          xytext=(0, 5), ha="center", fontsize=7)
    ten = []
    for level in (5, 10, 20):
        selected = [float(r["psnr_mean"]) for r in rows
                    if r["L"] == str(level) and r["method"] == "praf"]
        ten.append(np.mean(selected))
    axis.plot([5, 10, 20], ten, marker="s", linestyle="--", color="0.2", label="ten-condition equal")
    axis.set_xlabel("L (Key spacing, frames)")
    axis.set_ylabel("PRAF PSNR (dB, per-frame mean)")
    axis.set_title("U1 fixed weights: reference density (27 test scenes)")
    axis.grid(alpha=0.3)
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"F-REV1_u1_density.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def figure_source() -> None:
    rows = read(M / "source_ablation.csv")
    variants = ("m0", "m1", "m2", "m3")
    names = {"m0": "M0 normal", "m1": "M1 target\nproxy", "m2": "M2 neighbours\nproxy",
             "m3": "M3 all proxy"}
    conditions = ["att_r300_a000", "att_r300_a080", "att_r300_a090"]
    width = 0.2
    fig, axis = plt.subplots(figsize=(6.2, 3.4))
    for index, condition_id in enumerate(conditions):
        for variant_index, variant in enumerate(variants):
            row = next(r for r in rows if r["variant"] == variant
                       and r["method"] == "praf" and r["condition_id"] == condition_id)
            x = index + (variant_index - 1.5) * width
            axis.bar(x, float(row["psnr_mean"]), width, label=names[variant] if index == 0 else None)
    axis.set_xticks(range(len(conditions)))
    axis.set_xticklabels([c.replace("att_r300_a", "") + " dB" for c in conditions])
    axis.set_ylabel("PRAF PSNR (dB, condition mean)")
    axis.set_title("P1-A source ablation (U1, L=10, 27 test scenes)")
    axis.legend(frameon=False, fontsize=7, ncol=4, loc="upper center",
                bbox_to_anchor=(0.5, -0.12))
    axis.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"F-REV2_source_ablation.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    figure_density()
    figure_source()
    print("wrote revision figures")


if __name__ == "__main__":
    main()
