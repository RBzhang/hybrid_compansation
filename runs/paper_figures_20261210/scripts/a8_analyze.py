r"""A8 analysis: unified source degradation, fixed-weight PRAF at L=5.

Compares the shipped clean-source run (A2) with the three degraded-source caches
built by build_a8_unified.py and evaluated by run_a8_eval.ps1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RATES = (100, 200, 300, 400, 500)
CONDITIONS = ("noise30", "noise20", "drop30")
NICE = {"baseline": "clean sources (shipped)", "noise30": "30 dB noise",
        "noise20": "20 dB noise", "drop30": "30% blocks"}
COLORS = {"baseline": "#4C72B0", "noise30": "#DD8452", "noise20": "#C44E52",
          "drop30": "#55A868"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a8", default="paper_out/A8")
    parser.add_argument("--a2", default="runs/paper_figures_20261210/A2/summary.json")
    parser.add_argument("--out", default="paper_out/A8")
    args = parser.parse_args()
    a8 = Path(args.a8)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    a2 = json.loads(Path(args.a2).read_text(encoding="utf-8"))
    series = {"baseline": {rate: float(a2["systems"]["praf"][str(rate)]["psnr_mean"])
                           for rate in RATES}}
    paired = {}
    for condition in CONDITIONS:
        payload = json.loads((a8 / f"praf_{condition}.json").read_text(encoding="utf-8"))
        series[condition] = {
            rate: float(payload["rates"][str(rate)]["metrics"]["psnr"]["mean"])
            for rate in RATES
        }
        paired[condition] = payload["paired_vs_sfp"]

    means = {name: float(np.mean(list(values.values()))) for name, values in series.items()}
    summary = {
        "task": "A8 unified source-reference degradation",
        "scope": "L=5, 27 test scenes, 2160 frames/rate, fixed PRAF weights",
        "per_rate": {name: {str(rate): round(values[rate], 4) for rate in RATES}
                     for name, values in series.items()},
        "means": {name: round(value, 4) for name, value in means.items()},
        "delta_vs_baseline": {name: round(means[name] - means["baseline"], 4)
                              for name in series if name != "baseline"},
        "paired_vs_baseline": paired,
        "caveat": "fixed-weight out-of-distribution ablation; the perturbation is applied "
                  "to the source before warping, so the warp sees degraded content (the "
                  "difference from A4, which perturbs the already-warped slots).",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    fig = plt.figure(figsize=(11.0, 3.9))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.25)

    ax = fig.add_subplot(grid[0, 0])
    width = 0.2
    x = np.arange(len(RATES))
    for index, name in enumerate(("baseline", *CONDITIONS)):
        values = [series[name][rate] for rate in RATES]
        ax.bar(x + (index - 1.5) * width, values, width, color=COLORS[name], label=NICE[name])
    ax.set_xticks(x, [f"{rate}" for rate in RATES])
    ax.set_xlabel("pixel rate (kSPS)")
    ax.set_ylabel("PRAF PSNR (dB)")
    ax.set_title("(a) Fixed weights, degraded reference sources", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax = fig.add_subplot(grid[0, 1])
    labels = [NICE[name] for name in CONDITIONS]
    values = [paired[name]["delta_psnr_mean"] for name in CONDITIONS]
    lower = [paired[name]["delta_psnr_mean"] - paired[name]["ci95"][0] for name in CONDITIONS]
    upper = [paired[name]["ci95"][1] - paired[name]["delta_psnr_mean"] for name in CONDITIONS]
    ax.bar(labels, values, color=[COLORS[name] for name in CONDITIONS], width=0.55)
    ax.errorbar(labels, values, yerr=[lower, upper], fmt="none", ecolor="black",
                capsize=4, linewidth=1)
    ax.axhline(0, color="0.4", linewidth=0.8)
    for index, (value, name) in enumerate(zip(values, CONDITIONS)):
        ax.text(index, value, f"{value:+.2f}\nwin {paired[name]['win_rate']:.1%}",
                ha="center", va="top" if value < 0 else "bottom", fontsize=7)
    ax.set_ylabel("delta PSNR vs clean sources (dB)")
    ax.set_title("(b) Paired loss, 10,800 frames", fontsize=10, loc="left")
    ax.set_ylim(min(values) * 1.16, 0.25)
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    fig.suptitle("A8: degrading every reference source before re-alignment", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"a8_unified.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary["means"], indent=2))
    print(json.dumps(summary["delta_vs_baseline"], indent=2))


if __name__ == "__main__":
    main()
