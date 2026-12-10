r"""A6 figure: what the digital Keys are worth when no GT pixel may enter.

Reads the A6 all-analog ablation and the A2 five-rate table, draws the deployable
ladder Raw -> SFP -> all-analog references -> hybrid PRAF, and writes a merged
summary.json next to the figure.  No model is run.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a6", default="runs/paper_figures_20261210/A6/praf_analog_all.json")
    parser.add_argument("--a2", default="runs/paper_figures_20261210/A2/summary.json")
    parser.add_argument("--out", default="paper_out/A6_add")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    a6 = json.loads(Path(args.a6).read_text(encoding="utf-8"))
    a2 = json.loads(Path(args.a2).read_text(encoding="utf-8"))

    analog = {rate: float(a6["rates"][str(rate)]["metrics"]["psnr"]["mean"]) for rate in RATES}
    analog_mean = float(np.mean(list(analog.values())))
    systems = {
        "Raw received": {rate: a2["systems"]["raw"][str(rate)]["psnr_mean"] for rate in RATES},
        "SFP 24k+FFT": {rate: a2["systems"]["sfp24k"][str(rate)]["psnr_mean"] for rate in RATES},
        "All-analog refs": analog,
        "Hybrid PRAF": {rate: a2["systems"]["praf"][str(rate)]["psnr_mean"] for rate in RATES},
    }
    means = {name: float(np.mean(list(values.values()))) for name, values in systems.items()}

    summary = {
        "task": "A6 strict no-digital-reference ablation",
        "definition": "every reference slot = SFP of the received frame at that time, "
                      "warped by Farneback from the raw received target",
        "per_rate": {name: {str(rate): round(values[rate], 4) for rate in RATES}
                     for name, values in systems.items()},
        "means": {name: round(value, 4) for name, value in means.items()},
        "deltas": {
            "all_analog_minus_sfp": round(means["All-analog refs"] - means["SFP 24k+FFT"], 4),
            "hybrid_minus_all_analog": round(means["Hybrid PRAF"] - means["All-analog refs"], 4),
            "hybrid_minus_sfp": round(means["Hybrid PRAF"] - means["SFP 24k+FFT"], 4),
        },
        "paired_hybrid_minus_all_analog": a6.get("paired_vs_sfp"),
        "caveat": "fixed-weight out-of-distribution ablation; a retrained pure-analog "
                  "model could do better than the all-analog bar.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    labels = list(systems)
    values = [means[name] for name in labels]
    colors = ["#8C8C8C", "#55A868", "#8172B2", "#C44E52"]
    bars = ax.bar(labels, values, color=colors, width=0.58)
    sfp = means["SFP 24k+FFT"]
    ax.axhline(sfp, color="0.4", linestyle="--", linewidth=0.9)
    for bar, name in zip(bars, labels):
        delta = means[name] - sfp
        caption = f"{means[name]:.2f}" if abs(delta) < 1e-6 else f"{means[name]:.2f}\n({delta:+.2f})"
        ax.text(bar.get_x() + bar.get_width() / 2, means[name], caption,
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("PSNR, five-rate mean (dB)")
    ax.set_title("A6: no GT pixel in any reference slot", fontsize=10)
    ax.set_ylim(18, 32.5)
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"analog_only.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary["means"], indent=2))
    print(json.dumps(summary["deltas"], indent=2))


if __name__ == "__main__":
    main()
