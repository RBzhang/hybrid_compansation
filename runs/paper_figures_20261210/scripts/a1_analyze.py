r"""A1: reference-alignment quality figures + PRAF swap summary.

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A1.

Panels:
  (a) five rates: mean aligned-reference PSNR against the clean target, for the
      four estimation variants (none / raw / sfp / gt);
  (b) Key-slot alignment quality vs temporal distance d=1..9, same four variants;
  (c) final PRAF PSNR by variant (keys-only and all-slots scopes), if the swap
      runs exist.

Outputs: figures/alignment_quality.{png,pdf}, figures/flow_source_final.{png,pdf}
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RATES = (100, 200, 300, 400, 500)
MODES = ("none", "raw", "sfp", "gt")
COLORS = {"none": "#8C8C8C", "raw": "#4C72B0", "sfp": "#C44E52", "gt": "#55A868"}
NICE = {"none": "no alignment", "raw": "raw-target flow",
        "sfp": "SFP-target flow (shipped)", "gt": "GT-target flow (oracle)"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a1", default="paper_out/20261210/A1")
    parser.add_argument("--out", default="paper_out/20261210/A1")
    args = parser.parse_args()
    root = Path(args.a1)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    # streaming aggregation: (mode, kind, rate) and (mode, distance) for keys
    sums: dict[tuple, list[float]] = {}
    key_by_distance: dict[tuple, list[float]] = {}
    with (root / "ref_quality.csv").open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mode, kind, rate = row["mode"], row["kind"], int(row["rate"])
            value = float(row["psnr_full"])
            sums.setdefault((mode, kind, rate), []).append(value)
            if kind == "key":
                key_by_distance.setdefault((mode, int(row["distance"])), []).append(value)

    fig = plt.figure(figsize=(12.6, 4.0))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.28)

    ax = fig.add_subplot(grid[0, 0])
    width = 0.2
    x = np.arange(len(RATES))
    for index, mode in enumerate(MODES):
        values = [
            float(np.mean(sums[(mode, "key", rate)] + sums[(mode, "neighbor", rate)]))
            for rate in RATES
        ]
        ax.bar(x + (index - 1.5) * width, values, width, color=COLORS[mode], label=NICE[mode])
    ax.set_xticks(x, [f"{rate}" for rate in RATES])
    ax.set_xlabel("pixel rate (kSPS)")
    ax.set_ylabel("aligned reference PSNR vs clean target (dB)")
    ax.set_title("(a) All eight slots, by rate", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.2, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, -0.42))
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax = fig.add_subplot(grid[0, 1])
    distances = list(range(1, 10))
    for mode in MODES:
        values = [float(np.mean(key_by_distance[(mode, d)])) for d in distances]
        ax.plot(distances, values, marker="o", markersize=4, linewidth=1.5,
                color=COLORS[mode], label=NICE[mode])
    ax.set_xlabel("distance |t - Key| (frames)")
    ax.set_ylabel("aligned Key PSNR vs clean target (dB)")
    ax.set_title("(b) Digital-Key slots vs temporal distance", fontsize=10, loc="left")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, fontsize=7.5)

    fig.suptitle("A1: alignment helps, and the flow source matters mostly at short distance",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"alignment_quality.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "key_psnr_by_distance": {
            mode: {str(d): round(float(np.mean(key_by_distance[(mode, d)])), 4) for d in distances}
            for mode in MODES
        },
        "all_slots_by_rate": {
            mode: {
                str(rate): round(
                    float(np.mean(sums[(mode, "key", rate)] + sums[(mode, "neighbor", rate)])), 4
                )
                for rate in RATES
            }
            for mode in MODES
        },
    }
    (out / "alignment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # --- final PRAF comparison, if the swap runs exist --------------------
    variants = {
        "sfp baseline": ("sfp", "all"),
        "raw keys": ("raw", "keys"),
        "raw all": ("raw", "all"),
        "gt keys": ("gt", "keys"),
        "gt all": ("gt", "all"),
    }
    results = {}
    for label, (mode, scope) in variants.items():
        path = out / f"praf_{mode}_{scope}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            results[label] = {
                "per_rate": {rate: payload["rates"][str(rate)]["metrics"]["psnr"]["mean"]
                             for rate in RATES},
                "mean": float(np.mean([
                    payload["rates"][str(rate)]["metrics"]["psnr"]["mean"] for rate in RATES
                ])),
                "paired": payload.get("paired_vs_sfp"),
            }
    if results:
        # deltas against the shipped SFP-flow baseline, with the paired 95% CI
        fig, ax = plt.subplots(figsize=(7.2, 3.9))
        labels = [label for label in results if label != "sfp baseline"]
        deltas = [results[label]["paired"]["delta_psnr_mean"] for label in labels]
        lower = [results[label]["paired"]["delta_psnr_mean"] - results[label]["paired"]["ci95"][0]
                 for label in labels]
        upper = [results[label]["paired"]["ci95"][1] - results[label]["paired"]["delta_psnr_mean"]
                 for label in labels]
        colors = ["#4C72B0", "#2F4B7C", "#55A868", "#2F6B3A"][: len(labels)]
        bars = ax.bar(labels, deltas, color=colors, width=0.55)
        ax.errorbar(labels, deltas, yerr=[lower, upper], fmt="none", ecolor="black",
                    capsize=5, linewidth=1)
        ax.axhline(0.0, color="0.4", linewidth=0.9, linestyle="--")
        for bar, label in zip(bars, labels):
            value = results[label]["paired"]["delta_psnr_mean"]
            ax.text(bar.get_x() + bar.get_width() / 2, value,
                    f"{value:+.3f}\nabs {results[label]['mean']:.2f}",
                    ha="center", va="bottom" if value >= 0 else "top", fontsize=7.5)
        ax.set_ylabel("delta PSNR vs shipped SFP flow (dB)")
        ax.set_title("A1: final restoration when only the flow source changes", fontsize=10)
        ax.set_ylim(min(min(deltas), 0) - 0.4, max(max(deltas), 0) + 0.4)
        plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(out / "figures" / f"flow_source_final.{suffix}", dpi=220,
                        bbox_inches="tight")
        plt.close(fig)
        (out / "final_comparison.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(json.dumps({k: round(v["mean"], 4) for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
