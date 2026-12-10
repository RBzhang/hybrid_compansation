r"""A1-R analysis: reference-quality figure and final PRAF comparison.

Reads the per-slot metrics (ref_quality.csv), the four swap results and the shipped
baseline, then draws:

    (a) reference PSNR by rate, split into digital Keywords vs analog neighbours
    (b) digital-Key reference PSNR vs temporal distance, duplicated tail slots removed
    (c) final PRAF mean PSNR per variant with the paired scene-level CI

The baseline 29.34 dB is asserted to within 0.02 dB as the revision requires.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODES = ("none", "raw", "sfp", "gt")
COLORS = {"raw": "#4C72B0", "sfp": "#C44E52", "gt": "#55A868"}
NICE = {"raw": "raw-target flow", "sfp": "SFP-target flow (shipped)",
        "gt": "GT-target flow (oracle)"}
RATES = (100, 200, 300, 400, 500)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="rev_work/results/A1R")
    parser.add_argument("--baseline-dump", default="runs/analog_burstk6_base64_48k_ssim_v1/test_best_ema.samples.jsonl")
    parser.add_argument("--out", default="rev_work/results/A1R")
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    # baseline reproduction
    baseline_psnr = {}
    with Path(args.baseline_dump).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            baseline_psnr.setdefault(int(row["rate"]), []).append(float(row["psnr"]))
    baseline_mean = float(np.mean([np.mean(v) for v in baseline_psnr.values()]))

    # per-slot metrics
    psnr_kind = defaultdict(list)
    key_distance = defaultdict(list)
    with (results / "ref_quality.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            mode = row["mode"]
            psnr_kind[(mode, int(row["rate"]), row["kind"])].append(float(row["psnr"]))
            if mode == "sfp" or True:
                pass
            if row["kind"] == "digital" and int(row["duplicated"]) == 0 and int(row["slot"]) >= 6:
                key_distance[(mode, int(row["distance"]))].append(float(row["psnr"]))

    variants = {
        "raw_independent": ("raw", "only independent Key slots"),
        "raw_digital_derived": ("raw", "Key slots + Key-hit neighbours"),
        "raw_all": ("raw", "all eight slots"),
        "gt_all": ("gt", "all eight slots (oracle)"),
    }
    final = {}
    for name in variants:
        path = results / f"praf_{name}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            final[name] = payload

    summary = {
        "baseline_reproduction": {
            "five_rate_mean": round(baseline_mean, 4),
            "expected": 29.34,
            "abs_diff": round(abs(baseline_mean - 29.34), 4),
            "pass_0_02db": bool(abs(baseline_mean - 29.34) <= 0.02),
        },
        "reference_psnr": {
            mode: {
                kind: {
                    str(rate): round(float(np.mean(psnr_kind[(mode, rate, kind)])), 4)
                    for rate in RATES
                }
                for kind in ("digital", "analog")
            }
            for mode in ("sfp", "raw", "gt")
        },
        "digital_key_by_distance": {
            mode: {str(d): round(float(np.mean(values)), 4)
                   for (m, d), values in sorted(key_distance.items()) if m == mode}
            for mode in ("sfp", "raw", "gt")
        },
        "variants": {
            name: {
                "five_rate_mean": payload["five_rate_mean"],
                "paired": payload["paired_vs_shipped_sfp"],
                "modified": payload["scope"],
            }
            for name, payload in final.items()
        },
    }

    fig = plt.figure(figsize=(13.2, 4.0))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 1.05], wspace=0.3)

    ax = fig.add_subplot(grid[0, 0])
    width = 0.13
    positions = np.arange(len(RATES))
    for index, mode in enumerate(("raw", "sfp", "gt")):
        values = [summary["reference_psnr"][mode]["digital"][str(rate)] for rate in RATES]
        ax.bar(positions + (index - 1) * width, values, width, color=COLORS[mode],
               label=NICE[mode].split(" (")[0])
    ax.set_xticks(positions, [str(rate) for rate in RATES])
    ax.set_xlabel("pixel rate (kSPS)")
    ax.set_ylabel("aligned digital-Key PSNR vs clean target (dB)")
    ax.set_title("(a) Digital-Key slots, by rate", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax = fig.add_subplot(grid[0, 1])
    distances = list(range(1, 10))
    for mode in ("raw", "sfp", "gt"):
        values = [summary["digital_key_by_distance"][mode].get(str(d), np.nan)
                  for d in distances]
        ax.plot(distances, values, marker="o", markersize=4, linewidth=1.5,
                color=COLORS[mode], label=NICE[mode])
    ax.set_xlabel("distance |t - Key| (frames)")
    ax.set_ylabel("aligned Key PSNR (dB)")
    ax.set_title("(b) Distance, duplicated tail slots removed", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.25, linewidth=0.6)

    ax = fig.add_subplot(grid[0, 2])
    labels = list(final)
    deltas = [final[name]["paired_vs_shipped_sfp"]["delta_mean"] for name in labels]
    lower = [final[name]["paired_vs_shipped_sfp"]["delta_mean"]
             - final[name]["paired_vs_shipped_sfp"]["ci95"][0] for name in labels]
    upper = [final[name]["paired_vs_shipped_sfp"]["ci95"][1]
             - final[name]["paired_vs_shipped_sfp"]["delta_mean"] for name in labels]
    ax.bar(labels, deltas, color="#8172B2", width=0.55)
    ax.errorbar(labels, deltas, yerr=[lower, upper], fmt="none", ecolor="black",
                capsize=4, linewidth=1)
    ax.axhline(0, color="0.4", linewidth=0.8)
    for index, value in enumerate(deltas):
        ax.text(index, value, f"{value:+.2f}", ha="center",
                va="bottom" if value >= 0 else "top", fontsize=7.5)
    ax.set_ylabel("delta PSNR vs shipped SFP (dB)")
    ax.set_title("(c) PRAF, scene-level 95% CI", fontsize=10, loc="left")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=7)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    fig.suptitle("A1-R: only the flow target changes; sources follow the dataset source map",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"a1r_flow_source.{suffix}", dpi=220,
                    bbox_inches="tight")
    plt.close(fig)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps({"baseline": summary["baseline_reproduction"],
                      "variants": {k: v["five_rate_mean"] for k, v in final.items()},
                      "paired": {k: v["paired_vs_shipped_sfp"]["delta_mean"]
                                 for k, v in final.items()}}, indent=2))


if __name__ == "__main__":
    main()
