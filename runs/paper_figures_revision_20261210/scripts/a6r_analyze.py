r"""A6-R analysis: GT-free reference variants with the flow target held fixed.

Variants compared on the same 10,800 L=5 frames:
    normal              shipped hybrid cache (clean Keys)
    independent-off     only the two independent Key slots become GT-free
    all-digital-off     Key slots + the neighbour slots that land on a Key
    all-analog+raw      all eight slots GT-free with raw-target flow (old-A6 style)
Deltas are variant - normal (negative = worse), as the revision requires.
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
ORDER = ["a6_independent", "a6_all_digital", "a6_all_analog_raw"]
NICE = {
    "a6_independent": "independent Key slots off",
    "a6_all_digital": "all digital-derived slots off",
    "a6_all_analog_raw": "all-analog + raw flow (old A6)",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="rev_work/results/A6R")
    parser.add_argument("--a2", default="runs/paper_figures_20261210/A2/summary.json")
    parser.add_argument("--out", default="rev_work/results/A6R")
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    a2 = json.loads(Path(args.a2).read_text(encoding="utf-8"))
    baseline = a2["systems"]["praf"]["mean"]

    payloads = {}
    for name in ORDER:
        path = results / f"praf_{name}.json"
        if path.exists():
            payloads[name] = json.loads(path.read_text(encoding="utf-8"))
    if not payloads:
        raise SystemExit("no A6-R variants found")

    summary = {
        "baseline_normal": baseline,
        "variants": {},
        "delta_convention": "variant - normal (negative = worse)",
        "slot_counts": {},
    }
    for name, payload in payloads.items():
        summary["variants"][name] = {
            "five_rate_mean": payload["five_rate_mean"],
            "delta_vs_normal": payload["paired_vs_normal"]["delta_mean"],
            "ci95": payload["paired_vs_normal"]["ci95"],
            "win_rate": payload["paired_vs_normal"]["win_rate"],
            "per_rate": {rate: payload["rates"][str(rate)]["psnr_mean"] for rate in RATES},
            "Q25": payload["five_rate_Q25"],
        }
        summary["slot_counts"][name] = {
            "modified": payload["modified_slots"], "total": payload["total_slots"],
            "fraction": round(payload["modified_slots"] / max(payload["total_slots"], 1), 4),
        }
    summary["comparison_to_round1"] = {
        "round1_all_analog_raw_mean": 24.8198,
        "note": "round 1 changed both the reference content and the flow target; it is only "
                "comparable with a6_all_analog_raw, not with the GT-free variants above.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    labels = ["normal"] + list(payloads)
    values = [baseline] + [payloads[name]["five_rate_mean"] for name in payloads]
    colors = ["#4C72B0", "#DD8452", "#C44E52", "#55A868"][:len(labels)]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axes[0]
    bars = ax.bar(labels, values, color=colors, width=0.6)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("PRAF PSNR, five-rate mean (dB)")
    ax.set_title("(a) Absolute PSNR, same weights and targets", fontsize=10, loc="left")
    ax.set_ylim(20, 32)
    plt.setp(ax.get_xticklabels(), rotation=16, ha="right", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax = axes[1]
    deltas = [payloads[name]["paired_vs_normal"]["delta_mean"] for name in payloads]
    lower = [payloads[name]["paired_vs_normal"]["delta_mean"]
             - payloads[name]["paired_vs_normal"]["ci95"][0] for name in payloads]
    upper = [payloads[name]["paired_vs_normal"]["ci95"][1]
             - payloads[name]["paired_vs_normal"]["delta_mean"] for name in payloads]
    ax.bar(list(payloads), deltas, color=colors[1:], width=0.55)
    ax.errorbar(list(payloads), deltas, yerr=[lower, upper], fmt="none", ecolor="black",
                capsize=4, linewidth=1)
    ax.axhline(0, color="0.4", linewidth=0.8)
    for index, value in enumerate(deltas):
        ax.text(index, value, f"{value:+.2f}", ha="center", va="top", fontsize=8)
    ax.set_ylabel("delta PSNR vs normal (dB), scene 95% CI")
    ax.set_title("(b) Cost of removing the digital Keys", fontsize=10, loc="left")
    plt.setp(ax.get_xticklabels(), rotation=16, ha="right", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.suptitle("A6-R: fixed flow target, GT-free references", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"a6r_gt_free.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({name: summary["variants"][name]["delta_vs_normal"]
                      for name in payloads}, indent=2))


if __name__ == "__main__":
    main()
