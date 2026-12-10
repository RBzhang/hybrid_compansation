r"""A8-R analysis: source-consistent digital-Key degradation.

Six variants = 3 conditions x 2 flow paths, all at L=5 on the same 10,800 frames:
    clean_flow : degraded Key content, but the flow was estimated on the clean Key
    deg_flow   : the flow also sees the degraded Key (deployable)
Deltas are variant - normal.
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
NICE = {"noise30": "30 dB noise", "noise20": "20 dB noise", "drop30": "30% blocks"}
COLORS = {"noise30": "#DD8452", "noise20": "#C44E52", "drop30": "#55A868"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="rev_work/results/A8R")
    parser.add_argument("--a2", default="runs/paper_figures_20261210/A2/summary.json")
    parser.add_argument("--out", default="rev_work/results/A8R")
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    a2 = json.loads(Path(args.a2).read_text(encoding="utf-8"))
    baseline = a2["systems"]["praf"]["mean"]

    payloads = {}
    for condition in CONDITIONS:
        for flow in ("clean_flow", "deg_flow"):
            name = f"a8_{condition}_{flow}"
            path = results / f"praf_{name}.json"
            if not path.exists():
                raise SystemExit(f"missing {path}")
            payloads[name] = json.loads(path.read_text(encoding="utf-8"))

    summary = {
        "baseline_normal": baseline,
        "delta_convention": "variant - normal (negative = worse)",
        "variants": {},
        "scope": "only the digital-Key sources are degraded; analog neighbours keep the "
                 "shipped content",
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
    summary["flow_effect_deg_minus_clean"] = {
        condition: round(
            summary["variants"][f"a8_{condition}_deg_flow"]["delta_vs_normal"]
            - summary["variants"][f"a8_{condition}_clean_flow"]["delta_vs_normal"], 4
        )
        for condition in CONDITIONS
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    fig = plt.figure(figsize=(12.4, 4.0))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.25)

    ax = fig.add_subplot(grid[0, 0])
    width = 0.14
    positions = np.arange(len(RATES))
    ax.bar(positions - 3 * width, [a2["systems"]["praf"][str(rate)]["psnr_mean"] for rate in RATES],
           width, color="#4C72B0", label="normal")
    for index, condition in enumerate(CONDITIONS):
        for offset, flow in enumerate(("clean_flow", "deg_flow")):
            values = [payloads[f"a8_{condition}_{flow}"]["rates"][str(rate)]["psnr_mean"]
                      for rate in RATES]
            ax.bar(positions + (index * 2 + offset - 2) * width, values, width,
                   color=COLORS[condition], alpha=1.0 if flow == "deg_flow" else 0.55,
                   label=f"{NICE[condition]}, {flow.replace('_', '-')}")
    ax.set_xticks(positions, [str(rate) for rate in RATES])
    ax.set_xlabel("pixel rate (kSPS)")
    ax.set_ylabel("PRAF PSNR (dB)")
    ax.set_title("(a) Digital-Key sources degraded, fixed weights", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=6.2, ncol=2)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax = fig.add_subplot(grid[0, 1])
    labels = [f"{NICE[c]}\n{f.replace('_', '-')}" for c in CONDITIONS for f in ("clean_flow", "deg_flow")]
    values = [payloads[f"a8_{c}_{f}"]["paired_vs_normal"]["delta_mean"]
              for c in CONDITIONS for f in ("clean_flow", "deg_flow")]
    lower = [payloads[f"a8_{c}_{f}"]["paired_vs_normal"]["delta_mean"]
             - payloads[f"a8_{c}_{f}"]["paired_vs_normal"]["ci95"][0]
             for c in CONDITIONS for f in ("clean_flow", "deg_flow")]
    upper = [payloads[f"a8_{c}_{f}"]["paired_vs_normal"]["ci95"][1]
             - payloads[f"a8_{c}_{f}"]["paired_vs_normal"]["delta_mean"]
             for c in CONDITIONS for f in ("clean_flow", "deg_flow")]
    colors = [COLORS[c] for c in CONDITIONS for _ in ("clean_flow", "deg_flow")]
    ax.bar(labels, values, color=colors, width=0.6)
    ax.errorbar(labels, values, yerr=[lower, upper], fmt="none", ecolor="black",
                capsize=3, linewidth=0.9)
    ax.axhline(0, color="0.4", linewidth=0.8)
    for index, value in enumerate(values):
        ax.text(index, value, f"{value:+.2f}", ha="center", va="top", fontsize=7)
    ax.set_ylabel("delta PSNR vs normal (dB)")
    ax.set_title("(b) Content vs flow-path sensitivity", fontsize=10, loc="left")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=7)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    fig.suptitle("A8-R: same degraded source reused by every target that references it",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"a8r_unified.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({name: summary["variants"][name]["delta_vs_normal"] for name in payloads},
                     indent=2))
    print(json.dumps(summary["flow_effect_deg_minus_clean"], indent=2))


if __name__ == "__main__":
    main()
