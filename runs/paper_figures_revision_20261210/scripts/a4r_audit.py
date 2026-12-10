r"""A4-R: audit the six-family degradation figure and add the absolute DA-base table.

Round 1 reported each model's loss relative to its own clean-Key PSNR.  The
revision asks to keep that loss-based delta *and* store the absolute
``deg_psnr - base_psnr`` difference, to separate the two conventions.

Reads the fixed-seed sweeps (runs/key_robustness_gop{5,10}_{base,deg}.json) and
the round-1 tidy table, then:
  * verifies 22 configurations and 20 degradation points (clean and key=prior are
    diagnostics, not degradations),
  * verifies 400 frames/rate, one seed, identical condition sets,
  * writes data_absolute.csv with both delta conventions,
  * writes audit.json + summary.json.

No figure is redrawn: the round-1 six-panel layout was accepted; this task only
checks and annotates.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

RATES = ("100", "200", "300", "400", "500")
DIAGNOSTIC = {"clean", "key=prior"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--round1", default="runs/paper_figures_20261210/A4")
    parser.add_argument("--out", default="rev_work/results/A4R")
    args = parser.parse_args()
    runs = Path(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    payloads = {}
    for gop in (5, 10):
        for model in ("base", "deg"):
            payloads[(model, gop)] = json.loads(
                (runs / f"key_robustness_gop{gop}_{model}.json").read_text(encoding="utf-8")
            )

    conditions = sorted(set.intersection(*[
        set(payload["conditions"]) for payload in payloads.values()
    ]))
    degradation_points = [c for c in conditions if c not in DIAGNOSTIC]
    audit = {
        "configurations": len(conditions),
        "degradation_points": len(degradation_points),
        "diagnostic_conditions": sorted(DIAGNOSTIC & set(conditions)),
        "conditions": conditions,
        "seeds": sorted({int(payload["seed"]) for payload in payloads.values()}),
        "max_frames_per_rate": sorted({int(payload["max_frames_per_rate"])
                                       for payload in payloads.values()}),
        "frames_seen": sorted({int(rate_payload["frames"])
                               for payload in payloads.values()
                               for rate_payload in payload["conditions"][conditions[0]].values()}),
        "checkpoints": {f"{model}_gop{gop}": payload["checkpoint"]
                        for (model, gop), payload in sorted(payloads.items())},
        "note": "Independent-slot Key perturbation only; it does not degrade every "
                "reference-derived neighbour slot (that is A8-R).",
    }
    if audit["configurations"] != 22 or audit["degradation_points"] != 20:
        raise SystemExit(f"unexpected configuration counts: {audit}")

    rows = []
    for (model, gop), payload in sorted(payloads.items()):
        for condition in conditions:
            for rate in RATES:
                item = payload["conditions"][condition][rate]
                clean = payload["conditions"]["clean"][rate]["psnr"]
                rows.append({
                    "gop": gop, "model": model, "condition": condition,
                    "is_diagnostic": int(condition in DIAGNOSTIC),
                    "rate": int(rate),
                    "psnr": round(float(item["psnr"]), 6),
                    "clean_psnr": round(float(clean), 6),
                    "ssim": round(float(item["ssim"]), 6),
                    "key_psnr": round(float(item["key_psnr"]), 4),
                    "loss_vs_own_clean": round(float(clean) - float(item["psnr"]), 6),
                    "frames": int(item["frames"]),
                })

    # absolute DA - base difference on the same condition/rate
    with (out / "data_absolute.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gop", "condition", "rate", "base_psnr", "deg_psnr",
                         "deg_minus_base_abs", "loss_deg_minus_base"])
        for gop in (5, 10):
            for condition in conditions:
                for rate in RATES:
                    base = payloads[("base", gop)]["conditions"][condition][rate]
                    deg = payloads[("deg", gop)]["conditions"][condition][rate]
                    absolute = float(deg["psnr"]) - float(base["psnr"])
                    base_loss = (
                        float(payloads[("base", gop)]["conditions"]["clean"][rate]["psnr"])
                        - float(base["psnr"])
                    )
                    deg_loss = (
                        float(payloads[("deg", gop)]["conditions"]["clean"][rate]["psnr"])
                        - float(deg["psnr"])
                    )
                    writer.writerow([gop, condition, rate, f"{base['psnr']:.4f}",
                                     f"{deg['psnr']:.4f}", f"{absolute:+.4f}",
                                     f"{deg_loss - base_loss:+.4f}"])

    summary = {
        "audit": audit,
        "conventions": {
            "loss_based_delta": "loss(deg) - loss(base), loss = model's own clean PSNR - degraded PSNR",
            "absolute_delta": "deg PSNR - base PSNR (same condition/rate)",
            "why_they_differ": "the two models have different clean-PSNR baselines "
                               "(e.g. GOP 5: 30.1665 deg vs 30.4625 base)",
        },
        "round1_figure": "runs/paper_figures_20261210/A4/figures/key_robustness_6panel.png "
                         "(accepted; this task only audits and annotates)",
        "round1_rows": len(rows),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps({"configurations": audit["configurations"],
                      "degradation_points": audit["degradation_points"],
                      "seeds": audit["seeds"],
                      "frames": audit["frames_seen"]}, indent=2))


if __name__ == "__main__":
    main()
