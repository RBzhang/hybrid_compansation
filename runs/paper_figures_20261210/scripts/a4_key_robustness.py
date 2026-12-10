r"""A4: six-family Key-degradation panels from the existing fixed-seed sweep JSONs.

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A4.
No re-inference: reads runs/key_robustness_gop{5,10}_{base,deg}.json and their
*_compare.json aggregations, verifies the shared sampling protocol (400 frames
per rate, one fixed seed, same conditions for both models), recomputes each
model's own loss against its own clean-Key PSNR, and draws six panels
(noise / quantisation / block loss / occlusion / shift / rotation) with
colour = model and line style = GOP.

Outputs (under the task directory):
    data.csv          tidy per (gop, model, family, severity, rate) rows
    summary.json      macro losses, DA-base deltas, protocol audit
    figures/key_robustness_6panel.{png,pdf}
    figures/da_minus_base.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# family -> (json condition keys, display severities, x label, invert x)
FAMILIES = {
    "noise": {
        "conditions": ["noise40", "noise35", "noise30", "noise25", "noise20"],
        "severity": [40, 35, 30, 25, 20],
        "xlabel": "Key PSNR (dB)",
        "invert": True,
        "title": "(a) Gaussian noise",
    },
    "quantisation": {
        "conditions": ["quant8b", "quant6b", "quant4b", "quant3b"],
        "severity": [8, 6, 4, 3],
        "xlabel": "Key bit depth",
        "invert": True,
        "title": "(b) Quantisation",
    },
    "blockloss": {
        "conditions": ["drop5pct", "drop10pct", "drop20pct", "drop30pct"],
        "severity": [5, 10, 20, 30],
        "xlabel": "Lost 8x8 blocks (%)",
        "invert": False,
        "title": "(c) Block loss",
    },
    "occlusion": {
        "conditions": ["occ10pct", "occ25pct", "occ40pct"],
        "severity": [10, 25, 40],
        "xlabel": "Occluded area (%)",
        "invert": False,
        "title": "(d) Occlusion",
    },
    "shift": {
        "conditions": ["shift1px", "shift2px"],
        "severity": [1, 2],
        "xlabel": "Key translation (px)",
        "invert": False,
        "title": "(e) Integer shift",
    },
    "rotation": {
        "conditions": ["rot0.5deg", "rot1.0deg"],
        "severity": [0.5, 1.0],
        "xlabel": "Key rotation (deg)",
        "invert": False,
        "title": "(f) Rotation",
    },
}

RATES = ("100", "200", "300", "400", "500")
STYLE = {
    ("base", 5): dict(color="#4C72B0", linestyle="-", marker="o", label="baseline, GOP 5"),
    ("base", 10): dict(color="#4C72B0", linestyle="--", marker="o", label="baseline, GOP 10"),
    ("deg", 5): dict(color="#C44E52", linestyle="-", marker="s", label="degradation-aware, GOP 5"),
    ("deg", 10): dict(color="#C44E52", linestyle="--", marker="s", label="degradation-aware, GOP 10"),
}


def load_model(path: Path, expected_gop: int) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload["gop"]) != expected_gop:
        raise ValueError(f"{path}: gop {payload['gop']} != expected {expected_gop}")
    return payload


def macro_loss(payload: dict, condition: str) -> tuple[float, float, float]:
    """Mean clean-minus-degraded PSNR (dB) across the five rates, plus clean and SSIM."""
    per_rate = payload["conditions"][condition]
    clean = payload["conditions"]["clean"]
    losses = [
        float(clean[rate]["psnr"]) - float(per_rate[rate]["psnr"]) for rate in RATES
    ]
    clean_mean = float(np.mean([float(clean[rate]["psnr"]) for rate in RATES]))
    return float(np.mean(losses)), clean_mean, float(per_rate["100"]["ssim"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="paper_out/20261210/A4")
    args = parser.parse_args()
    runs = Path(args.runs)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    models: dict[tuple[str, int], dict] = {}
    for gop in (5, 10):
        for model in ("base", "deg"):
            path = runs / f"key_robustness_gop{gop}_{model}.json"
            models[(model, gop)] = load_model(path, gop)

    # --- protocol audit -------------------------------------------------
    audit = {"frames_per_rate": set(), "seeds": set(), "conditions": {},
             "checkpoints": {}}
    for key, payload in models.items():
        model, gop = key
        audit["seeds"].add(int(payload["seed"]))
        audit["checkpoints"][f"{model}_gop{gop}"] = payload["checkpoint"]
        seen = set()
        for condition, per_rate in payload["conditions"].items():
            for rate in RATES:
                audit["frames_per_rate"].add(int(per_rate[rate]["frames"]))
            seen.add(condition)
        audit["conditions"][f"{model}_gop{gop}"] = sorted(seen)
    common = set.intersection(*(set(v) for v in audit["conditions"].values()))
    required = {c for family in FAMILIES.values() for c in family["conditions"]}
    missing = sorted(required - common)
    if missing:
        raise SystemExit(f"condition(s) absent from at least one run: {missing}")
    if audit["frames_per_rate"] != {400}:
        raise SystemExit(f"unexpected frames/rate: {sorted(audit['frames_per_rate'])}")
    if len(audit["seeds"]) != 1:
        raise SystemExit(f"different seeds across runs: {sorted(audit['seeds'])}")

    # --- tidy table -----------------------------------------------------
    rows = []
    for (model, gop), payload in sorted(models.items()):
        clean_psnr = {
            rate: float(payload["conditions"]["clean"][rate]["psnr"]) for rate in RATES
        }
        for family, spec in FAMILIES.items():
            for condition, severity in zip(spec["conditions"], spec["severity"]):
                for rate in RATES:
                    psnr = float(payload["conditions"][condition][rate]["psnr"])
                    rows.append(
                        {
                            "gop": gop,
                            "model": model,
                            "family": family,
                            "condition": condition,
                            "severity": severity,
                            "rate_ksps": int(rate),
                            "psnr": round(psnr, 6),
                            "clean_psnr": round(clean_psnr[rate], 6),
                            "loss_db": round(clean_psnr[rate] - psnr, 6),
                            "ssim": round(
                                float(payload["conditions"][condition][rate]["ssim"]), 6
                            ),
                            "key_psnr": round(
                                float(payload["conditions"][condition][rate]["key_psnr"]), 4
                            ),
                            "frames": int(payload["conditions"][condition][rate]["frames"]),
                        }
                    )
    header = list(rows[0])
    with (out / "data.csv").open("w", encoding="utf-8") as handle:
        handle.write(",".join(header) + "\n")
        for row in rows:
            handle.write(",".join(str(row[name]) for name in header) + "\n")

    # --- summary --------------------------------------------------------
    summary: dict = {
        "protocol_audit": {
            "frames_per_rate": sorted(audit["frames_per_rate"]),
            "seed": sorted(audit["seeds"]),
            "condition_count": len(common),
            "required_conditions_present": True,
            "same_samples_same_perturbation": (
                "base and deg JSONs were produced with the same fixed per-condition "
                "seed (see docs/ANALOG_ADAPTATION.md 6.22); verified here by "
                "identical condition sets / frame counts and the documented seed."
            ),
            "checkpoints": audit["checkpoints"],
        },
        "families": {},
        "da_minus_base": {},
    }
    for family, spec in FAMILIES.items():
        entry: dict = {"conditions": {}, "macro": {}}
        for condition, severity in zip(spec["conditions"], spec["severity"]):
            per_model = {}
            for (model, gop) in models:
                loss, clean_mean, ssim = macro_loss(models[(model, gop)], condition)
                per_model[f"{model}_gop{gop}"] = {
                    "loss_db": round(loss, 4),
                    "clean_macro_psnr": round(clean_mean, 4),
                    "ssim_100": round(ssim, 4),
                }
            entry["conditions"][condition] = {"severity": severity, **per_model}
            summary["da_minus_base"][condition] = {
                f"gop{gop}": round(
                    per_model[f"deg_gop{gop}"]["loss_db"]
                    - per_model[f"base_gop{gop}"]["loss_db"],
                    4,
                )
                for gop in (5, 10)
            }
        summary["families"][family] = entry

    # --- figure ---------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    for ax, (family, spec) in zip(axes.ravel(), FAMILIES.items()):
        for (model, gop) in sorted(models, key=lambda k: (k[0] != "deg", k[1])):
            xs, ys = [], []
            for condition, severity in zip(spec["conditions"], spec["severity"]):
                loss, _, _ = macro_loss(models[(model, gop)], condition)
                xs.append(severity)
                ys.append(loss)
            ax.plot(xs, ys, linewidth=1.6, markersize=5, **STYLE[(model, gop)])
        ax.axhline(0.0, color="0.55", linewidth=0.8, zorder=0)
        ax.set_title(spec["title"], fontsize=10, loc="left")
        ax.set_xlabel(spec["xlabel"], fontsize=9)
        ax.set_ylabel("restoration loss vs clean Key (dB)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25, linewidth=0.6)
        if spec["invert"]:
            ax.invert_xaxis()
    fig.legend(
        [
            plt.Line2D([], [], **{k: v for k, v in STYLE[k2].items() if k != "label"})
            for k2 in (("base", 5), ("base", 10), ("deg", 5), ("deg", 10))
        ],
        [STYLE[k2]["label"] for k2 in (("base", 5), ("base", 10), ("deg", 5), ("deg", 10))],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "Key-degradation sensitivity of PRAF (five rates averaged, 400 frames/rate)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"key_robustness_6panel.{suffix}", dpi=220,
                    bbox_inches="tight")
    plt.close(fig)

    # --- DA - base deltas ----------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    conditions, deltas5, deltas10 = [], [], []
    for family, spec in FAMILIES.items():
        for condition in spec["conditions"]:
            conditions.append(condition)
            deltas5.append(summary["da_minus_base"][condition]["gop5"])
            deltas10.append(summary["da_minus_base"][condition]["gop10"])
    position = np.arange(len(conditions))
    ax.bar(position - 0.2, [-v for v in deltas5], width=0.38, color="#4C72B0", label="GOP 5")
    ax.bar(position + 0.2, [-v for v in deltas10], width=0.38, color="#C44E52", label="GOP 10")
    ax.axhline(0.0, color="0.4", linewidth=0.8)
    ax.set_xticks(position, conditions, rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("loss(baseline) - loss(degradation-aware)  [dB]", fontsize=9)
    ax.set_title("Positive = degradation-aware model loses less", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"da_minus_base.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary["figure_note"] = (
        "Each series uses its own model's clean-Key PSNR as the reference; "
        "positive loss means the Key degradation hurts. Geometrically the shift "
        "and rotation families can also come out as a negative loss (a nudge may "
        "help), and the panels are drawn as measured."
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: summary["da_minus_base"][k] for k in
                      ("noise30", "drop30pct", "occ40pct", "shift2px")}, indent=2))
    print(f"wrote {out}/data.csv, summary.json, figures/")


if __name__ == "__main__":
    main()
