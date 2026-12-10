r"""A2-R: joint quality gates, per-rate table and scene-level CIs from the A2 CSV.

Revision requirement: Q25/Q30 are *joint* gates --
    Q25 = (PSNR >= 25 dB) AND (SSIM >= 0.90)
    Q30 = (PSNR >= 30 dB) AND (SSIM >= 0.95)
The round-1 pass_25db / pass_30db columns were PSNR-only and are not Q-gates; they
are kept here as `psnr_only_pass_*` so both definitions stay visible.

Inputs (read-only): the round-1 per-frame table
runs/paper_figures_20261210/A2/data.csv (10,800 frames, 27 scenes, 5 rates).
No GPU, no re-inference.

Outputs: summary.json, data.csv (per-frame systems + gates), figures/gates.{png,pdf}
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
SYSTEMS = ("raw", "sfp12k", "sfp24k", "praf")
LABELS = {"raw": "Raw", "sfp12k": "SFP 12k", "sfp24k": "SFP 24k+FFT", "praf": "PRAF"}
SEED = 20261210


def cluster_bootstrap(deltas: dict[str, list[float]], resamples: int = 5000) -> dict:
    scenes = sorted(deltas)
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(resamples):
        picked = rng.choice(len(scenes), len(scenes), replace=True)
        values = np.concatenate([deltas[scenes[index]] for index in picked])
        means.append(float(values.mean()))
    all_values = np.concatenate([deltas[scene] for scene in scenes])
    return {
        "delta_mean": round(float(all_values.mean()), 4),
        "ci95": [round(float(np.percentile(means, 2.5)), 4),
                 round(float(np.percentile(means, 97.5)), 4)],
        "win_rate": round(float((all_values > 0).mean()), 4),
        "frames": int(all_values.size),
        "scenes": len(scenes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default="runs/paper_figures_20261210/A2/data.csv")
    parser.add_argument("--gated", default="runs/analog_v3_gop10_6ref_ssim_v1/config.json")
    parser.add_argument("--out", default="rev_work/results/A2R")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    with Path(args.table).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in list(row):
            if key not in ("scene",):
                row[key] = float(row[key]) if "." in row[key] or "e" in row[key] else int(row[key])

    # --- integrity audit ------------------------------------------------
    identifiers = {(row["scene"], int(row["frame"]), int(row["rate"])) for row in rows}
    if len(identifiers) != len(rows):
        raise SystemExit("duplicate (scene, frame, rate) identifiers")
    per_rate = {rate: sum(1 for row in rows if int(row["rate"]) == rate) for rate in RATES}
    if set(per_rate.values()) != {2160}:
        raise SystemExit(f"unexpected per-rate counts: {per_rate}")
    scenes = sorted({row["scene"] for row in rows})
    if len(scenes) != 27:
        raise SystemExit(f"expected 27 scenes, found {len(scenes)}")
    audit = {
        "frames": len(rows),
        "per_rate": {str(rate): per_rate[rate] for rate in RATES},
        "scenes": len(scenes),
        "unique_ids": len(identifiers),
        "target_set_hash": __import__("hashlib").sha256(
            "|".join(f"{s}/{f}/{r}" for s, f, r in sorted(identifiers)).encode()
        ).hexdigest()[:16],
    }

    # --- metrics --------------------------------------------------------
    summary = {"audit": audit, "gates": {"Q25": "PSNR>=25 & SSIM>=0.90",
                                          "Q30": "PSNR>=30 & SSIM>=0.95"},
               "systems": {}}
    for name in SYSTEMS:
        entry = {}
        for rate in RATES:
            subset = [(row[f"{name}_psnr"], row[f"{name}_ssim"]) for row in rows
                      if int(row["rate"]) == rate]
            psnr = np.array([item[0] for item in subset])
            ssim = np.array([item[1] for item in subset])
            entry[str(rate)] = {
                "psnr_mean": round(float(psnr.mean()), 4),
                "ssim_mean": round(float(ssim.mean()), 4),
                "Q25": round(float(((psnr >= 25) & (ssim >= 0.90)).mean()), 4),
                "Q30": round(float(((psnr >= 30) & (ssim >= 0.95)).mean()), 4),
                "psnr_only_pass_25": round(float((psnr >= 25).mean()), 4),
                "psnr_only_pass_30": round(float((psnr >= 30).mean()), 4),
                "ssim_only_pass_090": round(float((ssim >= 0.90).mean()), 4),
                "ssim_only_pass_095": round(float((ssim >= 0.95).mean()), 4),
            }
        all_psnr = np.array([row[f"{name}_psnr"] for row in rows])
        all_ssim = np.array([row[f"{name}_ssim"] for row in rows])
        entry["mean"] = round(float(all_psnr.mean()), 4)
        entry["Q25"] = round(float(((all_psnr >= 25) & (all_ssim >= 0.90)).mean()), 4)
        entry["Q30"] = round(float(((all_psnr >= 30) & (all_ssim >= 0.95)).mean()), 4)
        summary["systems"][name] = entry

    # --- paired gains ---------------------------------------------------
    def paired(left: str, right: str) -> dict:
        buckets: dict[str, list[float]] = {}
        for row in rows:
            buckets.setdefault(row["scene"], []).append(
                row[f"{left}_psnr"] - row[f"{right}_psnr"]
            )
        return cluster_bootstrap(buckets)

    summary["paired"] = {
        "praf_minus_sfp24k": paired("praf", "sfp24k"),
        "praf_minus_raw": paired("praf", "raw"),
        "sfp12k_minus_sfp24k": paired("sfp12k", "sfp24k"),
        "raw_minus_sfp24k": paired("raw", "sfp24k"),
    }
    # per-rate paired gains and their scene CIs
    summary["per_rate_paired"] = {}
    for rate in RATES:
        subset = [row for row in rows if int(row["rate"]) == rate]
        buckets: dict[str, list[float]] = {}
        for row in subset:
            buckets.setdefault(row["scene"], []).append(row["praf_psnr"] - row["sfp24k_psnr"])
        summary["per_rate_paired"][str(rate)] = cluster_bootstrap(buckets)

    # --- round-1 cross-check -------------------------------------------
    checks = {
        "praf_minus_sfp24k_expected_6.3335": summary["paired"]["praf_minus_sfp24k"]["delta_mean"],
        "praf_minus_raw_expected_9.5829": summary["paired"]["praf_minus_raw"]["delta_mean"],
        "ci_praf_sfp24k_expected": [5.7893, 6.9235],
        "ci_praf_raw_expected": [9.0231, 10.1521],
    }
    summary["round1_check"] = checks

    # --- gated-fusion provenance ---------------------------------------
    gated_note = {"aggregate_28_5721": "runs/analog_v3_gop10_6ref_ssim_v1/cross_gop5.json"}
    gated_config = Path(args.gated)
    if gated_config.exists():
        payload = json.loads(gated_config.read_text(encoding="utf-8"))
        gated_note["config"] = {
            "arch": payload.get("arch"), "base": payload.get("base"),
            "gop_train": payload.get("gop"), "neighbors": payload.get("neighbors"),
            "ssim_weight": payload.get("ssim_weight"), "steps": payload.get("steps"),
            "resume": payload.get("resume"),
        }
    gated_note["explanation"] = (
        "28.5721 dB is the 6-neighbour gated v3 trained on L=10 with SSIM fine-tuning "
        "and evaluated at L=5 (runs/analog_v3_gop10_6ref_ssim_v1/cross_gop5.json). "
        "The historical 28.151 dB is the round-1 main-table gated model (4 references, "
        "12k prior, no SSIM fine-tune, L=5 protocol), so the two numbers are different "
        "configurations and must not overwrite each other."
    )
    summary["gated_fusion"] = gated_note

    # --- outputs --------------------------------------------------------
    header = ["scene", "frame", "rate"]
    for name in SYSTEMS:
        header += [f"{name}_psnr", f"{name}_ssim", f"{name}_Q25", f"{name}_Q30"]
    with (out / "data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            line = [row["scene"], int(row["frame"]), int(row["rate"])]
            for name in SYSTEMS:
                psnr, ssim = row[f"{name}_psnr"], row[f"{name}_ssim"]
                line += [f"{psnr:.4f}", f"{ssim:.5f}", int(psnr >= 25 and ssim >= 0.90),
                         int(psnr >= 30 and ssim >= 0.95)]
            writer.writerow(line)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    width = 0.2
    x = np.arange(len(RATES))
    for ax, gate in zip(axes, ("Q25", "Q30")):
        for index, name in enumerate(SYSTEMS):
            values = [summary["systems"][name][str(rate)][gate] * 100 for rate in RATES]
            ax.bar(x + (index - 1.5) * width, values, width, label=LABELS[name])
        ax.set_xticks(x, [f"{rate}" for rate in RATES])
        ax.set_xlabel("pixel rate (kSPS)")
        ax.set_ylabel(f"{gate} pass rate (%)")
        ax.set_title(f"{gate} = {'PSNR>=25 & SSIM>=0.90' if gate == 'Q25' else 'PSNR>=30 & SSIM>=0.95'}",
                     fontsize=9)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.set_ylim(0, 105)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("A2-R: joint quality gates on the same 10,800 L=5 frames", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"gates.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps({
        "means": {name: summary["systems"][name]["mean"] for name in SYSTEMS},
        "Q25": {name: summary["systems"][name]["Q25"] for name in SYSTEMS},
        "Q30": {name: summary["systems"][name]["Q30"] for name in SYSTEMS},
        "paired": {k: v["delta_mean"] for k, v in summary["paired"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
