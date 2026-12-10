r"""A2: join the per-frame dumps and build the main five-rate comparison.

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A2 (fixed L=5).

Systems compared on the same 2,160 targets per rate (10,800 in total):
    raw       received frame (no model), from any dump's input_psnr
    sfp12k    12k single-frame prior (analog_nafnet_v1)
    sfp24k    24k + spectral-loss single-frame prior (the SFP of the paper)
    praf      BurstK6 base64 / 52k EMA (main model)
    gated     window-v3 gated fusion, aggregate only (weights were deleted in the
              2026-12-06 cleanup, so no per-frame dump can be regenerated)
    ensemble  two-seed / four-member ensemble, aggregate only (no dump on disk)

Paired statistics use a scene-cluster bootstrap (27 scenes, 5,000 resamples,
fixed seed 20261210) because frames inside a scene are not independent.

Outputs: data.csv, summary.json, figures/psnr_by_rate.{png,pdf},
         figures/ecdf_by_rate.{png,pdf}, figures/paired_gains.{png,pdf}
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
SYSTEMS = ("raw", "sfp12k", "sfp24k", "praf")
LABELS = {
    "raw": "Raw received",
    "sfp12k": "SFP 12k",
    "sfp24k": "SFP 24k+FFT",
    "praf": "PRAF (main)",
    "gated": "Gated fusion (L=5, aggregate)",
    "ensemble": "Two-seed ensemble (aggregate)",
}
COLORS = {
    "raw": "#8C8C8C",
    "sfp12k": "#4C72B0",
    "sfp24k": "#55A868",
    "praf": "#C44E52",
    "gated": "#8172B2",
    "ensemble": "#CCB974",
}


def load_dump(path: Path) -> dict[tuple, dict]:
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            records[(row["scene"], int(row["frame"]), int(row["rate"]))] = row
    return records


def per_rate_mean(records: dict[tuple, dict], key: str) -> dict[int, float]:
    buckets: dict[int, list[float]] = {}
    for (_, _, rate), row in records.items():
        buckets.setdefault(rate, []).append(float(row[key]))
    return {rate: float(np.mean(values)) for rate, values in buckets.items()}


def cluster_bootstrap(deltas: dict[str, list[float]], seed: int = 20261210,
                      resamples: int = 5000) -> dict:
    """Scene-cluster bootstrap of the mean delta."""
    scenes = sorted(deltas)
    rng = np.random.default_rng(seed)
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


def ecdf(values: np.ndarray):
    x = np.sort(values)
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dumps", default="paper_out/20261210/A2/dumps")
    parser.add_argument("--gated", default="runs/analog_v3_gop10_6ref_ssim_v1/cross_gop5.json")
    parser.add_argument("--ensemble", default="runs/analog_ensemble_seeds_gop5.json")
    parser.add_argument("--out", default="paper_out/20261210/A2")
    args = parser.parse_args()
    dumps = Path(args.dumps)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    data = {
        "praf": load_dump(dumps / "praf_l5.samples.jsonl"),
        "sfp12k": load_dump(dumps / "prior12k_l5.samples.jsonl"),
        "sfp24k": load_dump(dumps / "prior24k_l5.samples.jsonl"),
    }
    keys = [set(records) for records in data.values()]
    if not (keys[0] == keys[1] == keys[2]):
        raise SystemExit("dumps do not cover identical (scene, frame, rate) keys")
    data["raw"] = {
        key: {"psnr": row["input_psnr"], "ssim": row["input_ssim"]}
        for key, row in data["praf"].items()
    }
    counts = {}
    for name, records in data.items():
        per_rate = {}
        for key in records:
            per_rate[key[2]] = per_rate.get(key[2], 0) + 1
        counts[name] = per_rate
    expected = {rate: 2160 for rate in RATES}
    if counts["praf"] != expected:
        raise SystemExit(f"unexpected per-rate counts: {counts['praf']}")

    # --- tidy per-frame table -------------------------------------------
    rows = []
    for key in sorted(data["praf"]):
        scene, frame, rate = key
        rows.append(
            {
                "scene": scene, "frame": frame, "rate": rate,
                **{f"{name}_psnr": round(float(data[name][key]["psnr"]), 6) for name in SYSTEMS},
                **{f"{name}_ssim": round(float(data[name][key]["ssim"]), 6) for name in SYSTEMS},
            }
        )
    header = list(rows[0])
    with (out / "data.csv").open("w", encoding="utf-8") as handle:
        handle.write(",".join(header) + "\n")
        for row in rows:
            handle.write(",".join(str(row[name]) for name in header) + "\n")

    # --- aggregates ------------------------------------------------------
    summary: dict = {"protocol": {"gop": 5, "split": "test", "frames_per_rate": 2160,
                                  "frames_total": 10800, "scenes": 27}, "systems": {}}
    for name in SYSTEMS:
        entry = {}
        for rate in RATES:
            values = np.array([row[f"{name}_psnr"] for row in rows if row["rate"] == rate])
            ssims = np.array([row[f"{name}_ssim"] for row in rows if row["rate"] == rate])
            entry[str(rate)] = {
                "psnr_mean": round(float(values.mean()), 4),
                "psnr_median": round(float(np.median(values)), 4),
                "psnr_p5": round(float(np.percentile(values, 5)), 4),
                "psnr_p25": round(float(np.percentile(values, 25)), 4),
                "ssim_mean": round(float(ssims.mean()), 4),
                "pass_25db": round(float((values >= 25).mean()), 4),
                "pass_30db": round(float((values >= 30).mean()), 4),
            }
        entry["mean"] = round(float(np.mean([entry[str(rate)]["psnr_mean"] for rate in RATES])), 4)
        summary["systems"][name] = entry

    gated = json.loads(Path(args.gated).read_text(encoding="utf-8"))
    ensemble = json.loads(Path(args.ensemble).read_text(encoding="utf-8"))
    for name, payload in (("gated", gated), ("ensemble", ensemble)):
        entry = {}
        for rate in RATES:
            item = payload["rates"][str(rate)]
            values_psnr = item["metrics"]["psnr"]["mean"]
            entry[str(rate)] = {
                "psnr_mean": round(float(values_psnr), 4),
                "ssim_mean": round(float(item["metrics"]["ssim"]["mean"]), 4),
                "count": int(item["count"]),
            }
        entry["mean"] = round(float(np.mean([entry[str(rate)]["psnr_mean"] for rate in RATES])), 4)
        entry["note"] = ("aggregate only: the per-frame dump is not on disk"
                         if name == "gated" else
                         "aggregate only: evaluate_analog_ensemble.py has no --samples-out")
        summary["systems"][name] = entry

    # --- paired gains ----------------------------------------------------
    def deltas_for(target: str) -> dict[str, list[float]]:
        buckets: dict[str, list[float]] = {}
        for row in rows:
            buckets.setdefault(row["scene"], []).append(
                row[f"{target}_psnr"] - row["sfp24k_psnr"]
            )
        return buckets

    def pair_deltas(left: str, right: str) -> dict[str, list[float]]:
        buckets: dict[str, list[float]] = {}
        for row in rows:
            buckets.setdefault(row["scene"], []).append(
                row[f"{left}_psnr"] - row[f"{right}_psnr"]
            )
        return buckets

    summary["paired_vs_sfp24k"] = {
        "praf": cluster_bootstrap(deltas_for("praf")),
        "raw": cluster_bootstrap(deltas_for("raw")),
        "sfp12k": cluster_bootstrap(deltas_for("sfp12k")),
    }
    summary["paired_praf_vs_raw"] = cluster_bootstrap(pair_deltas("praf", "raw"))
    summary["per_rate_gain_praf_vs_sfp24k"] = {
        str(rate): round(
            summary["systems"]["praf"][str(rate)]["psnr_mean"]
            - summary["systems"]["sfp24k"][str(rate)]["psnr_mean"], 4
        )
        for rate in RATES
    }
    summary["per_rate_gain_praf_vs_raw"] = {
        str(rate): round(
            summary["systems"]["praf"][str(rate)]["psnr_mean"]
            - summary["systems"]["raw"][str(rate)]["psnr_mean"], 4
        )
        for rate in RATES
    }

    # --- figures ---------------------------------------------------------
    names = ["raw", "sfp12k", "sfp24k", "gated", "praf", "ensemble"]
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    width = 0.13
    x = np.arange(len(RATES))
    for index, name in enumerate(names):
        values = [summary["systems"][name][str(rate)]["psnr_mean"] for rate in RATES]
        ax.bar(x + (index - (len(names) - 1) / 2) * width, values, width,
               label=LABELS[name], color=COLORS[name])
    ax.set_xticks(x, [f"{rate} kSPS" for rate in RATES])
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Five-rate comparison at L=5, fixed weights (2,160 frames/rate)")
    ax.legend(frameon=False, fontsize=7.5, ncol=3)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_ylim(18, 35)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"psnr_by_rate.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(15.0, 3.6), sharey=True)
    for ax, rate in zip(axes, RATES):
        for name in ("raw", "sfp24k", "praf"):
            values = np.array([row[f"{name}_psnr"] for row in rows if row["rate"] == rate])
            ax.plot(*ecdf(values), linewidth=1.5, color=COLORS[name], label=LABELS[name])
        ax.set_title(f"{rate} kSPS", fontsize=9)
        ax.set_xlabel("PSNR (dB)", fontsize=8)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("ECDF", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("Per-frame PSNR distribution, L=5 test frames", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"ecdf_by_rate.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    labels = ["PRAF - SFP24k", "PRAF - Raw", "Raw - SFP24k", "SFP12k - SFP24k"]
    stats = [summary["paired_vs_sfp24k"]["praf"], summary["paired_praf_vs_raw"],
             summary["paired_vs_sfp24k"]["raw"], summary["paired_vs_sfp24k"]["sfp12k"]]
    values = [item["delta_mean"] for item in stats]
    errors = [[item["delta_mean"] - item["ci95"][0] for item in stats],
              [item["ci95"][1] - item["delta_mean"] for item in stats]]
    ax.bar(labels, values, color=["#C44E52", "#8172B2", "#4C72B0", "#55A868"], width=0.55)
    ax.errorbar(labels, values, yerr=errors, fmt="none", ecolor="black", capsize=5, linewidth=1)
    ax.axhline(0, color="0.4", linewidth=0.8)
    ax.set_ylabel("delta PSNR (dB), scene-cluster 95% CI")
    ax.set_title("Paired gains on the same 10,800 frames", fontsize=10)
    ax.set_ylim(min(min(values) * 1.18 - 0.25, -0.6), max(max(values) * 1.12, 0.6))
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    for index, item in enumerate(stats):
        ax.text(index, values[index], f"{values[index]:+.2f}\nwin {item['win_rate']:.1%}",
                ha="center", va="bottom" if values[index] >= 0 else "top", fontsize=7.5)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"paired_gains.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps({
        "systems": {name: summary["systems"][name]["mean"] for name in names},
        "paired": summary["paired_vs_sfp24k"],
    }, indent=2))


if __name__ == "__main__":
    main()
