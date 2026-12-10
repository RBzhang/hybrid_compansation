r"""A3: strict common-target-frame comparison of Key density (REDS + Xiph).

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A3.

The original L=5/10/20 numbers were computed on *different* target sets (a frame
that is a Key at L=5 is a No-Key at L=10, and so on).  This script restricts every
interval to the frames that are No-Key under all of L=5, L=10 and L=20, i.e.
``frame % 5 != 0``, and only then compares restoration quality.

REDS : PRAF at L=5 (A2 dump), L=10 (original test dump) and L=20 (A3 dump).
Xiph : per-fold dumps of the three trained models (L20 / L10 / L5) at the test
       densities each one has; missing cells stay empty, as the plan requires.

Outputs: data.csv, summary.json, figures/density_reds.{png,pdf},
         figures/density_xiph.{png,pdf}, figures/density_paired.{png,pdf}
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


def load_dump(path: Path) -> dict[tuple, float]:
    values = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            values[(row["scene"], int(row["frame"]), int(row["rate"]))] = float(row["psnr"])
    return values


def common_frames(records: dict[tuple, float]) -> dict[tuple, float]:
    return {key: value for key, value in records.items() if key[1] % 5 != 0}


def mean_by_rate(records: dict[tuple, float]) -> dict[int, float]:
    buckets: dict[int, list[float]] = {}
    for (_, _, rate), value in records.items():
        buckets.setdefault(rate, []).append(value)
    return {rate: float(np.mean(values)) for rate, values in buckets.items()}


def scene_means(records: dict[tuple, float]) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for (scene, _, _), value in records.items():
        buckets.setdefault(scene, []).append(value)
    return {scene: float(np.mean(values)) for scene, values in buckets.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a2", default="paper_out/20261210/A2/dumps/praf_l5.samples.jsonl")
    parser.add_argument("--l10", default="runs/analog_burstk6_base64_48k_ssim_v1/test_best_ema.samples.jsonl")
    parser.add_argument("--l20", default="paper_out/20261210/A3/dumps/praf_l20.samples.jsonl")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--cache", default="data/xiph_cache")
    parser.add_argument("--out", default="paper_out/20261210/A3")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    reds = {}
    for label, path in (("L5", args.a2), ("L10", args.l10), ("L20", args.l20)):
        path = Path(path)
        if not path.exists():
            raise SystemExit(f"missing {label} dump: {path}")
        reds[label] = load_dump(path)

    summary: dict = {"reds": {}, "xiph": {}}
    rows = []

    # ---------------- REDS ----------------
    common = {label: common_frames(records) for label, records in reds.items()}
    common_keys = set.intersection(*(set(records) for records in common.values()))
    for label, records in common.items():
        common[label] = {key: records[key] for key in common_keys}
    per_rate_common = {label: mean_by_rate(records) for label, records in common.items()}
    per_rate_own = {label: mean_by_rate(records) for label, records in reds.items()}
    summary["reds"] = {
        "common_frames_per_rate": {label: len(records) // 5 for label, records in common.items()},
        "protocol": "frames where frame % 5 != 0 (No-Key under L=5, L=10 and L=20)",
        "own_set_mean": {
            label: round(float(np.mean(list(per_rate_own[label].values()))), 4) for label in reds
        },
        "common_set_mean": {
            label: round(float(np.mean(list(per_rate_common[label].values()))), 4) for label in reds
        },
        "per_rate_common": {
            str(rate): {
                label: round(per_rate_common[label][rate], 4) for label in ("L5", "L10", "L20")
            }
            for rate in RATES
        },
        "per_rate_own": {
            str(rate): {
                label: round(per_rate_own[label][rate], 4) for label in ("L5", "L10", "L20")
            }
            for rate in RATES
        },
    }
    scene_l5 = scene_means(common["L5"])
    scene_l10 = scene_means(common["L10"])
    scene_l20 = scene_means(common["L20"])
    scene_names = sorted(set(scene_l5) & set(scene_l10) & set(scene_l20))
    summary["reds"]["per_scene_delta"] = {
        "L5_minus_L20_mean": round(float(np.mean([scene_l5[s] - scene_l20[s] for s in scene_names])), 4),
        "L10_minus_L20_mean": round(float(np.mean([scene_l10[s] - scene_l20[s] for s in scene_names])), 4),
        "L5_minus_L10_mean": round(float(np.mean([scene_l5[s] - scene_l10[s] for s in scene_names])), 4),
        "scenes": len(scene_names),
    }
    for rate in RATES:
        for label in ("L5", "L10", "L20"):
            rows.append({"source": "REDS", "fold": "", "scene": "", "rate": rate,
                         "train_density": "L10", "test_density": label,
                         "psnr": round(per_rate_common[label][rate], 4)})
    for scene in scene_names:
        for label, table in (("L5", scene_l5), ("L10", scene_l10), ("L20", scene_l20)):
            rows.append({"source": "REDS", "fold": "", "scene": scene, "rate": 0,
                         "train_density": "L10", "test_density": label,
                         "psnr": round(table[scene], 4)})

    # ---------------- Xiph ----------------
    folds_payload = json.loads((Path(args.cache) / "xiph_folds.json").read_text(encoding="utf-8"))
    scene_fold = {}
    for entry in folds_payload["folds"]:
        for scene in entry["test"]:
            scene_fold[scene] = entry["fold"]
    runs = Path(args.runs)
    cell_specs = {
        ("L20", "L20"): "xiph_cv_fold{fold}_burstk6_gop20-ssim/test_gop20.samples.jsonl",
        ("L20", "L10"): "xiph_cv_fold{fold}_burstk6_gop20-ssim/test_gop10.samples.jsonl",
        ("L20", "L5"): "xiph_cv_fold{fold}_burstk6_gop20-ssim/test_gop5.samples.jsonl",
        ("L10", "L10"): "xiph_cv_fold{fold}_burstk6_gop10-ssim/test_gop10.samples.jsonl",
        ("L10", "L5"): "xiph_cv_fold{fold}_burstk6_gop10-ssim/test_gop5.samples.jsonl",
        ("L5", "L5"): "xiph_cv_fold{fold}_burstk6_gop5-ssim/test_gop5.samples.jsonl",
    }
    xiph_scene: dict[tuple[str, str], dict[str, float]] = {}
    for (train_density, test_density), pattern in cell_specs.items():
        merged: dict[tuple, float] = {}
        for fold in range(8):
            path = runs / pattern.format(fold=fold)
            if not path.exists():
                print(f"missing {path}")
                continue
            for key, value in load_dump(path).items():
                if key[1] % 5 == 0:
                    continue
                merged[key] = value
        xiph_scene[(train_density, test_density)] = scene_means(merged)
        for rate in RATES:
            subset = {key: value for key, value in merged.items() if key[2] == rate}
            if not subset:
                continue
            rows.append({"source": "Xiph", "fold": "", "scene": "", "rate": rate,
                         "train_density": train_density, "test_density": test_density,
                         "psnr": round(float(np.mean(list(subset.values()))), 4)})

    xiph_scenes = sorted(set().union(*[set(table) for table in xiph_scene.values()]))
    matrix = np.full((3, 3), np.nan)
    density_order = ("L20", "L10", "L5")
    for i, train_density in enumerate(density_order):
        for j, test_density in enumerate(density_order):
            table = xiph_scene.get((train_density, test_density))
            if not table:
                continue
            values = [table[scene] for scene in xiph_scenes if scene in table]
            matrix[i, j] = float(np.mean(values))
            rows.append({"source": "Xiph", "fold": "", "scene": "__all__", "rate": 0,
                         "train_density": train_density, "test_density": test_density,
                         "psnr": round(float(np.mean(values)), 4)})
    summary["xiph"] = {
        "protocol": "per-fold test dumps restricted to frames where frame % 5 != 0",
        "scenes": len(xiph_scenes),
        "matrix_train_vs_test": {
            density_order[i]: {
                density_order[j]: (None if np.isnan(matrix[i, j]) else round(float(matrix[i, j]), 4))
                for j in range(3)
            }
            for i in range(3)
        },
        "missing_cells": "L10-trained at L20, and L5-trained at L20/L10, were never evaluated",
        "per_scene": {
            scene: {
                f"{train}_{test}": round(xiph_scene[(train, test)][scene], 4)
                for (train, test) in cell_specs
                if scene in xiph_scene[(train, test)]
            }
            for scene in xiph_scenes
        },
    }

    header = ["source", "fold", "scene", "rate", "train_density", "test_density", "psnr"]
    with (out / "data.csv").open("w", encoding="utf-8") as handle:
        handle.write(",".join(header) + "\n")
        for row in rows:
            handle.write(",".join(str(row[name]) for name in header) + "\n")

    # ---------------- figures ----------------
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    positions = np.arange(3)
    colors = {100: "#4C72B0", 200: "#55A868", 300: "#C44D58", 400: "#8172B2", 500: "#CCB974"}
    for rate in RATES:
        values = [per_rate_common[label][rate] for label in ("L5", "L10", "L20")]
        ax.plot(positions, values, marker="o", linewidth=1.5, color=colors[rate],
                label=f"{rate} kSPS")
    ax.set_xticks(positions, ["L=5", "L=10", "L=20"])
    ax.set_xlabel("Key interval (evaluation density)")
    ax.set_ylabel("PSNR (dB), common 2,160 frames/rate")
    ax.set_title("REDS: same target frames, three Key densities", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"density_reds.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.9, 4.2))
    masked = np.ma.masked_invalid(matrix)
    image = ax.imshow(masked, cmap="viridis", aspect="auto")
    ax.set_xticks(range(3), [f"test {d}" for d in density_order])
    ax.set_yticks(range(3), [f"train {d}" for d in density_order])
    for i in range(3):
        for j in range(3):
            if np.isnan(matrix[i, j]):
                ax.text(j, i, "not run", ha="center", va="center", color="0.35", fontsize=8)
            else:
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white",
                        fontsize=9)
    ax.set_title("Xiph: train vs test density\n(common frames, 8-fold CV)", fontsize=10)
    fig.colorbar(image, ax=ax, label="PSNR (dB)")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"density_xiph.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ax = axes[0]
    data = [
        [scene_l5[s] - scene_l20[s] for s in scene_names],
        [scene_l10[s] - scene_l20[s] for s in scene_names],
    ]
    ax.boxplot(data, tick_labels=["L5 - L20", "L10 - L20"], widths=0.5)
    for index, values in enumerate(data, start=1):
        jitter = np.random.default_rng(0).uniform(-0.09, 0.09, len(values))
        ax.scatter(index + jitter, values, s=14, alpha=0.75, color="#4C72B0")
    ax.axhline(0, color="0.4", linewidth=0.8)
    ax.set_ylabel("per-scene delta PSNR (dB)")
    ax.set_title("REDS per-scene density gain", fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax = axes[1]
    pairs = [("L20_at_20", "L20_at_5"), ("L20_at_20", "L20_at_10")]
    xiph_delta = []
    for base, other in pairs:
        key_base = ("L20", "L20")
        key_other = ("L20", "L5") if other == "L20_at_5" else ("L20", "L10")
        values = [
            xiph_scene[key_other][scene] - xiph_scene[key_base][scene]
            for scene in xiph_scenes
            if scene in xiph_scene[key_other] and scene in xiph_scene[key_base]
        ]
        xiph_delta.append(values)
    ax.boxplot(xiph_delta, tick_labels=["test L5 - L20", "test L10 - L20"], widths=0.5)
    for index, values in enumerate(xiph_delta, start=1):
        jitter = np.random.default_rng(1).uniform(-0.09, 0.09, len(values))
        ax.scatter(index + jitter, values, s=14, alpha=0.75, color="#55A868")
    ax.axhline(0, color="0.4", linewidth=0.8)
    ax.set_ylabel("per-scene delta PSNR (dB)")
    ax.set_title("Xiph per-scene density gain (L20 model)", fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"density_paired.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps({
        "reds_common": summary["reds"]["common_set_mean"],
        "reds_own": summary["reds"]["own_set_mean"],
        "reds_per_scene": summary["reds"]["per_scene_delta"],
        "xiph_matrix": summary["xiph"]["matrix_train_vs_test"],
    }, indent=2))


if __name__ == "__main__":
    main()
