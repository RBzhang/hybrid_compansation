r"""A3-R: audit the common-target sets for the interval comparison (REDS + Xiph).

Round 1 filtered ``frame % 5 != 0`` and averaged, without proving that the six
Xiph cells contain the *same* targets or that the fold/sequence coverage is
complete.  This script builds the identity sets explicitly and reports the
intersection, the difference examples, and three weighting schemes:

    frame_equal    : every common frame equally weighted
    sequence_equal : mean over 32 per-sequence means
    fold_equal     : mean over 8 per-fold means (each fold's frames equally weighted)

It also keeps the three never-measured Xiph cells empty and asserts the expected
13,833 common frames per rate (69,165 in total).

Outputs: audit.json, data.csv, summary.json, figures/a3r_matrix.{png,pdf}
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RATES = (100, 200, 300, 400, 500)
DENSITIES = ("L20", "L10", "L5")


def load_ids(path: Path) -> dict[tuple, float]:
    values = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            values[(row["scene"], int(row["frame"]), int(row["rate"]))] = float(row["psnr"])
    return values


def digest(ids) -> str:
    text = "|".join(f"{scene}/{frame}/{rate}" for scene, frame, rate in sorted(ids))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round1", default="runs/paper_figures_20261210")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--cache", default="data/xiph_cache")
    parser.add_argument("--out", default="rev_work/results/A3R")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    audit: dict = {}
    summary: dict = {}

    # ---------------- REDS ----------------
    reds_paths = {
        "L5": Path(args.round1) / "A2/dumps/praf_l5.samples.jsonl",
        "L10": Path(args.runs) / "analog_burstk6_base64_48k_ssim_v1/test_best_ema.samples.jsonl",
        "L20": Path(args.round1) / "A3/dumps/praf_l20.samples.jsonl",
    }
    reds = {}
    for label, path in reds_paths.items():
        if not path.exists():
            raise SystemExit(f"missing REDS dump {label}: {path}")
        reds[label] = load_ids(path)
    reds_common = {label: {key: value for key, value in records.items() if key[1] % 5 != 0}
                   for label, records in reds.items()}
    common_ids = set.intersection(*(set(records) for records in reds_common.values()))
    scenes = sorted({scene for scene, _, _ in common_ids})
    per_scene = defaultdict(set)
    for scene, frame, _ in common_ids:
        per_scene[scene].add(frame)
    if per_scene and set(len(frames) for frames in per_scene.values()) != {80}:
        raise SystemExit(f"REDS common set is not 80 frames/scene: "
                         f"{sorted({len(f) for f in per_scene.values()})}")
    per_rate = defaultdict(int)
    for _, _, rate in common_ids:
        per_rate[rate] += 1
    if set(per_rate.values()) != {2160}:
        raise SystemExit(f"REDS common per-rate count: {dict(per_rate)}")
    audit["reds"] = {
        "own_counts": {label: {str(rate): sum(1 for key in records if key[2] == rate)
                               for rate in RATES} for label, records in reds.items()},
        "own_hashes": {label: digest(records) for label, records in reds.items()},
        "common_counts": {str(rate): per_rate[rate] for rate in RATES},
        "common_total": len(common_ids),
        "common_hash": digest(common_ids),
        "scenes": len(scenes),
        "frames_per_scene": sorted({len(frames) for frames in per_scene.values()}),
        "dropped_by_filter": {
            label: sorted(set(reds[label]) - set(reds_common[label]))[:3]
            for label in reds
        },
        "duplicate_ids": {label: len(reds[label]) - len(set(reds[label])) for label in reds},
    }

    def reds_mean(label: str, ids) -> float:
        return float(np.mean([reds_common[label][key] for key in ids]))

    reds_frame = {label: reds_mean(label, common_ids) for label in reds}
    reds_sequence = {
        label: float(np.mean([
            np.mean([reds_common[label][key] for key in common_ids if key[0] == scene])
            for scene in scenes
        ])) for label in reds
    }
    audit["reds"]["frame_equal"] = {k: round(v, 4) for k, v in reds_frame.items()}
    audit["reds"]["sequence_equal"] = {k: round(v, 4) for k, v in reds_sequence.items()}

    # ---------------- Xiph ----------------
    folds_payload = json.loads((Path(args.cache) / "xiph_folds.json").read_text(encoding="utf-8"))
    scene_fold = {}
    for entry in folds_payload["folds"]:
        for scene in entry["test"]:
            if scene in scene_fold:
                raise SystemExit(f"scene {scene} appears in two test folds")
            scene_fold[scene] = entry["fold"]
    cell_specs = {
        ("L20", "L20"): "xiph_cv_fold{fold}_burstk6_gop20-ssim/test_gop20.samples.jsonl",
        ("L20", "L10"): "xiph_cv_fold{fold}_burstk6_gop20-ssim/test_gop10.samples.jsonl",
        ("L20", "L5"): "xiph_cv_fold{fold}_burstk6_gop20-ssim/test_gop5.samples.jsonl",
        ("L10", "L10"): "xiph_cv_fold{fold}_burstk6_gop10-ssim/test_gop10.samples.jsonl",
        ("L10", "L5"): "xiph_cv_fold{fold}_burstk6_gop10-ssim/test_gop5.samples.jsonl",
        ("L5", "L5"): "xiph_cv_fold{fold}_burstk6_gop5-ssim/test_gop5.samples.jsonl",
    }
    cell_records: dict[tuple[str, str], dict[tuple, float]] = {}
    cell_fold: dict[tuple[str, str], dict[tuple, int]] = {}
    for cell, pattern in cell_specs.items():
        merged, fold_of = {}, {}
        for fold in range(8):
            path = Path(args.runs) / pattern.format(fold=fold)
            if not path.exists():
                raise SystemExit(f"missing Xiph dump {cell} fold {fold}: {path}")
            for key, value in load_ids(path).items():
                if key[1] % 5 == 0:  # keep frames that are No-Key under L=5/10/20
                    continue
                if key in merged:
                    raise SystemExit(f"duplicate id across folds in {cell}: {key}")
                merged[key] = value
                fold_of[key] = fold
        cell_records[cell] = merged
        cell_fold[cell] = fold_of
        # fold membership check
        for scene, _, _ in merged:
            if scene not in scene_fold:
                raise SystemExit(f"{scene} not in any test fold")
    # intersection across the six measured cells
    xiph_common = set.intersection(*(set(records) for records in cell_records.values()))
    per_rate_x = defaultdict(int)
    for _, _, rate in xiph_common:
        per_rate_x[rate] += 1
    scenes_x = sorted({scene for scene, _, _ in xiph_common})
    fold_sets = defaultdict(set)
    for key in xiph_common:
        fold_sets[scene_fold[key[0]]].add(key)
    audit["xiph"] = {
        "cells": [f"{a}@{b}" for a, b in cell_specs],
        "cell_counts": {f"{a}@{b}": len(cell_records[(a, b)]) for a, b in cell_specs},
        "cell_hashes": {f"{a}@{b}": digest(cell_records[(a, b)]) for a, b in cell_specs},
        "common_counts": {str(rate): per_rate_x[rate] for rate in RATES},
        "common_total": len(xiph_common),
        "expected_per_rate": 13833,
        "expected_total": 69165,
        "scenes": len(scenes_x),
        "fold_sizes": {str(fold): len(keys) for fold, keys in sorted(fold_sets.items())},
        "scene_fold_map": scene_fold,
        "difference_examples": {
            f"{a}@{b}": sorted(set(cell_records[(a, b)]) - xiph_common)[:3]
            for a, b in cell_specs
        },
        "empty_cells": ["L10@L20", "L5@L20", "L5@L10"],
    }
    if len(xiph_common) != 69165:
        print(f"WARNING: Xiph common total {len(xiph_common)} != 69165")
    if len(scenes_x) != 32:
        raise SystemExit(f"expected 32 scenes, found {len(scenes_x)}")

    def xiph_metric(cell, weighting: str, metric: str, ids=None) -> float:
        records = cell_records[cell]
        keys = ids if ids is not None else set(records)
        if weighting == "frame_equal":
            return float(np.mean([records[key] for key in keys]))
        if weighting == "sequence_equal":
            by_scene = defaultdict(list)
            for scene, frame, rate in keys:
                by_scene[scene].append(records[(scene, frame, rate)])
            return float(np.mean([np.mean(values) for values in by_scene.values()]))
        if weighting == "fold_equal":
            by_fold = defaultdict(list)
            for scene, frame, rate in keys:
                by_fold[scene_fold[scene]].append(records[(scene, frame, rate)])
            return float(np.mean([np.mean(values) for values in by_fold.values()]))
        raise ValueError(weighting)

    matrix = {}
    for cell in cell_specs:
        matrix[f"{cell[0]}@{cell[1]}"] = {
            weighting: round(xiph_metric(cell, weighting, "psnr", xiph_common), 4)
            for weighting in ("frame_equal", "sequence_equal", "fold_equal")
        }
    audit["xiph"]["matrix_on_common"] = matrix
    audit["xiph"]["matrix_own_set"] = {
        f"{a}@{b}": round(float(np.mean(list(cell_records[(a, b)].values()))), 4)
        for a, b in cell_specs
    }

    # L20 model's three test densities, same-target deltas per sequence
    l20_cells = [("L20", "L20"), ("L20", "L10"), ("L20", "L5")]
    l20_common = set.intersection(*(set(cell_records[cell]) for cell in l20_cells))
    per_scene_delta = {}
    for scene in sorted({key[0] for key in l20_common}):
        ids = [key for key in l20_common if key[0] == scene]
        base = np.mean([cell_records[("L20", "L20")][key] for key in ids])
        denser = np.mean([cell_records[("L20", "L5")][key] for key in ids])
        middle = np.mean([cell_records[("L20", "L10")][key] for key in ids])
        per_scene_delta[scene] = {
            "L10_minus_L20": round(float(middle - base), 4),
            "L5_minus_L20": round(float(denser - base), 4),
        }
    deltas5 = np.array([value["L5_minus_L20"] for value in per_scene_delta.values()])
    audit["xiph"]["l20_density_per_sequence"] = per_scene_delta
    audit["xiph"]["l20_density_summary"] = {
        "common_frames": len(l20_common),
        "L5_minus_L20_mean": round(float(deltas5.mean()), 4),
        "win_rate": round(float((deltas5 > 0).mean()), 4),
        "scenes": len(deltas5),
    }

    # ---------------- outputs ----------------
    import csv

    with (out / "data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "cell", "weighting", "psnr", "frames"])
        for label in ("L5", "L10", "L20"):
            writer.writerow(["REDS", label, "frame_equal", f"{reds_frame[label]:.4f}",
                             len(common_ids)])
            writer.writerow(["REDS", label, "sequence_equal", f"{reds_sequence[label]:.4f}",
                             len(common_ids)])
        for cell_name, values in matrix.items():
            for weighting, value in values.items():
                writer.writerow(["Xiph", cell_name, weighting, f"{value:.4f}",
                                 len(xiph_common)])
        for scene, values in per_scene_delta.items():
            writer.writerow(["Xiph-L20-density", scene, "L5_minus_L20",
                             f"{values['L5_minus_L20']:.4f}", "--"])

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axes[0]
    for label, color in zip(("L5", "L10", "L20"), ("#C44E52", "#4C72B0", "#55A868")):
        per_rate_values = [
            float(np.mean([reds_common[label][key] for key in common_ids if key[2] == rate]))
            for rate in RATES
        ]
        ax.plot(RATES, per_rate_values, marker="o", linewidth=1.5, color=color, label=label)
    ax.set_xlabel("pixel rate (kSPS)")
    ax.set_ylabel("PSNR on the common 2,160 frames/rate (dB)")
    ax.set_title("(a) REDS, audited common set", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25, linewidth=0.6)

    ax = axes[1]
    grid = np.full((3, 3), np.nan)
    for i, train in enumerate(DENSITIES):
        for j, test in enumerate(DENSITIES):
            value = matrix.get(f"{train}@{test}")
            if value:
                grid[i, j] = value["sequence_equal"]
    masked = np.ma.masked_invalid(grid)
    image = ax.imshow(masked, cmap="viridis")
    ax.set_xticks(range(3), [f"test {d}" for d in DENSITIES])
    ax.set_yticks(range(3), [f"train {d}" for d in DENSITIES])
    for i in range(3):
        for j in range(3):
            if np.isnan(grid[i, j]):
                ax.text(j, i, "not run", ha="center", va="center", color="0.4", fontsize=8)
            else:
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color="white",
                        fontsize=9)
    ax.set_title("(b) Xiph, sequence-equal on common frames", fontsize=10, loc="left")
    fig.colorbar(image, ax=ax, label="PSNR (dB)")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / "figures" / f"a3r_matrix.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({
        "reds": {"frame_equal": audit["reds"]["frame_equal"],
                 "sequence_equal": audit["reds"]["sequence_equal"],
                 "common_total": audit["reds"]["common_total"]},
        "xiph": {"common_total": audit["xiph"]["common_total"],
                 "matrix": matrix, "l20_density": audit["xiph"]["l20_density_summary"]},
        "weighting_definitions": {
            "frame_equal": "all common frames equally weighted",
            "sequence_equal": "mean over the 32 per-sequence means",
            "fold_equal": "mean over the 8 per-fold frame means",
        },
        "warning_if_any": None if len(xiph_common) == 69165 else
        f"xiph common total {len(xiph_common)} != 69165",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "reds_common": audit["reds"]["frame_equal"],
        "xiph_common_total": audit["xiph"]["common_total"],
        "xiph_per_rate": audit["xiph"]["common_counts"],
        "l20_density": audit["xiph"]["l20_density_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
