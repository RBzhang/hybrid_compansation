r"""Final statistics: A3 common-target audit v2.

Fixes the round-2 audit:
  * every dump row's fold must equal the fold that owns its scene (asserted per row),
  * duplicates are detected before the dict is built,
  * ``own_set`` is now the true per-cell target set (no frame filter) with real
    fold x rate counts; ``common`` is the intersection of the six cells,
  * the Xiph common matrix reports fold-equal as the primary weighting, with
    sequence/frame equal alongside.
REDS keeps its own-set / common-set / difference accounting with hashes.

Outputs: data/a3_reds.csv, data/a3_own_cells.csv, data/a3_common_matrix.csv,
         data/a3_fold_rate.csv, data/a3_audit_v2.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RATES = (100, 200, 300, 400, 500)
DENSITIES = ("L20", "L10", "L5")
CELLS = {
    ("L20", "L20"): "xiph_cv_fold{fold}_burstk6_gop20-ssim/test_gop20.samples.jsonl",
    ("L20", "L10"): "xiph_cv_fold{fold}_burstk6_gop20-ssim/test_gop10.samples.jsonl",
    ("L20", "L5"): "xiph_cv_fold{fold}_burstk6_gop20-ssim/test_gop5.samples.jsonl",
    ("L10", "L10"): "xiph_cv_fold{fold}_burstk6_gop10-ssim/test_gop10.samples.jsonl",
    ("L10", "L5"): "xiph_cv_fold{fold}_burstk6_gop10-ssim/test_gop5.samples.jsonl",
    ("L5", "L5"): "xiph_cv_fold{fold}_burstk6_gop5-ssim/test_gop5.samples.jsonl",
}


def digest(ids) -> str:
    return hashlib.sha256(
        "|".join(f"{s}/{f}/{r}" for s, f, r in sorted(ids)).encode()).hexdigest()[:16]


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def weightings(records: dict[tuple, float], subset, fold_of, label: str) -> dict:
    values = [records[key] for key in subset]
    by_scene = defaultdict(list)
    by_fold = defaultdict(list)
    for key in subset:
        by_scene[key[0]].append(records[key])
        by_fold[fold_of[key[0]]].append(records[key])
    return {
        "frame_equal": round(float(np.mean(values)), 4),
        "sequence_equal": round(float(np.mean([np.mean(v) for v in by_scene.values()])), 4),
        "fold_equal": round(float(np.mean([np.mean(v) for v in by_fold.values()])), 4),
        "frames": len(values), "scenes": len(by_scene), "folds": len(by_fold),
        "scope": label,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--round1", default="runs/paper_figures_20261210")
    parser.add_argument("--folds", default="data/xiph_cache/xiph_folds.json")
    parser.add_argument("--out", default="runs/paper_figures_final_20261210/data")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fold_of = {}
    for entry in json.loads(Path(args.folds).read_text(encoding="utf-8"))["folds"]:
        for scene in entry["test"]:
            assert scene not in fold_of
            fold_of[scene] = entry["fold"]

    audit: dict = {"fold_assertions": {}, "duplicates": {}, "own": {}, "common": {},
                   "fold_rate": {}, "empty_cells": ["L10@L20", "L5@L20", "L5@L10"]}
    own_records: dict[tuple, dict[tuple, float]] = {}
    fold_rate: dict[tuple, dict[int, int]] = {}
    for cell, pattern in CELLS.items():
        records: dict[tuple, float] = {}
        duplicates = 0
        per_fold: dict[int, int] = defaultdict(int)
        for fold in range(8):
            path = Path(args.runs) / pattern.format(fold=fold)
            rows = load_rows(path)
            seen: set[tuple] = set()
            for row in rows:
                key = (row["scene"], int(row["frame"]), int(row["rate"]))
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                assert key[0] in fold_of, f"{key[0]} missing from fold map"
                assert fold_of[key[0]] == fold, (
                    f"fold mismatch: {key[0]} belongs to fold {fold_of[key[0]]}, "
                    f"found in dump fold {fold}")
                records[key] = float(row["psnr"])
                per_fold[fold] += 1
        own_records[cell] = records
        fold_rate[cell] = dict(per_fold)
        audit["duplicates"][f"{cell[0]}@{cell[1]}"] = duplicates
        audit["fold_assertions"][f"{cell[0]}@{cell[1]}"] = "all rows match scene_fold"
        audit["own"][f"{cell[0]}@{cell[1]}"] = {
            "frames": len(records),
            "per_rate": {str(rate): sum(1 for key in records if key[2] == rate) for rate in RATES},
            "hash": digest(records),
        }
    common = set.intersection(*(set(records) for records in own_records.values()))
    assert len(common) == 69165, f"common {len(common)}"
    audit["common"] = {
        "frames": len(common),
        "per_rate": {str(rate): sum(1 for key in common if key[2] == rate) for rate in RATES},
        "scenes": len({key[0] for key in common}),
        "hash": digest(common),
        "identical_across_cells": all(set(records) >= common for records in own_records.values()),
    }
    for cell in CELLS:
        name = f"{cell[0]}@{cell[1]}"
        audit["fold_rate"][name] = {str(fold): count for fold, count in sorted(fold_rate[cell].items())}
        audit.setdefault("own_metrics", {})[name] = weightings(
            own_records[cell], set(own_records[cell]), fold_of, "own_set")
        audit.setdefault("common_metrics", {})[name] = weightings(
            own_records[cell], common, fold_of, "common_set")

    # ---------------- REDS ----------------
    reds_paths = {
        "L5": Path(args.round1) / "A2/dumps/praf_l5.samples.jsonl",
        "L10": Path(args.runs) / "analog_burstk6_base64_48k_ssim_v1/test_best_ema.samples.jsonl",
        "L20": Path(args.round1) / "A3/dumps/praf_l20.samples.jsonl",
    }
    reds = {}
    for label, path in reds_paths.items():
        records = {}
        duplicates = 0
        for row in load_rows(path):
            key = (row["scene"], int(row["frame"]), int(row["rate"]))
            if key in records:
                duplicates += 1
            records[key] = float(row["psnr"])
        reds[label] = records
        audit.setdefault("reds", {}).setdefault(label, {})["duplicates"] = duplicates
    common_reds = set.intersection(*(set(r) for r in reds.values()))
    scenes = sorted({key[0] for key in common_reds})
    per_scene = defaultdict(set)
    for scene, frame, _ in common_reds:
        per_scene[scene].add(frame)
    assert set(len(frames) for frames in per_scene.values()) == {80}
    assert len(common_reds) == 10800
    for label, records in reds.items():
        audit["reds"][label].update({
            "own_frames": len(records),
            "own_hash": digest(records),
            "common_frames": len(common_reds),
            "dropped": len(set(records) - common_reds),
            "own_mean": round(float(np.mean(list(records.values()))), 4),
            "common_mean": round(float(np.mean([records[key] for key in common_reds])), 4),
        })
    per_rate_common = {
        str(rate): {label: round(float(np.mean([reds[label][key] for key in common_reds
                                                if key[2] == rate])), 4)
                    for label in ("L5", "L10", "L20")}
        for rate in RATES
    }
    audit["reds"]["common_per_rate"] = per_rate_common
    audit["reds"]["common_hash"] = digest(common_reds)
    audit["reds"]["scenes"] = len(scenes)

    # ---------------- write ----------------
    with (out / "a3_reds.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["density", "rate_ksps", "psnr_common_set", "frames"])
        for rate in RATES:
            for label in ("L5", "L10", "L20"):
                writer.writerow([label, rate, per_rate_common[str(rate)][label], 2160])
    with (out / "a3_own_cells.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cell", "frames", "frame_equal", "sequence_equal", "fold_equal"])
        for name, entry in audit["own_metrics"].items():
            writer.writerow([name, entry["frames"], entry["frame_equal"],
                             entry["sequence_equal"], entry["fold_equal"]])
    with (out / "a3_common_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["train_density", "test_density", "fold_equal", "sequence_equal",
                         "frame_equal", "frames"])
        for cell in CELLS:
            name = f"{cell[0]}@{cell[1]}"
            entry = audit["common_metrics"][name]
            writer.writerow([cell[0], cell[1], entry["fold_equal"], entry["sequence_equal"],
                             entry["frame_equal"], entry["frames"]])
    with (out / "a3_fold_rate.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cell", "fold", "frames"])
        for name, entry in audit["fold_rate"].items():
            for fold, count in entry.items():
                writer.writerow([name, fold, count])
    (out / "a3_audit_v2.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(json.dumps({
        "common": audit["common"],
        "fold_equal_matrix": {name: entry["fold_equal"]
                              for name, entry in audit["common_metrics"].items()},
        "reds_common": per_rate_common,
    }, indent=2)[:1200])


if __name__ == "__main__":
    main()
