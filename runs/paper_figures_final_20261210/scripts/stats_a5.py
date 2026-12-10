r"""Final statistics: A5 matched-prior gains with the three weightings done right.

Round 2 reported ``frame_equal`` as the mean of the 32 per-scene means, i.e. the
same number as ``sequence_equal``.  The revision defines them separately:

    frame_equal    = mean over every matched frame delta
    sequence_equal = mean of the 32 per-sequence means
    fold_equal     = mean over the 8 folds of the per-fold frame means

Matched priors: each PRAF frame is paired with the SFP value of the *same* frame
(L5 targets are a subset of the L10 SFP dump, so no new inference is needed).

Outputs: data/a5_weighting.csv, data/a5_scenes.csv, data/a5_folds.csv, data/a5_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RATES = (100, 200, 300, 400, 500)


def load_dump(path: Path) -> tuple[dict[tuple, float], int]:
    values, duplicates = {}, 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (row["scene"], int(row["frame"]), int(row["rate"]))
            if key in values:
                duplicates += 1
            values[key] = float(row["psnr"])
    return values, duplicates


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    sorted_values = values[order]
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or sorted_values[index] != sorted_values[start]:
            if index - start > 1:
                ranks[order[start:index]] = ranks[order[start:index]].mean()
            start = index
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = rankdata(x) - (len(x) + 1) / 2, rankdata(y) - (len(y) + 1) / 2
    return float((rx * ry).sum() / np.sqrt((rx * rx).sum() * (ry * ry).sum()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--folds", default="data/xiph_cache/xiph_folds.json")
    parser.add_argument("--round1-a5", default="runs/paper_figures_20261210/A5/data.csv")
    parser.add_argument("--out", default="runs/paper_figures_final_20261210/data")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fold_of = {}
    for entry in json.loads(Path(args.folds).read_text(encoding="utf-8"))["folds"]:
        for scene in entry["test"]:
            assert scene not in fold_of, f"{scene} in two test folds"
            fold_of[scene] = entry["fold"]

    sfp: dict[tuple, float] = {}
    praf10: dict[tuple, float] = {}
    praf5: dict[tuple, float] = {}
    duplicates = {"sfp": 0, "praf10": 0, "praf5": 0}
    for fold in range(8):
        part, count = load_dump(Path(args.runs) / f"xiph_cv_fold{fold}_nafnet/test_samples.jsonl")
        duplicates["sfp"] += count
        sfp.update(part)
        part, count = load_dump(Path(args.runs) / f"xiph_cv_fold{fold}_burstk6_gop10-ssim/test_gop10.samples.jsonl")
        duplicates["praf10"] += count
        praf10.update(part)
        part, count = load_dump(Path(args.runs) / f"xiph_cv_fold{fold}_burstk6_gop10-ssim/test_gop5.samples.jsonl")
        duplicates["praf5"] += count
        praf5.update(part)

    # fold ownership: every PRAF frame must come from the fold that owns its scene
    for label, records in (("praf10", praf10), ("praf5", praf5)):
        for scene, frame, rate in records:
            assert scene in fold_of, f"{scene} missing from the fold map ({label})"

    l10_ids = set(praf10) & set(sfp)
    l5_ids = set(praf5) & set(sfp)
    assert len(l10_ids) == 77805, f"L10 matched {len(l10_ids)} != 77805"
    assert len(l5_ids) == 69165, f"L5 matched {len(l5_ids)} != 69165"
    assert l5_ids <= l10_ids

    motion = {}
    with Path(args.round1_a5).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            motion[row["scene"]] = float(row["motion"])

    result = {"matched": {"L10": len(l10_ids), "L5": len(l5_ids)},
              "duplicates": duplicates, "weightings": {}, "per_scene": {},
              "spearman": {}, "cross_check": {"L10_expected": 3.7787, "L5_expected": 4.3191,
                                              "rho_L10_expected": -0.7248, "rho_L5_expected": -0.6764}}
    scene_rows, fold_rows = [], []
    for label, ids, praf in (("L10", l10_ids, praf10), ("L5", l5_ids, praf5)):
        deltas = {key: praf[key] - sfp[key] for key in ids}
        by_scene = defaultdict(list)
        by_fold = defaultdict(list)
        for (scene, _, _), value in deltas.items():
            by_scene[scene].append(value)
            by_fold[fold_of[scene]].append(value)
        frame_equal = float(np.mean(list(deltas.values())))
        sequence_equal = float(np.mean([np.mean(values) for values in by_scene.values()]))
        fold_equal = float(np.mean([np.mean(values) for values in by_fold.values()]))
        result["weightings"][label] = {
            "frame_equal": round(frame_equal, 4),
            "sequence_equal": round(sequence_equal, 4),
            "fold_equal": round(fold_equal, 4),
            "frames": len(deltas), "scenes": len(by_scene), "folds": len(by_fold),
        }
        for scene in sorted(by_scene):
            scene_rows.append({"density": label, "scene": scene, "fold": fold_of[scene],
                               "frames": len(by_scene[scene]),
                               "gain_db": round(float(np.mean(by_scene[scene])), 4)})
        for fold in sorted(by_fold):
            fold_rows.append({"density": label, "fold": fold,
                              "frames": len(by_fold[fold]),
                              "gain_db": round(float(np.mean(by_fold[fold])), 4)})
        scenes = sorted(by_scene)
        motion_values = np.array([motion[scene] for scene in scenes])
        series = np.array([float(np.mean(by_scene[scene])) for scene in scenes])
        result["spearman"][label] = round(spearman(motion_values, series), 4)
        order = np.argsort(motion_values)
        groups = np.array_split(order, 3)
        result["per_scene"][label] = {
            "terciles": [
                {"label": name, "scenes": len(group),
                 "gain_mean": round(float(series[group].mean()), 4),
                 "motion_mean": round(float(motion_values[group].mean()), 4)}
                for name, group in zip(("low", "mid", "high"), groups)
            ]
        }
        # per-rate view for the figure
        result.setdefault("per_rate", {})[label] = {
            str(rate): round(float(np.mean([value for key, value in deltas.items()
                                            if key[2] == rate])), 4)
            for rate in RATES
        }
    result["L20"] = "deferred: L20 targets include frames divisible by 10, absent from the " \
                    "L=10 SFP dumps"

    for name, rows_ in (("a5_scenes.csv", scene_rows), ("a5_folds.csv", fold_rows)):
        with (out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_[0]))
            writer.writeheader()
            writer.writerows(rows_)
    with (out / "a5_weighting.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["density", "weighting", "gain_db", "frames", "scenes"])
        for label in ("L10", "L5"):
            entry = result["weightings"][label]
            for weighting in ("frame_equal", "sequence_equal", "fold_equal"):
                writer.writerow([label, weighting, entry[weighting], entry["frames"], entry["scenes"]])
    (out / "a5_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print(json.dumps(result["weightings"], indent=2))
    print(json.dumps(result["spearman"]))


if __name__ == "__main__":
    main()
