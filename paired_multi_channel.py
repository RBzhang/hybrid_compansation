r"""Paired scene-cluster bootstrap for multi-channel per-frame dumps (§5.3).

The independent resampling unit is the **test scene** (27 of them), not the frame
and not the condition.  A bootstrap draw takes one scene index set and applies
the *same* indices to every condition, so the cross-condition aggregate CI
respects the shared-scene design.  The statistic is the condition-equal mean of
per-condition means, which is the reporting unit of the protocol.

Usage::

    python paired_multi_channel.py `
        --samples runs/attenuation_300ksps_20261213/metrics/l10_a1.csv.gz `
        --method-a praf --method-b sfp --gop 10 `
        --out runs/attenuation_300ksps_20261213/metrics/l10_a1_paired_praf_vs_sfp.json

    # add the retransmission sensitivity (exclude retransmitted 90 dB frames)
    python paired_multi_channel.py ... --exclude-retransmitted
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261213
ITERATIONS = 5000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, help="per-frame CSV gzip from evaluate_multi_channel.py")
    parser.add_argument("--method-a", required=True)
    parser.add_argument("--method-b", required=True)
    parser.add_argument("--conditions", default="", help="default = all conditions present in the dump")
    parser.add_argument("--gop", type=int, default=None, help="filter by L (default: all present)")
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--exclude-retransmitted", action="store_true",
                        help="drop the 90 dB retransmitted frames (sensitivity run)")
    parser.add_argument("--exclude-list", default=None,
                        help="CSV of (condition,scene,frame) identities to drop, header required")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def read_rows(path: Path, method: str, methods_filter: set[str], gop: int | None,
              conditions: set[str], excluded: set[tuple[str, str, int]]) -> dict:
    """rows[condition][scene] = list of (psnr_a, ssim_a, mse_a, psnr_b, ssim_b, mse_b)."""
    data: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] not in methods_filter:
                continue
            if gop is not None and int(row["gop"]) != gop:
                continue
            if conditions and row["condition_id"] not in conditions:
                continue
            identity = (row["condition_id"], row["scene"], int(row["frame"]))
            if identity in excluded:
                continue
            data[row["condition_id"]][row["scene"]].append(
                (row["method"], float(row["psnr"]), float(row["ssim"]), float(row["mse"]))
            )
    del method
    return data


def pair_per_scene(data: dict, method_a: str, method_b: str) -> dict[str, dict[str, dict[str, float]]]:
    """Per (condition, scene): weighted mean delta of A-B plus the PSNR win rate.

    Rows of the dump are emitted frame-by-frame in the same order for every
    method, so the k-th row of A and the k-th row of B are the same frame.
    """
    result: dict[str, dict[str, dict[str, float]]] = {}
    for condition_id, scenes in data.items():
        per_scene: dict[str, dict[str, float]] = {}
        for scene, records in scenes.items():
            values_a = [(psnr, ssim, mse) for method, psnr, ssim, mse in records
                        if method == method_a]
            values_b = [(psnr, ssim, mse) for method, psnr, ssim, mse in records
                        if method == method_b]
            n = min(len(values_a), len(values_b))
            if n == 0:
                continue
            delta_psnr = np.array([values_a[i][0] - values_b[i][0] for i in range(n)])
            delta_ssim = np.array([values_a[i][1] - values_b[i][1] for i in range(n)])
            delta_mse = np.array([values_a[i][2] - values_b[i][2] for i in range(n)])
            per_scene[scene] = {
                "n": float(n),
                "d_psnr": float(delta_psnr.mean()),
                "d_ssim": float(delta_ssim.mean()),
                "d_mse": float(delta_mse.mean()),
                "win_psnr": float((delta_psnr > 0).mean()),
            }
        result[condition_id] = per_scene
    return result


def bootstrap(per_scene: dict[str, dict[str, dict[str, float]]], iterations: int,
              seed: int) -> dict:
    """Scene-cluster bootstrap with the same scene indices reused per condition."""
    scenes = sorted({scene for scenes in per_scene.values() for scene in scenes})
    conditions = sorted(per_scene)
    rng = np.random.default_rng(seed)
    index_of = {scene: index for index, scene in enumerate(scenes)}
    # per condition: [n_scenes, 5] = d_psnr, d_ssim, d_mse, win, n
    arrays: dict[str, np.ndarray] = {}
    for condition_id in conditions:
        block = np.full((len(scenes), 5), np.nan)
        for scene, values in per_scene[condition_id].items():
            block[index_of[scene]] = [
                values["d_psnr"], values["d_ssim"], values["d_mse"],
                values["win_psnr"], values["n"],
            ]
        arrays[condition_id] = block
    draws_per_condition = {condition_id: np.full((iterations, 3), np.nan)
                           for condition_id in conditions}
    draws_equal = np.full((iterations, 3), np.nan)
    for iteration in range(iterations):
        sample = rng.integers(0, len(scenes), size=len(scenes))
        per_condition_means = []
        for condition_id in conditions:
            block = arrays[condition_id][sample]
            mask = ~np.isnan(block[:, 0])
            if mask.sum() == 0:
                continue
            weights = block[mask, 4]
            means = np.array([
                float(np.average(block[mask, column], weights=weights)) for column in range(3)
            ])
            draws_per_condition[condition_id][iteration] = means
            per_condition_means.append(means)
        if per_condition_means:
            draws_equal[iteration] = np.mean(np.stack(per_condition_means), axis=0)
    summary = {}
    for condition_id in conditions:
        block = arrays[condition_id]
        mask = ~np.isnan(block[:, 0])
        weights = block[mask, 4]
        point = [float(np.average(block[mask, column], weights=weights)) for column in range(4)]
        summary[condition_id] = {
            "scenes": int(mask.sum()),
            "d_psnr": point[0],
            "d_psnr_ci95": [float(np.nanpercentile(draws_per_condition[condition_id][:, 0], 2.5)),
                            float(np.nanpercentile(draws_per_condition[condition_id][:, 0], 97.5))],
            "d_ssim": point[1],
            "d_mse": point[2],
            "win_psnr": point[3],
        }
    equal_point = [float(np.mean([summary[condition_id]["d_psnr"] for condition_id in conditions])),
                   float(np.mean([summary[condition_id]["d_ssim"] for condition_id in conditions])),
                   float(np.mean([summary[condition_id]["d_mse"] for condition_id in conditions]))]
    return {
        "scenes": len(scenes),
        "conditions": conditions,
        "condition_equal": {
            "d_psnr": equal_point[0],
            "d_psnr_ci95": [float(np.nanpercentile(draws_equal[:, 0], 2.5)),
                            float(np.nanpercentile(draws_equal[:, 0], 97.5))],
            "d_ssim": equal_point[1],
            "d_ssim_ci95": [float(np.nanpercentile(draws_equal[:, 1], 2.5)),
                            float(np.nanpercentile(draws_equal[:, 1], 97.5))],
            "d_mse": equal_point[2],
        },
        "per_condition": summary,
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    excluded: set[tuple[str, str, int]] = set()
    if args.exclude_list:
        with open(args.exclude_list, newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                excluded.add((row["condition_id"], row["scene"], int(row["frame"])))
    if args.exclude_retransmitted and not excluded:
        # the 90 dB retransmitted target frames, resolved from the vendored list
        source = Path("runs/attenuation_300ksps_20261213/audit/300KSPS_90dB_retransmission_sources.csv")
        with source.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                scene, frame = row["target_bmp"].lstrip("/").split("/")
                excluded.add(("att_r300_a090", scene, int(frame[:-4])))
    conditions = {part.strip() for part in args.conditions.split(",") if part.strip()}
    data = read_rows(Path(args.samples), args.method_a,
                     {args.method_a, args.method_b}, args.gop, conditions, excluded)
    per_scene = pair_per_scene(data, args.method_a, args.method_b)
    result = bootstrap(per_scene, args.iterations, args.seed)
    result.update({
        "kind": "paired_scene_cluster_bootstrap",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "samples": str(args.samples),
        "method_a": args.method_a,
        "method_b": args.method_b,
        "gop": args.gop,
        "iterations": args.iterations,
        "seed": args.seed,
        "excluded_identities": len(excluded),
        "exclude_retransmitted": bool(args.exclude_retransmitted),
        "statistic": "condition-equal mean of per-condition scene-weighted means; "
                     "scenes resampled jointly across conditions",
        "seconds": round(time.perf_counter() - started, 1),
    })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "out": args.out,
        "condition_equal": result["condition_equal"],
        "per_condition_psnr": {cid: round(value["d_psnr"], 3)
                               for cid, value in result["per_condition"].items()},
        "seconds": result["seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
