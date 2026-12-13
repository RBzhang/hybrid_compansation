r"""Full-video system composition for the multi-channel protocol (§5.2).

Builds the four system rows from the per-frame dumps, with the GT conventions the
task book requires:

===========  =========================================================  ============
system       every time slot                                          payload
===========  =========================================================  ============
Pure Analog  the real received frame (Raw)                            0
Analog+SFP   the SFP output of the real received frame at every slot   0
Hybrid (L)   GT at that L's reference slots, PRAF elsewhere            N_R x 75 KiB
Ideal Digital GT at every slot                                        N_T x 75 KiB
===========  =========================================================  ============

GT is exact: MSE = 0, SSIM = 1, PSNR = +inf (written as ``null`` plus
``is_lossless`` in JSON, never coerced into a finite mean).  Full-video mean MSE
and SSIM are computed per frame over N_T, so the Hybrid row is
``(sum_A MSE + 0) / N_T`` and ``(sum_A SSIM + N_R) / N_T`` -- never the simulated
subset's mean relabelled as the full-video result.  Pooled PSNR
(``10log10(1/mean MSE)``) is kept apart from the mean of per-frame PSNR.

Payload is the transparent *uncompressed* 8-bit grayscale payload
``N x 320 x 240 x 8 bit``; it is a definition, not an over-the-air measurement.

Usage::

    python build_multi_channel_systems.py `
        --all-frames runs/.../metrics/l10_all.json `          # raw + sfp on all 100 frames
        --praf-dump runs/.../metrics/l10_a1.csv.gz --gop 10 `
        --out runs/.../metrics/full_video_l10.json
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

FRAMES = 100
HEIGHT, WIDTH = 240, 320
PAYLOAD_KIB_PER_FRAME = WIDTH * HEIGHT * 8 / 8 / 1024  # 75 KiB for 320x240x8bit
SCENES_TEST = 27


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-frames", required=True,
                        help="summary JSON from evaluate_multi_channel.py --include-keys --methods raw,sfp")
    parser.add_argument("--all-frames-samples", default=None,
                        help="per-frame dump of the all-frames run (optional, enables exact Q gates)")
    parser.add_argument("--praf-dump", required=True, help="per-frame CSV gzip of the PRAF non-key run")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--conditions", default="", help="default = conditions present in the PRAF dump")
    parser.add_argument("--out", required=True)
    parser.add_argument("--csv-out", default=None, help="flat CSV of the rows")
    return parser.parse_args()


def read_all_frames_samples(path: Path) -> dict[tuple[str, str, int], dict[str, dict]]:
    """(condition, scene, frame) -> {method: row} for the all-frames run."""
    data: dict[tuple[str, str, int], dict[str, dict]] = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            identity = (row["condition_id"], row["scene"], int(row["frame"]))
            data[identity][row["method"]] = row
    return data


def read_praf_dump(path: Path, gop: int) -> dict[str, dict[tuple[str, int], dict]]:
    """condition -> (scene, frame) -> row, for the PRAF method at this L."""
    data: dict[str, dict[tuple[str, int], dict]] = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] != "praf":
                continue
            if int(row["gop"]) != gop:
                continue
            data[row["condition_id"]][(row["scene"], int(row["frame"]))] = row
    return data


def reference_frames(gop: int) -> set[int]:
    return set(range(0, FRAMES, gop))


def aggregate_full_video(nonkey_rows: list[dict], n_reference: int, n_total: int) -> dict:
    mse = np.array([float(row["mse"]) for row in nonkey_rows])
    ssim = np.array([float(row["ssim"]) for row in nonkey_rows])
    psnr = np.array([float(row["psnr"]) for row in nonkey_rows])
    mean_mse = (mse.sum() + 0.0 * n_reference) / n_total
    mean_ssim = (ssim.sum() + 1.0 * n_reference) / n_total
    q25 = (int(((psnr >= 25) & (ssim >= 0.90)).sum()) + n_reference) / n_total
    q30 = (int(((psnr >= 30) & (ssim >= 0.95)).sum()) + n_reference) / n_total
    return {
        "n_total": n_total,
        "n_reference": n_reference,
        "n_simulated": len(nonkey_rows),
        "mean_mse": float(mean_mse),
        "mean_ssim": float(mean_ssim),
        "pooled_psnr": float(10.0 * np.log10(1.0 / mean_mse)) if mean_mse > 0 else None,
        "q25_rate": float(q25),
        "q30_rate": float(q30),
        "frames": {
            "psnr_mean": float(psnr.mean()) if len(psnr) else None,
            "ssim_mean": float(ssim.mean()) if len(ssim) else None,
            "mse_mean": float(mse.mean()) if len(mse) else None,
        },
        "gt_exact": {"mse": 0.0, "ssim": 1.0, "psnr": None, "is_lossless": True},
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    all_frames_summary = json.loads(Path(args.all_frames).read_text(encoding="utf-8"))
    samples = (
        read_all_frames_samples(Path(args.all_frames_samples))
        if args.all_frames_samples else None
    )
    praf = read_praf_dump(Path(args.praf_dump), args.gop)
    conditions = [part.strip() for part in args.conditions.split(",") if part.strip()] or sorted(praf)
    references = reference_frames(args.gop)
    n_reference_per_condition = SCENES_TEST * len(references)
    n_total_per_condition = SCENES_TEST * FRAMES

    rows: list[dict] = []
    result = {
        "kind": "multi_channel_full_video",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "split": args.split,
        "gop": args.gop,
        "payload_definition": (
            f"uncompressed 8-bit grayscale payload: {PAYLOAD_KIB_PER_FRAME:.0f} KiB per frame "
            "(320x240x8 bit); counts are defined from the scheduled digital slots, not measured "
            "over the air"
        ),
        "conventions": {
            "gt": "MSE=0, SSIM=1, PSNR=+inf (null + is_lossless)",
            "full_video_mean_mse": "(sum over simulated slots + 0) / n_total",
            "full_video_mean_ssim": "(sum over simulated slots + n_reference) / n_total",
            "pooled_psnr": "10log10(1/full-video mean MSE), distinct from the mean of per-frame PSNR",
        },
        "conditions": {},
    }
    for condition_id in conditions:
        condition_summary = all_frames_summary["conditions"].get(condition_id)
        if condition_summary is None:
            raise ValueError(f"{condition_id} missing from the all-frames summary")
        nonkey = praf.get(condition_id, {})
        if not nonkey:
            raise ValueError(f"{condition_id}: no PRAF rows at L={args.gop}")
        per_scene_present = {int(scene) for scene, _ in nonkey}
        expected_simulated = len(per_scene_present) * (FRAMES - len(references))
        entry: dict = {
            "pixel_rate_ksps": condition_summary["pixel_rate_ksps"],
            "attenuation_db": condition_summary["attenuation_db"],
            "n_total": n_total_per_condition,
            "n_reference": n_reference_per_condition,
            "n_simulated": len(nonkey),
            "systems": {},
        }
        if len(nonkey) != expected_simulated:
            entry["warning"] = (
                f"expected {expected_simulated} simulated frames from {len(per_scene_present)} scenes, "
                f"found {len(nonkey)}"
            )

        # Pure Analog / Analog+SFP: every slot from the all-frames run
        for system, method in (("pure_analog", "raw"), ("analog_sfp", "sfp")):
            if samples is not None:
                per_condition = [
                    values[method] for (cid, _, _), values in samples.items()
                    if cid == condition_id and method in values
                ]
                if len(per_condition) != n_total_per_condition:
                    raise ValueError(
                        f"{condition_id}/{system}: {len(per_condition)} rows, "
                        f"expected {n_total_per_condition}"
                    )
                entry["systems"][system] = aggregate_full_video(per_condition, 0, n_total_per_condition)
            else:
                method_summary = condition_summary["methods"][method]
                entry["systems"][system] = {
                    "n_total": n_total_per_condition,
                    "n_reference": 0,
                    "n_simulated": n_total_per_condition,
                    "mean_mse": method_summary["mse"]["mean"],
                    "mean_ssim": method_summary["ssim"]["mean"],
                    "pooled_psnr": method_summary["pooled_psnr_from_mse"],
                    "q25_rate": method_summary["acceptance"]["q25_rate"],
                    "q30_rate": method_summary["acceptance"]["q30_rate"],
                    "frames": {
                        "psnr_mean": method_summary["psnr"]["mean"],
                        "ssim_mean": method_summary["ssim"]["mean"],
                        "mse_mean": method_summary["mse"]["mean"],
                    },
                    "note": "aggregated from the per-condition summary (no per-frame dump supplied)",
                }

        # Hybrid: GT at references, PRAF elsewhere
        entry["systems"]["hybrid"] = aggregate_full_video(
            list(nonkey.values()), n_reference_per_condition, n_total_per_condition
        )
        entry["systems"]["hybrid"]["payload_kib"] = n_reference_per_condition * PAYLOAD_KIB_PER_FRAME
        entry["systems"]["hybrid"]["digital_ratio"] = n_reference_per_condition / n_total_per_condition

        # Ideal Digital: exact
        entry["systems"]["ideal_digital"] = {
            "n_total": n_total_per_condition,
            "n_reference": n_total_per_condition,
            "n_simulated": 0,
            "mean_mse": 0.0,
            "mean_ssim": 1.0,
            "pooled_psnr": None,
            "q25_rate": 1.0,
            "q30_rate": 1.0,
            "frames": {"psnr_mean": None, "ssim_mean": None, "mse_mean": 0.0},
            "gt_exact": {"mse": 0.0, "ssim": 1.0, "psnr": None, "is_lossless": True},
            "payload_kib": n_total_per_condition * PAYLOAD_KIB_PER_FRAME,
            "digital_ratio": 1.0,
        }
        for system in ("pure_analog", "analog_sfp"):
            entry["systems"][system]["payload_kib"] = 0
            entry["systems"][system]["digital_ratio"] = 0.0
        result["conditions"][condition_id] = entry
        for system, values in entry["systems"].items():
            rows.append({
                "condition_id": condition_id,
                "pixel_rate_ksps": entry["pixel_rate_ksps"],
                "attenuation_db": "" if entry["attenuation_db"] is None else entry["attenuation_db"],
                "gop": args.gop,
                "system": system,
                "n_total": values["n_total"],
                "n_reference": values["n_reference"],
                "mean_mse": values["mean_mse"],
                "mean_ssim": values["mean_ssim"],
                "pooled_psnr": "" if values["pooled_psnr"] is None else values["pooled_psnr"],
                "q25_rate": values["q25_rate"],
                "q30_rate": values["q30_rate"],
                "payload_kib": values["payload_kib"],
                "digital_ratio": values["digital_ratio"],
            })
        print(f"{condition_id}: " + "  ".join(
            f"{system}={entry['systems'][system]['pooled_psnr'] if entry['systems'][system]['pooled_psnr'] is None else round(entry['systems'][system]['pooled_psnr'], 2)}"
            for system in ("pure_analog", "analog_sfp", "hybrid")
        ), flush=True)

    # five-condition (or all-condition) equal-weight row
    result["condition_equal"] = {}
    for system in result["conditions"][conditions[0]]["systems"]:
        entries = [entry["systems"][system] for entry in result["conditions"].values()]
        finite = [value for value in entries]
        result["condition_equal"][system] = {
            "mean_mse": float(np.mean([value["mean_mse"] for value in finite])),
            "mean_ssim": float(np.mean([value["mean_ssim"] for value in finite])),
            "q25_rate": float(np.mean([value["q25_rate"] for value in finite])),
            "q30_rate": float(np.mean([value["q30_rate"] for value in finite])),
            "pooled_psnr_of_mean_mse": (
                float(10.0 * np.log10(1.0 / np.mean([value["mean_mse"] for value in finite])))
                if np.mean([value["mean_mse"] for value in finite]) > 0 else None
            ),
        }
    result["seconds"] = round(time.perf_counter() - started, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.csv_out:
        Path(args.csv_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv_out, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({
        "out": args.out,
        "condition_equal": result["condition_equal"],
        "seconds": result["seconds"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

