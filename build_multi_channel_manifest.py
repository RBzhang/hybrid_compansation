r"""P0 dataset audit and manifest for the 300 kSPS attenuation task.

Implements §2 of ``docs/ATTENUATION_300KSPS_TRAINING_TEST_PLAN_20261213.md``:

1. identity: every condition has exactly one BMP/JSON per (scene, frame), the
   GT has exactly one PNG per (scene, frame), 270 scenes x 100 frames, strict
   numeric naming and ordering;
2. header/metadata: 320x240 8-bit images, ``pixel_rate_hz`` matching the
   condition (all new ones 300 kSPS), ``frame_byte_slots=100000``,
   ``scan_order=serpentine``;
3. content: full SHA-256 manifest of the images and the per-frame JSON;
4. 90 dB retransmission provenance from the vendored upstream source list,
   counted per split;
5. bridge to the shipped baseline caches: the raw BMP/PNG decodes are compared
   byte-for-byte against ``data/analog_cache`` so U1 may legally mix the
   historical five rates with the new five attenuations;
6. Raw PSNR cross-check against the upstream analysis table -- a strong identity
   check (the SSIM window differs upstream and is not compared).

Nothing under the raw data roots is modified; everything here is read-only.

Run::

    python build_multi_channel_manifest.py --out runs/attenuation_300ksps_20261213
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from multi_channel_probe import (
    clean_bridge_job,
    noisy_bridge_job,
    png_header,
    probe_frame,
    raw_psnr_job,
    sha256_digest,
    sha256_file,
)
from multi_channel_spec import (
    ATT_CONDITIONS,
    ATT_ROOT,
    CONDITIONS,
    FRAMES,
    GT_ROOT,
    HEIGHT,
    ORIG_CONDITIONS,
    SPLITS,
    WIDTH,
    condition,
)

UPSTREAM_RAW_PSNR = {
    "att_r300_a000": 21.043,
    "att_r300_a060": 21.038,
    "att_r300_a070": 20.999,
    "att_r300_a080": 20.600,
    "att_r300_a090": 18.083,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/attenuation_300ksps_20261213")
    parser.add_argument("--retransmission-csv", default=None,
                        help="defaults to <out>/audit/300KSPS_90dB_retransmission_sources.csv")
    parser.add_argument("--hash", default="full", choices=("full", "sample", "none"))
    parser.add_argument("--hash-sample", type=int, default=500,
                        help="files per condition when --hash sample")
    parser.add_argument("--raw-psnr", default="full", choices=("full", "sample", "none"))
    parser.add_argument("--psnr-sample", type=int, default=400,
                        help="frames per condition when the PSNR cross-check is sampled")
    parser.add_argument("--workers", type=int, default=4,
                        help="worker processes (keep modest: torch/cv2 DLLs are paged in per worker)")
    parser.add_argument("--skip-bridge", action="store_true")
    return parser.parse_args()


# ------------------------------------------------------------------- scanning
def scan_condition(condition_id: str) -> dict:
    spec = condition(condition_id)
    root = spec.image_root
    if not root.is_dir():
        raise FileNotFoundError(f"condition root missing: {root}")
    scenes: dict[int, dict[int, Path]] = {}
    json_present = 0
    bmp_present = 0
    extra: list[str] = []
    for scene_dir in sorted(root.iterdir()):
        if not scene_dir.is_dir():
            extra.append(scene_dir.name)
            continue
        if not (scene_dir.name.isdigit() and len(scene_dir.name) == 3):
            raise ValueError(f"unexpected scene directory name {scene_dir.name!r} in {root}")
        frames: dict[int, Path] = {}
        for entry in sorted(scene_dir.iterdir()):
            if entry.suffix == ".bmp":
                if not (entry.stem.isdigit() and len(entry.stem) == 8):
                    raise ValueError(f"unexpected frame name {entry.name!r} in {scene_dir}")
                frame = int(entry.stem)
                if frame in frames:
                    raise ValueError(f"duplicate frame {frame} in {scene_dir}")
                frames[frame] = entry
                bmp_present += 1
            elif entry.suffix == ".json":
                json_present += 1
            else:
                extra.append(str(entry.relative_to(root)))
        scenes[int(scene_dir.name)] = frames
    return {
        "condition_id": condition_id,
        "scenes": scenes,
        "json_present": json_present,
        "bmp_present": bmp_present,
        "extra_files": extra,
    }


def split_of(scene: int) -> str:
    name = f"{scene:03d}"
    for split, members in SPLITS.items():
        if name in members:
            return split
    return "unknown"


def build_manifest_rows(scans: dict[str, dict], retransmitted: set[tuple[str, str]]
                        ) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    errors: list[str] = []
    for condition_id, scan in scans.items():
        spec = condition(condition_id)
        for scene in range(270):
            frames = scan["scenes"].get(scene)
            if not frames:
                errors.append(f"{condition_id}: missing scene {scene:03d}")
                continue
            for frame in range(FRAMES):
                bmp = frames.get(frame)
                if bmp is None:
                    errors.append(f"{condition_id}: missing frame {scene:03d}/{frame:08d}.bmp")
                    continue
                json_path = bmp.with_suffix(".json")
                if not json_path.exists():
                    errors.append(f"{condition_id}: missing JSON {scene:03d}/{frame:08d}.json")
                rows.append(
                    {
                        "condition_id": condition_id,
                        "capture_id": spec.capture_id,
                        "pixel_rate_ksps": spec.pixel_rate_ksps,
                        "attenuation_db": "" if spec.attenuation_db is None else spec.attenuation_db,
                        "scene_id": f"{scene:03d}",
                        "frame_id": frame,
                        "split": split_of(scene),
                        "gt_relpath": f"GT_320x240/{scene:03d}/{frame:08d}.png",
                        "bmp_relpath": f"{condition_id}/{scene:03d}/{frame:08d}.bmp",
                        "json_relpath": f"{condition_id}/{scene:03d}/{frame:08d}.json",
                        "retransmitted_90db": 1
                        if (condition_id, f"{scene:03d}/{frame:08d}.bmp") in retransmitted
                        else 0,
                        "valid_image": 1,
                        "exclusion_reason": "",
                    }
                )
    return rows, errors


def load_retransmission(out: Path, explicit: str | None) -> tuple[list[dict], dict]:
    path = Path(explicit) if explicit else out / "audit" / "300KSPS_90dB_retransmission_sources.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"retransmission source list missing: {path}; obtain it from hybrid_receive "
            "@58a2025 analysis/300KSPS_90dB_retransmission_sources.csv"
        )
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    by_source: dict[str, int] = {}
    for row in rows:
        by_source[row["source_dir"]] = by_source.get(row["source_dir"], 0) + 1
    info = {
        "path": str(path),
        "sha256": sha256_file(str(path))[1],
        "rows": len(rows),
        "by_source_dir": by_source,
        "first_rows": rows[:2],
        "provenance": "hybrid_receive @58a2025 analysis/300KSPS_90dB_retransmission_sources.csv",
    }
    return rows, info


def check_gt() -> dict:
    gt_files = sorted(GT_ROOT.glob("*/*.png"))
    problems: list[str] = []
    present: dict[int, set[int]] = {scene: set() for scene in range(270)}
    for path in gt_files:
        scene_name, frame_name = path.parent.name, path.stem
        if not (scene_name.isdigit() and len(scene_name) == 3):
            problems.append(f"bad GT scene directory {scene_name!r}")
            continue
        if not (frame_name.isdigit() and len(frame_name) == 8):
            problems.append(f"bad GT frame name {path.name!r}")
            continue
        scene = int(scene_name)
        frame = int(frame_name)
        if frame in present[scene]:
            problems.append(f"duplicate GT frame {scene_name}/{frame_name}")
        present[scene].add(frame)
        width, height, bit_depth, color_type = png_header(str(path))
        if (width, height) != (WIDTH, HEIGHT) or bit_depth != 8:
            problems.append(f"{path}: {(width, height, bit_depth)} unexpected")
        if color_type != 0:
            problems.append(f"{path}: PNG color type {color_type} is not 8-bit grayscale")
    missing = [
        f"{scene:03d}/{frame:08d}"
        for scene in range(270)
        for frame in range(FRAMES)
        if frame not in present[scene]
    ]
    return {
        "files": len(gt_files),
        "expected": 270 * FRAMES,
        "missing": len(missing),
        "missing_examples": missing[:20],
        "problem_count": len(problems),
        "problems": problems[:50],
        "relative_root": GT_ROOT.name,
    }


def bridge_report(cache_root: Path, workers: int) -> dict:
    """Byte-level bridge between the raw sources and the shipped analog caches."""
    report: dict = {"cache_root": str(cache_root), "clean": {}, "noisy": {}}
    clean_path = str(cache_root / "clean.npy")
    shape = list(np.load(clean_path, mmap_mode="r").shape)
    report["clean"] = {
        "shape": shape,
        "sha256": sha256_file(clean_path)[1],
        "jobs": [],
        "checked": 270 * FRAMES,
    }
    spans = [(clean_path, start, min(start + 30, 270)) for start in range(0, 270, 30)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(clean_bridge_job, spans))
    report["clean"]["jobs"] = results
    report["clean"]["mismatches"] = sum(item["mismatches"] for item in results)
    report["clean"]["first_mismatch"] = next(
        (item["first_mismatch"] for item in results if item["first_mismatch"]), None
    )
    jobs = []
    for cid in ORIG_CONDITIONS:
        path = str(cache_root / f"noisy_{condition(cid).cache_stem}.npy")
        jobs.extend((cid, path, start, min(start + 30, 270)) for start in range(0, 270, 30))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(noisy_bridge_job, jobs))
    for cid in ORIG_CONDITIONS:
        path = str(cache_root / f"noisy_{condition(cid).cache_stem}.npy")
        entries = [item for item in results if item["condition_id"] == cid]
        report["noisy"][cid] = {
            "array": Path(path).name,
            "checked": 270 * FRAMES,
            "mismatches": sum(item["mismatches"] for item in entries),
            "first_mismatch": next(
                (item["first_mismatch"] for item in entries if item["first_mismatch"]), None
            ),
            "sha256": sha256_file(path)[1],
        }
    return report


# ----------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    out = Path(args.out)
    (out / "audit").mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    # 1) directory structure -------------------------------------------------
    scans: dict[str, dict] = {}
    for cid in CONDITIONS:
        scans[cid] = scan_condition(cid)
        print(
            f"scan {cid:16s} scenes={len(scans[cid]['scenes']):3d} "
            f"bmp={scans[cid]['bmp_present']:6d} json={scans[cid]['json_present']:6d} "
            f"extra={len(scans[cid]['extra_files'])}",
            flush=True,
        )

    # 2) GT identity ---------------------------------------------------------
    gt = check_gt()

    # 3) per-frame header + JSON metadata -----------------------------------
    jobs: list[tuple[str, str, str, int]] = []
    for cid, scan in scans.items():
        spec = condition(cid)
        for scene, frames in scan["scenes"].items():
            for frame, bmp in frames.items():
                jobs.append((cid, str(bmp), str(bmp.with_suffix(".json")), spec.pixel_rate_ksps))
    print(f"probing {len(jobs)} frame records with {args.workers} workers", flush=True)
    metadata_problems: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, record in enumerate(pool.map(probe_frame, jobs, chunksize=1024)):
            if record is not None:
                metadata_problems.append(
                    {"condition_id": record[0], "bmp": record[1], "problems": record[2:]}
                )
            if (index + 1) % 50000 == 0:
                print(f"  probed {index + 1}/{len(jobs)}", flush=True)

    # 4) retransmission provenance ------------------------------------------
    retransmission_rows, retransmission_info = load_retransmission(out, args.retransmission_csv)
    retransmitted = {
        ("att_r300_a090", row["target_bmp"].lstrip("/")) for row in retransmission_rows
    }
    missing_targets = [
        row["target_bmp"] for row in retransmission_rows
        if not (ATT_ROOT / "300KSPS_90dB" / row["target_bmp"]).exists()
    ]

    # 5) manifest ------------------------------------------------------------
    rows, errors = build_manifest_rows(scans, retransmitted)
    print(f"manifest rows {len(rows)} (expected {len(CONDITIONS) * 270 * FRAMES})", flush=True)

    # 6) hashes --------------------------------------------------------------
    hash_paths: list[str] = []
    if args.hash == "full":
        hash_paths = [job[1] for job in jobs] + [job[2] for job in jobs]
        hash_paths.extend(str(path) for path in GT_ROOT.glob("*/*.png"))
    elif args.hash == "sample":
        for cid, scan in scans.items():
            taken = 0
            for scene, frames in scan["scenes"].items():
                for frame, bmp in frames.items():
                    hash_paths.append(str(bmp))
                    hash_paths.append(str(bmp.with_suffix(".json")))
                    taken += 1
                    if taken >= args.hash_sample:
                        break
                if taken >= args.hash_sample:
                    break
        hash_paths.extend(
            str(path) for path in sorted(GT_ROOT.glob("*/*.png"))[: args.hash_sample * len(CONDITIONS)]
        )
    hash_rows: list[tuple[str, str, int]] = []
    if hash_paths:
        print(f"hashing {len(hash_paths)} files", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, (digest, size) in enumerate(pool.map(sha256_digest, hash_paths, chunksize=1024)):
                hash_rows.append((hash_paths[index], digest, size))
                if (index + 1) % 100000 == 0:
                    print(f"  hashed {index + 1}/{len(hash_paths)}", flush=True)
        with gzip.open(out / "audit" / "file_hashes.csv.gz", "wt", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "sha256", "bytes"])
            writer.writerows(hash_rows)
        hash_dump = out / "audit" / "file_hashes.csv.gz"
        hash_dump_info = {
            "path": str(hash_dump),
            "sha256": sha256_file(hash_dump)[1],
            "bytes": hash_dump.stat().st_size,
            "note": "kept local (23 MB, regenerable); its SHA-256 is the reproducible index",
        }
    else:
        hash_dump_info = previous.get("hashes", {}).get("dump")

    # 7) Raw PSNR cross-check ------------------------------------------------
    psnr_jobs: list[tuple[str, list[tuple[str, str, int]]]] = []
    if args.raw_psnr != "none":
        for cid in ATT_CONDITIONS:
            spec = condition(cid)
            items: list[tuple[str, str, int]] = []
            for scene in range(270):
                if args.raw_psnr == "full":
                    frames = range(FRAMES)
                else:
                    frames = np.linspace(0, FRAMES - 1, args.psnr_sample).round().astype(int)
                for frame in frames:
                    frame = int(frame)
                    items.append((
                        str(GT_ROOT / f"{scene:03d}" / f"{frame:08d}.png"),
                        str(spec.image_root / f"{scene:03d}" / f"{frame:08d}.bmp"),
                        scene,
                    ))
            psnr_jobs.append((cid, items))
    raw_psnr: dict[str, dict] = {}
    if psnr_jobs:
        print("decoding raw frames for the PSNR cross-check", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(raw_psnr_job, psnr_jobs, chunksize=1):
                raw_psnr[result["condition_id"]] = result
                print(f"  {result['condition_id']}: n={result['frames']} "
                      f"per-frame={result['per_frame_psnr_mean']:.4f} "
                      f"pooled={result['pooled_psnr']:.4f}", flush=True)

    # 8) bridge to the shipped baseline caches -------------------------------
    bridge = None if args.skip_bridge else bridge_report(Path("data/analog_cache"), args.workers)
    if bridge:
        print(f"bridge clean mismatches={bridge['clean'].get('mismatches')} "
              f"noisy={ {key: value['mismatches'] for key, value in bridge['noisy'].items()} }",
              flush=True)

    # 9) write manifest + audit ---------------------------------------------
    manifest_path = out / "manifest.csv.gz"
    fieldnames = list(rows[0])
    with gzip.open(manifest_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    per_condition = {}
    for cid, scan in scans.items():
        per_condition[cid] = {
            "capture_id": condition(cid).capture_id,
            "family": condition(cid).family,
            "pixel_rate_ksps": condition(cid).pixel_rate_ksps,
            "attenuation_db": condition(cid).attenuation_db,
            "scenes": len(scan["scenes"]),
            "bmp": scan["bmp_present"],
            "json": scan["json_present"],
            "expected": 270 * FRAMES,
            "extra_files": scan["extra_files"][:20],
            "retransmitted_frames": sum(
                1 for row in rows if row["condition_id"] == cid and row["retransmitted_90db"]
            ),
        }
    split_counts = {
        cid: {
            split: sum(1 for row in rows if row["condition_id"] == cid and row["split"] == split)
            for split in SPLITS
        }
        for cid in CONDITIONS
    }
    retransmitted_per_split = {
        split: sum(
            1 for row in rows
            if row["condition_id"] == "att_r300_a090"
            and row["retransmitted_90db"] == 1
            and row["split"] == split
        )
        for split in SPLITS
    }
    psnr_cross_check = {
        cid: {
            "measured_per_frame_psnr": round(raw_psnr[cid]["per_frame_psnr_mean"], 4),
            "measured_pooled_psnr": round(raw_psnr[cid]["pooled_psnr"], 4),
            "upstream_psnr": UPSTREAM_RAW_PSNR[cid],
            "delta_vs_upstream": round(
                raw_psnr[cid]["per_frame_psnr_mean"] - UPSTREAM_RAW_PSNR[cid], 4
            ),
            "pooled_minus_per_frame": round(
                raw_psnr[cid]["pooled_psnr"] - raw_psnr[cid]["per_frame_psnr_mean"], 4
            ),
            "frames": raw_psnr[cid]["frames"],
        }
        for cid in raw_psnr
    }

    # Merge with a previous audit so an incremental run (e.g. PSNR-only after a
    # convention fix) keeps the hashes and the cache bridge it did not redo.
    audit_path = out / "audit" / "dataset_audit.json"
    previous: dict = {}
    if audit_path.exists():
        try:
            previous = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            previous = {}
    hashes_section = (
        {"mode": args.hash, "files": len(hash_rows),
         "path": str(out / "audit" / "file_hashes.csv.gz"),
         "dump": hash_dump_info}
        if hash_rows else previous.get("hashes", {"mode": "none", "files": 0})
    )
    bridge_section = bridge if bridge is not None else previous.get("cache_bridge")
    if not psnr_cross_check:
        psnr_cross_check = previous.get("raw_psnr_cross_check", {})
        raw_psnr = previous.get("raw_psnr_per_scene", {})

    ok = (
        not errors
        and gt["problem_count"] == 0
        and gt["missing"] == 0
        and not metadata_problems
        and not missing_targets
        and len(rows) == len(CONDITIONS) * 270 * FRAMES
        and all(
            entry["bmp"] == entry["json"] == 270 * FRAMES for entry in per_condition.values()
        )
        and all(
            value["mismatches"] == 0
            for value in (bridge_section or {}).get("noisy", {}).values()
        )
        and (bridge_section is None or bridge_section.get("clean", {}).get("mismatches") == 0)
        and all(abs(value["delta_vs_upstream"]) < 0.05 for value in psnr_cross_check.values())
        and len(psnr_cross_check) == len(ATT_CONDITIONS)
    )
    audit = {
        "task": "docs/ATTENUATION_300KSPS_TRAINING_TEST_PLAN_20261213.md §2",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "status": "pass" if ok else "fail",
        "data_roots": {"gt": str(GT_ROOT), "newsample": str(ATT_ROOT),
                       "orig_rates": str(condition("orig_r100").image_root.parent)},
        "expected_image": {"width": WIDTH, "height": HEIGHT, "bit_depth": 8},
        "protocol": {"frames_per_scene": FRAMES, "scenes": 270,
                     "conditions": len(CONDITIONS), "gop_default": 10,
                     "neighbor_offsets": [-3, -2, -1, 1, 2, 3]},
        "splits": {name: {"scenes": list(members), "count": len(members)}
                   for name, members in SPLITS.items()},
        "scene_overlap": {
            "train_val": sorted(set(SPLITS["train"]) & set(SPLITS["val"])),
            "train_test": sorted(set(SPLITS["train"]) & set(SPLITS["test"])),
            "val_test": sorted(set(SPLITS["val"]) & set(SPLITS["test"])),
        },
        "per_condition": per_condition,
        "manifest_rows": len(rows),
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)[1],
                     "columns": fieldnames},
        "split_counts": split_counts,
        "gt": gt,
        "structure_errors": {"count": len(errors), "examples": errors[:50]},
        "metadata_problems": {"count": len(metadata_problems), "examples": metadata_problems[:10]},
        "retransmission": {
            **retransmission_info,
            "matched_frames": sum(1 for row in rows if row["retransmitted_90db"]),
            "missing_targets": missing_targets[:20],
            "missing_target_count": len(missing_targets),
            "per_split": retransmitted_per_split,
            "policy": "retransmitted frames stay in the main training set (flag recorded); "
                      "exclusion is a separate run, never a test-time choice",
        },
        "raw_psnr_cross_check": psnr_cross_check,
        "raw_psnr_convention": "upstream reports the mean of per-frame PSNR; pooled PSNR "
                               "(10log10(255^2/mean MSE)) is 0.19-0.53 dB lower on this data. "
                               "Only the like-for-like convention is compared (tolerance 0.05 dB).",
        "raw_psnr_per_scene": raw_psnr,
        "hashes": hashes_section,
        "cache_bridge": bridge_section,
    }
    (out / "audit" / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        "status": audit["status"],
        "manifest_rows": len(rows),
        "metadata_problem_count": len(metadata_problems),
        "gt_missing": gt["missing"],
        "structure_errors": len(errors),
        "retransmission_matched": audit["retransmission"]["matched_frames"],
        "retransmission_missing_targets": len(missing_targets),
        "bridge_clean_mismatch": (bridge_section or {}).get("clean", {}).get("mismatches"),
        "bridge_noisy_mismatch": {key: value["mismatches"]
                                  for key, value in (bridge_section or {}).get("noisy", {}).items()},
        "psnr": {cid: value.get("measured_per_frame_psnr")
                 for cid, value in psnr_cross_check.items()},
        "psnr_delta": {cid: value.get("delta_vs_upstream")
                       for cid, value in psnr_cross_check.items()},
        "hashes": hashes_section.get("mode"),
        "elapsed_seconds": audit["elapsed_seconds"],
        "out": str(out / "audit" / "dataset_audit.json"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
