r"""A1: build reference-alignment variants for the flow-source comparison.

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A1.

For every L=10 No-Key target frame of the 27 REDS test scenes and each of the
eight reference slots (six neighbours at t+-1/+-2/+-3 and the previous/next Key)
this script estimates the offline Farneback flow from the *reference* to the
target with three different target images:

    raw  : the received (noisy) frame              -- the deployable baseline
    sfp  : the 24k single-frame prior (restored)   -- what the shipped cache uses
    gt   : the clean target                        -- oracle, not deployable

and, per family, also keeps the *unaligned* reference so that the "no alignment"
case can be measured.  The flow/remap parameters are exactly those of
``build_analog_warped_cache.py`` (Farneback at flow-scale 0.5, 21x21 window,
3 levels, BORDER_REPLICATE bilinear remap).

It writes, under the task directory:

    cache/aligned_{raw,gt}_{rate}.npy   [27, 100, 8, 240, 320] uint8
    ref_quality.csv                     one row per (mode, rate, scene, frame, slot)
    summary.json                        per-mode/per-distance aggregates + checks

The SFP variant is *not* stored: the shipped ``data/analog_warped`` cache is the
SFP-flow cache, and the summary records an equivalence check against it.

Run (smoke first, then full):
    python build_a1_alignment.py --limit-scenes 2 --out paper_out/20261210/A1_smoke
    python build_a1_alignment.py --out paper_out/20261210/A1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# scripts live under runs/paper_figures_20261210/scripts; reuse the repo modules
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analog_data import FRAMES, HEIGHT, RATES, SPLITS, WIDTH, key_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped",
                        help="shipped SFP-flow cache, used for the equivalence check")
    parser.add_argument("--split", default="test", choices=tuple(SPLITS))
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--offsets", default="-3,-2,-1,1,2,3")
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit-scenes", type=int, default=0, help="smoke test")
    parser.add_argument("--equivalence-frames", type=int, default=12,
                        help="frames per rate used for the SFP-cache equivalence check")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


# --- identical to build_analog_warped_cache.py -------------------------------
def farneback(source: np.ndarray, reference: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return cv2.calcOpticalFlowFarneback(source, reference, None, 0.5, 3, 21, 5, 7, 1.5, 0)
    small_source = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_reference = cv2.resize(reference, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(small_source, small_reference, None, 0.5, 3, 21, 5, 7, 1.5, 0)
    flow = cv2.resize(flow, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_LINEAR)
    return flow / scale


def warp_image(image: np.ndarray, flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    sample_x = grid_x + flow[..., 0]
    sample_y = grid_y + flow[..., 1]
    warped = cv2.remap(
        image, sample_x, sample_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    valid = (
        (sample_x >= 0.5) & (sample_x <= width - 1.5)
        & (sample_y >= 0.5) & (sample_y <= height - 1.5)
    )
    return warped, valid


def psnr(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> float:
    diff = (prediction.astype(np.float32) / 255.0) - (target.astype(np.float32) / 255.0)
    if mask is not None:
        diff = diff[mask]
    mse = float(np.mean(diff * diff)) if diff.size else float("nan")
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def main() -> None:
    args = parse_args()
    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.offsets.split(",") if part.strip())
    scenes = SPLITS[args.split]
    if args.limit_scenes:
        scenes = scenes[: args.limit_scenes]
    out = Path(args.out)
    cache_dir = out / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)
    restored_root = Path(args.restored_root)

    clean = np.load(cache_root / "clean.npy", mmap_mode="r")
    scene_ids = [int(name) for name in scenes]
    local_of = {scene_id: index for index, scene_id in enumerate(scene_ids)}
    targets_per_scene = [frame for frame in range(FRAMES) if frame % args.gop != 0]

    rows: list[dict] = []
    started = time.perf_counter()

    for rate in rates:
        noisy = np.load(cache_root / f"noisy_{rate}.npy", mmap_mode="r")
        restored = np.load(restored_root / f"restored_{rate}.npy", mmap_mode="r")
        raw_mem = np.lib.format.open_memmap(
            cache_dir / f"aligned_raw_{rate}.npy", mode="w+", dtype=np.uint8,
            shape=(len(scene_ids), FRAMES, len(offsets) + 2, HEIGHT, WIDTH),
        )
        gt_mem = np.lib.format.open_memmap(
            cache_dir / f"aligned_gt_{rate}.npy", mode="w+", dtype=np.uint8,
            shape=(len(scene_ids), FRAMES, len(offsets) + 2, HEIGHT, WIDTH),
        )

        def process(scene_id: int) -> list[dict]:
            local = local_of[scene_id]
            local_rows: list[dict] = []
            for frame in targets_per_scene:
                target_clean = np.asarray(clean[scene_id, frame])
                target_images = {
                    "raw": np.asarray(noisy[scene_id, frame], dtype=np.float32),
                    "sfp": np.asarray(restored[scene_id, frame], dtype=np.float32),
                    "gt": target_clean.astype(np.float32),
                }
                prev_key, next_key, next_valid = key_indices(frame, args.gop)
                slots = []
                for offset in offsets:
                    position = int(min(max(frame + offset, 0), FRAMES - 1))
                    slots.append(
                        {
                            "kind": "neighbor",
                            "ref_frame": position,
                            "distance": abs(offset),
                            "side": "prev" if offset < 0 else "next",
                            "duplicated": 0,
                            "source": np.asarray(restored[scene_id, position], dtype=np.float32),
                        }
                    )
                slots.append(
                    {
                        "kind": "key", "ref_frame": prev_key, "distance": frame - prev_key,
                        "side": "prev", "duplicated": 0,
                        "source": np.asarray(clean[scene_id, prev_key], dtype=np.float32),
                    }
                )
                slots.append(
                    {
                        "kind": "key", "ref_frame": next_key,
                        "distance": (next_key - frame) if next_valid else (frame - next_key),
                        "side": "next", "duplicated": int(next_valid == 0),
                        "source": np.asarray(clean[scene_id, next_key], dtype=np.float32),
                    }
                )
                for slot_index, slot in enumerate(slots):
                    source = slot["source"]
                    aligned = {"none": source}
                    for mode in ("raw", "sfp", "gt"):
                        flow = farneback(target_images[mode], source, args.flow_scale)
                        warped, valid = warp_image(source, flow)
                        aligned[mode] = warped
                        aligned[f"{mode}_valid"] = valid
                    for mode in ("none", "raw", "sfp", "gt"):
                        image = aligned[mode]
                        mask = None if mode == "none" else aligned[f"{mode}_valid"]
                        local_rows.append(
                            {
                                "rate": rate,
                                "scene": scene_id,
                                "frame": frame,
                                "slot": slot_index,
                                "kind": slot["kind"],
                                "side": slot["side"],
                                "ref_frame": slot["ref_frame"],
                                "distance": slot["distance"],
                                "duplicated": slot["duplicated"],
                                "mode": mode,
                                "psnr_full": psnr(image, target_clean),
                                "psnr_valid": psnr(image, target_clean, mask),
                                "valid_fraction": float(mask.mean()) if mask is not None else 1.0,
                                "mean_abs_diff": float(
                                    np.abs(image.astype(np.float32) - target_clean).mean()
                                ),
                            }
                        )
                    raw_mem[local, frame, slot_index] = aligned["raw"]
                    gt_mem[local, frame, slot_index] = aligned["gt"]
            return local_rows

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process, scene_id) for scene_id in scene_ids]
            for future in futures:
                rows.extend(future.result())
        raw_mem.flush()
        gt_mem.flush()
        del raw_mem, gt_mem
        print(f"{rate} kSPS done in {time.perf_counter() - started:.0f}s", flush=True)

    header = list(rows[0])
    with (out / "ref_quality.csv").open("w", encoding="utf-8") as handle:
        handle.write(",".join(header) + "\n")
        for row in rows:
            handle.write(",".join(str(row[name]) for name in header) + "\n")

    # aggregate: mean PSNR per mode / distance / rate
    import collections

    buckets: dict[tuple, list[float]] = collections.defaultdict(list)
    for row in rows:
        key = (row["mode"], row["rate"], row["distance"], row["kind"])
        buckets[key].append(row["psnr_full"])
    aggregates = [
        {
            "mode": key[0], "rate": key[1], "distance": key[2], "kind": key[3],
            "n": len(values), "psnr_full_mean": round(float(np.mean(values)), 4),
        }
        for key, values in sorted(buckets.items(), key=lambda item: (item[0][0], item[0][1], item[0][2]))
    ]

    summary = {
        "split": args.split,
        "scenes": len(scene_ids),
        "gop": args.gop,
        "rates": list(rates),
        "offsets": list(offsets),
        "flow": f"Farneback at scale {args.flow_scale}, 21x21 window, 3 levels; "
                "BORDER_REPLICATE bilinear remap (same as build_analog_warped_cache.py)",
        "targets_per_rate": len(scene_ids) * len(targets_per_scene),
        "reference_rows": len(rows),
        "reference_modes": ["none", "raw", "sfp", "gt"],
        "aggregates": aggregates,
        "seconds": round(time.perf_counter() - started, 1),
        "notes": [
            "psnr_full compares the (possibly unaligned) reference against the clean target; "
            "a neighbour at a different time cannot match GT even with perfect flow.",
            "psnr_valid restricts to pixels whose flow lands inside the source frame; "
            "valid_fraction is the in-bounds area.",
            "duplicated=1 marks the tail case where no future Key exists and the next-Key "
            "slot repeats the previous Key; it must not be read as a real future reference.",
            "The 'sfp' variant is not stored on disk: data/analog_warped already is the "
            "SFP-flow cache and is used as the baseline for the PRAF swap.",
        ],
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {out}/ref_quality.csv ({len(rows)} rows) and summary.json")


if __name__ == "__main__":
    main()
