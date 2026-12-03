r"""Build the pre-aligned reference cache for the analog dataset.

For every (rate, scene, frame) the offline Farneback flow is estimated from the
single-frame *restored* target to each reference, the reference is warped onto
the target, and the result is stored:

    warped_neighbors[rate][scene, frame, k] = warp(restored[frame + offset_k])
    warped_keys[rate][scene, frame, 0/1]    = warp(clean[prev/next Key])

Flow from the restored target (not from the noisy frame) is the recipe that
worked on the synthetic data: the teacher removes most of the link distortion,
so the low-frequency content used by Farneback is already close to the target.

Run:

    conda run -n kun python build_analog_warped_cache.py `
        --cache-root data\analog_cache --restored-root data\analog_restored `
        --out data\analog_warped --rates 100,200,300,400,500 --workers 4
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from analog_data import FRAMES, HEIGHT, RATES, WIDTH, key_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--out", default="data/analog_warped")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--offsets", default="-1,1")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--keys-only", action="store_true", help="only build the GOP-specific Key cache")
    parser.add_argument("--scenes", type=int, default=270, help="smoke test: only the first N scenes")
    return parser.parse_args()


def farneback(source: np.ndarray, reference: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return cv2.calcOpticalFlowFarneback(source, reference, None, 0.5, 3, 21, 5, 7, 1.5, 0)
    small_source = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_reference = cv2.resize(reference, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(small_source, small_reference, None, 0.5, 3, 21, 5, 7, 1.5, 0)
    flow = cv2.resize(flow, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_LINEAR)
    return flow / scale


def warp_image(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    height, width = image.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    return cv2.remap(
        image,
        grid_x + flow[..., 0],
        grid_y + flow[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def main() -> None:
    args = parse_args()
    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.offsets.split(",") if part.strip())
    cache_root = Path(args.cache_root)
    restored_root = Path(args.restored_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    clean = np.load(cache_root / "clean.npy", mmap_mode="r")
    scenes = min(args.scenes, clean.shape[0])
    started = time.perf_counter()

    for rate in rates:
        restored = np.load(restored_root / f"restored_{rate}.npy", mmap_mode="r")
        neighbors = None
        if not args.keys_only:
            neighbors = np.lib.format.open_memmap(
                out / f"warped_neighbors_{rate}_{len(offsets)}ref.npy",
                mode="w+",
                dtype=np.uint8,
                shape=(clean.shape[0], FRAMES, len(offsets), HEIGHT, WIDTH),
            )
        keys = np.lib.format.open_memmap(
            out / f"warped_keys_{rate}_gop{args.gop}.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(clean.shape[0], FRAMES, 2, HEIGHT, WIDTH),
        )

        def process(scene: int) -> None:
            for frame in range(FRAMES):
                target = np.asarray(restored[scene, frame], dtype=np.float32)
                if neighbors is not None:
                    for index, offset in enumerate(offsets):
                        position = int(min(max(frame + offset, 0), FRAMES - 1))
                        reference = np.asarray(restored[scene, position], dtype=np.float32)
                        flow = farneback(target, reference, args.flow_scale)
                        neighbors[scene, frame, index] = warp_image(reference, flow)
                prev_key, next_key, _ = key_indices(frame, args.gop)
                for index, key_index in enumerate((prev_key, next_key)):
                    reference = np.asarray(clean[scene, key_index], dtype=np.float32)
                    flow = farneback(target, reference, args.flow_scale)
                    keys[scene, frame, index] = warp_image(reference, flow)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process, scene) for scene in range(scenes)]
            done = 0
            for future in futures:
                future.result()
                done += 1
                if done % 10 == 0 or done == scenes:
                    elapsed = time.perf_counter() - started
                    print(
                        f"{rate} kSPS  {done}/{scenes} scenes  {elapsed:.1f}s",
                        flush=True,
                    )
        if neighbors is not None:
            neighbors.flush()
        keys.flush()
        del keys
        if neighbors is not None:
            del neighbors

    summary = {
        "cache_root": str(cache_root),
        "restored_root": str(restored_root),
        "rates": list(rates),
        "offsets": list(offsets),
        "gop": args.gop,
        "flow": f"Farneback at scale {args.flow_scale}, flow from the restored target",
        "shape_neighbors": [clean.shape[0], FRAMES, len(offsets), HEIGHT, WIDTH],
        "shape_keys": [clean.shape[0], FRAMES, 2, HEIGHT, WIDTH],
        "note": "Key references are clean GT frames warped with the same flow",
        "keys_only": bool(args.keys_only),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


