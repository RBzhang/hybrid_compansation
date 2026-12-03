r"""Build forward-backward consistency (occlusion) masks for the analog references.

For every reference the flow is estimated in both directions:

    f: restored target -> reference        (used to warp the reference)
    b: reference -> restored target
    consistency(x) = |f(x) + warp(b, f)(x)|

and ``mask = exp(-consistency / tau)`` is stored at 1/4 resolution (the gate
resolution). Occluded or unreliable regions get a small mask, so the fusion gate
can down-weight them instead of trusting a wrong warp.

Outputs (per rate):
    warped_neighbors_mask_<rate>_4ref.npy   [270,100,4,60,80] uint8
    warped_keys_mask_<rate>_gop<G>.npy      [270,100,2,60,80] uint8   for G in 5,10,20

Run:
    conda run -n kun python build_analog_occlusion_cache.py `
        --cache-root data\analog_cache --restored-root data\analog_restored `
        --out data\analog_warped --workers 8 --flow-scale 0.3
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from analog_data import FRAMES, HEIGHT, WIDTH, key_indices

OUT_H, OUT_W = HEIGHT // 4, WIDTH // 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--out", default="data/analog_warped")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--offsets", default="-2,-1,1,2")
    parser.add_argument("--gops", default="5,10,20")
    parser.add_argument("--flow-scale", type=float, default=0.3)
    parser.add_argument("--tau", type=float, default=1.0, help="consistency scale in pixels")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scenes", type=int, default=270)
    return parser.parse_args()


def farneback(source: np.ndarray, reference: np.ndarray, scale: float) -> np.ndarray:
    small_source = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_reference = cv2.resize(reference, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(
        small_source, small_reference, None, 0.5, 3, 21, 5, 7, 1.5, 0
    )
    flow = cv2.resize(flow, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_LINEAR)
    return flow / scale


def warp_flow(flow: np.ndarray, sampling_flow: np.ndarray) -> np.ndarray:
    height, width = flow.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    return cv2.remap(
        flow,
        grid_x + sampling_flow[..., 0],
        grid_y + sampling_flow[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def consistency_mask(target: np.ndarray, reference: np.ndarray, scale: float, tau: float) -> np.ndarray:
    forward = farneback(target, reference, scale)
    backward = farneback(reference, target, scale)
    backward_warped = warp_flow(backward, forward)
    error = np.linalg.norm(forward + backward_warped, axis=-1)
    mask = np.exp(-error / tau)
    mask = cv2.resize(mask, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    return np.clip(mask * 255.0, 0, 255).astype(np.uint8)


def main() -> None:
    args = parse_args()
    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.offsets.split(",") if part.strip())
    gops = tuple(int(part) for part in args.gops.split(",") if part.strip())
    cache_root = Path(args.cache_root)
    restored_root = Path(args.restored_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    clean = np.load(cache_root / "clean.npy", mmap_mode="r")
    scenes = min(args.scenes, clean.shape[0])
    started = time.perf_counter()

    for rate in rates:
        restored = np.load(restored_root / f"restored_{rate}.npy", mmap_mode="r")
        neighbors = np.lib.format.open_memmap(
            out / f"warped_neighbors_mask_{rate}_{len(offsets)}ref.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(clean.shape[0], FRAMES, len(offsets), OUT_H, OUT_W),
        )
        keys = {}
        for gop in gops:
            keys[gop] = np.lib.format.open_memmap(
                out / f"warped_keys_mask_{rate}_gop{gop}.npy",
                mode="w+",
                dtype=np.uint8,
                shape=(clean.shape[0], FRAMES, 2, OUT_H, OUT_W),
            )
        gop_keys = {gop: [key_indices(frame, gop)[:2] for frame in range(FRAMES)] for gop in gops}

        def process(scene: int) -> None:
            for frame in range(FRAMES):
                target = np.asarray(restored[scene, frame], dtype=np.float32)
                for index, offset in enumerate(offsets):
                    position = int(min(max(frame + offset, 0), FRAMES - 1))
                    reference = np.asarray(restored[scene, position], dtype=np.float32)
                    neighbors[scene, frame, index] = consistency_mask(
                        target, reference, args.flow_scale, args.tau
                    )
                for gop in gops:
                    prev_key, next_key = gop_keys[gop][frame]
                    for index, key_index in enumerate((prev_key, next_key)):
                        reference = np.asarray(clean[scene, key_index], dtype=np.float32)
                        keys[gop][scene, frame, index] = consistency_mask(
                            target, reference, args.flow_scale, args.tau
                        )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process, scene) for scene in range(scenes)]
            done = 0
            for future in futures:
                future.result()
                done += 1
                if done % 10 == 0 or done == scenes:
                    elapsed = time.perf_counter() - started
                    print(f"{rate} kSPS  {done}/{scenes} scenes  {elapsed:.1f}s", flush=True)
        neighbors.flush()
        for array in keys.values():
            array.flush()
        del neighbors, keys

    summary = {
        "rates": list(rates),
        "offsets": list(offsets),
        "gops": list(gops),
        "shape_neighbors": [clean.shape[0], FRAMES, len(offsets), OUT_H, OUT_W],
        "shape_keys": [clean.shape[0], FRAMES, 2, OUT_H, OUT_W],
        "flow": f"Farneback at scale {args.flow_scale}, forward+backward consistency",
        "tau_pixels": args.tau,
        "note": "mask = exp(-|f + warp(b, f)| / tau), stored at 1/4 resolution as uint8",
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "occlusion_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
