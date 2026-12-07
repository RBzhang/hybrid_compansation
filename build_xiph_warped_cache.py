r"""Build pre-aligned reference caches for the Xiph capture (flat layout).

For every (rate, position) the offline Farneback flow is estimated from the
single-frame restored target to each reference, the reference is warped onto the
target, and the result is stored:

    warped_neighbors[position, k] = warp(restored[position + offset_k])   (scene-clamped)
    warped_keys[position, 0/1]    = warp(clean[prev/next Key])            (scene-clamped)

Neighbour positions are clamped to the scene, so a cache entry never mixes two
sender videos.  A neighbour slot that lands on a Key of the current GOP is
replaced with that Key by the dataset at load time.

Farneback is CPU-bound and holds the GIL, so the workers are processes; each
worker opens its own memmap handles in the initializer.

    conda run -n kun python build_xiph_warped_cache.py `
        --restored-root data\xiph_restored --cache-root data\xiph_cache `
        --out data\xiph_warped --gop 5 --offsets -3,-2,-1,1,2,3 --workers 6
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from xiph_data import key_indices, load_split

HEIGHT, WIDTH = 240, 320

# per-worker state, filled by _initialise
_STATE: dict = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/xiph_cache")
    parser.add_argument("--restored-root", default="data/xiph_restored")
    parser.add_argument("--out", default="data/xiph_warped")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--offsets", default="-1,1")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--keys-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="smoke test: only the first N positions")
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
    grid_x, grid_y = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    return cv2.remap(
        image, grid_x + flow[..., 0], grid_y + flow[..., 1],
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )


def _initialise(clean_path: str, restored_path: str, neighbor_path: str | None, key_path: str,
                offsets: tuple[int, ...], gop: int, scale: float,
                scenes: list[dict], scene_of: np.ndarray, local_of: np.ndarray) -> None:
    _STATE.update({
        "clean": np.load(clean_path, mmap_mode="r"),
        "restored": np.load(restored_path, mmap_mode="r"),
        "neighbors": np.load(neighbor_path, mmap_mode="r+") if neighbor_path else None,
        "keys": np.load(key_path, mmap_mode="r+"),
        "offsets": offsets,
        "gop": gop,
        "scale": scale,
        "scenes": scenes,
        "scene_of": scene_of,
        "local_of": local_of,
    })


def _process(position: int) -> None:
    state = _STATE
    scene = state["scenes"][int(state["scene_of"][position])]
    frame, length, base = int(state["local_of"][position]), scene["length"], scene["offset"]
    target = np.asarray(state["restored"][position], dtype=np.float32)
    neighbors = state["neighbors"]
    if neighbors is not None:
        for index, offset in enumerate(state["offsets"]):
            reference_position = base + int(min(max(frame + offset, 0), length - 1))
            reference = np.asarray(state["restored"][reference_position], dtype=np.float32)
            neighbors[position, index] = warp_image(
                reference, farneback(target, reference, state["scale"])
            )
    prev_key, next_key, _ = key_indices(length, frame, state["gop"])
    for index, key_index in enumerate((prev_key, next_key)):
        reference = np.asarray(state["clean"][base + key_index], dtype=np.float32)
        state["keys"][position, index] = warp_image(
            reference, farneback(target, reference, state["scale"])
        )


def main() -> None:
    args = parse_args()
    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.offsets.split(",") if part.strip())
    cache_root = Path(args.cache_root)
    restored_root = Path(args.restored_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    payload = load_split(cache_root, "train")
    scenes = payload["scenes"]
    total = payload["frames"]
    scene_of = np.empty(total, dtype=np.int32)
    local_of = np.empty(total, dtype=np.int32)
    for scene_index, scene in enumerate(scenes):
        start, length = scene["offset"], scene["length"]
        scene_of[start:start + length] = scene_index
        local_of[start:start + length] = np.arange(length)

    clean_path = str(cache_root / "clean.npy")
    started = time.perf_counter()
    for rate in rates:
        restored_path = str(restored_root / f"restored_{rate}.npy")
        neighbor_path = None
        if not args.keys_only:
            neighbor_path = str(out / f"warped_neighbors_{rate}_{len(offsets)}ref.npy")
            np.lib.format.open_memmap(
                neighbor_path, mode="w+", dtype=np.uint8,
                shape=(total, len(offsets), HEIGHT, WIDTH),
            ).flush()
        key_path = str(out / f"warped_keys_{rate}_gop{args.gop}.npy")
        np.lib.format.open_memmap(
            key_path, mode="w+", dtype=np.uint8, shape=(total, 2, HEIGHT, WIDTH)
        ).flush()

        positions = range(total if args.limit <= 0 else min(args.limit, total))
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_initialise,
            initargs=(clean_path, restored_path, neighbor_path, key_path,
                      offsets, args.gop, args.flow_scale, scenes, scene_of, local_of),
        ) as pool:
            for done, _ in enumerate(pool.map(_process, positions, chunksize=64), 1):
                if done % 500 == 0 or done == total:
                    print(f"  {rate} kSPS  {done}/{total}  {time.perf_counter() - started:.0f}s", flush=True)
        print(f"{rate} kSPS done  {time.perf_counter() - started:.0f}s", flush=True)

    summary = {
        "cache_root": str(cache_root),
        "restored_root": str(restored_root),
        "rates": list(rates),
        "offsets": list(offsets),
        "gop": args.gop,
        "shape_neighbors": [total, len(offsets), HEIGHT, WIDTH],
        "shape_keys": [total, 2, HEIGHT, WIDTH],
        "flow": f"Farneback at scale {args.flow_scale}, flow from the restored target",
        "note": "neighbour positions are clamped to the scene; Key slots below the GOP are substituted at load time",
        "keys_only": bool(args.keys_only),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
