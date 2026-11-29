r"""Pre-generate *motion-aligned* reference frames for the window models.

Why: on wireless the reference branch is limited by motion, not by reference
quality. Farneback flow estimated from the single-frame *restored* target to a
reference frame warps that reference onto the target well enough to raise the
warped-reference PSNR from 20 dB (unaligned) / 24.7 dB (flow from the noisy
target) to **26.5 dB** (restored target -> restored neighbour). Feeding those
aligned references to an existing window model already gained +0.64 dB on
wireless (28.920 -> 29.560).

This script computes, for every frame of every split:

    warped_neighbors[s, f, k] = warp(restored[s, f + offset_k], flow(restored[s,f], restored[s,f+offset_k]))
    warped_keys[s, f, 0/1]    = warp(clean[s, key_index],      flow(restored[s,f], clean[s, key_index]))

and stores them as uint8 memmaps (every frame follows the corrected GOP rule:
prev key = (f//gop)*gop, next key = min(ceil((f+1)/gop)*gop, last_key)).

The local sandbox forbids the named pipes used by ``multiprocessing``, so the
work is split over threads and the flow is estimated at half resolution (flow is
upscaled before the full-resolution warp). That keeps one core busy with OpenCV's
released GIL instead of failing to start a process pool.

Run:

    & $py .\build_warped_reference_cache.py `
        --data-root 'data/metaiot_received_dataset' --condition wireless `
        --cache 'data/array_cache_severe' `
        --restored-cache 'data/array_cache_restored_wireless' `
        --out 'data/array_cache_warped_wireless' --workers 4

Output is ~9.3 GB of uint8 memmaps (not in Git).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--restored-cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--offsets", default="-2,-1,1,2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--flow-scale", type=float, default=0.5, help="flow is estimated at this scale")
    parser.add_argument("--flow-model", default=None, help="learned FlowNet checkpoint; replaces Farneback")
    return parser.parse_args()


def build_with_flow_model(args: argparse.Namespace, out: Path, offsets: tuple[int, ...]) -> dict:
    """Use the learned FlowNet (GPU) instead of Farneback."""
    import torch

    from flow_models import FlowNet, upsample_flow, warp_with_flow

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FlowNet().to(device)
    checkpoint = torch.load(args.flow_model, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    clean = np.load(Path(args.cache) / "clean.npy", mmap_mode="r")
    restored = np.load(Path(args.restored_cache) / "restored.npy", mmap_mode="r")
    sequences, frames, height, width = clean.shape
    last_key = ((frames - 1) // args.gop) * args.gop
    neighbors = np.lib.format.open_memmap(
        out / "warped_neighbors.npy",
        mode="w+", dtype=np.uint8, shape=(sequences, frames, len(offsets), height, width),
    )
    keys = np.lib.format.open_memmap(
        out / "warped_keys.npy", mode="w+", dtype=np.uint8, shape=(sequences, frames, 2, height, width)
    )
    started = time.perf_counter()
    with torch.no_grad():
        for sequence in range(sequences):
            for frame in range(frames):
                target = np.asarray(restored[sequence, frame])
                positions = [int(min(max(frame + offset, 0), frames - 1)) for offset in offsets]
                prev_key = (frame // args.gop) * args.gop
                next_key = min(((frame + args.gop - 1) // args.gop) * args.gop, last_key)
                references = [np.asarray(restored[sequence, position]) for position in positions]
                references += [np.asarray(clean[sequence, prev_key]), np.asarray(clean[sequence, next_key])]
                target_tensor = torch.from_numpy(np.stack([target] * len(references))).float().div_(255.0).unsqueeze(1).to(device)
                reference_tensor = torch.from_numpy(np.stack(references)).float().div_(255.0).unsqueeze(1).to(device)
                flow = upsample_flow(model(target_tensor, reference_tensor)["flow2"].float(), (height, width))
                warped = warp_with_flow(reference_tensor, flow)
                frames_uint8 = (warped.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()[:, 0]
                neighbors[sequence, frame] = frames_uint8[: len(offsets)]
                keys[sequence, frame] = frames_uint8[len(offsets):]
            if (sequence + 1) % 10 == 0 or sequence + 1 == sequences:
                print(f"{sequence + 1}/{sequences} sequences  {time.perf_counter() - started:.1f}s", flush=True)
    neighbors.flush()
    keys.flush()
    return {
        "flow_model": str(args.flow_model),
        "seconds": round(time.perf_counter() - started, 1),
        "note": "flow predicted by the learned FlowNet from (restored target, reference)",
    }


def farneback(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(source, reference, None, 0.5, 3, 21, 5, 7, 1.5, 0)


def warp_image(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    height, width = image.shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return cv2.remap(
        image,
        grid_x + flow[..., 0],
        grid_y + flow[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def aligned_warp(target: np.ndarray, reference: np.ndarray, flow_scale: float) -> np.ndarray:
    """Warp ``reference`` onto ``target`` using flow estimated at ``flow_scale``."""
    if flow_scale >= 0.999:
        return warp_image(reference, farneback(target, reference))
    small_target = cv2.resize(target, None, fx=flow_scale, fy=flow_scale, interpolation=cv2.INTER_AREA)
    small_reference = cv2.resize(reference, None, fx=flow_scale, fy=flow_scale, interpolation=cv2.INTER_AREA)
    flow_small = farneback(small_target, small_reference)
    flow = cv2.resize(flow_small, (target.shape[1], target.shape[0]), interpolation=cv2.INTER_LINEAR)
    flow /= flow_scale
    return warp_image(reference, flow)


class CacheBuilder:
    def __init__(self, args: argparse.Namespace):
        self.offsets = tuple(int(value) for value in args.offsets.split(",") if value.strip())
        self.gop = args.gop
        self.flow_scale = args.flow_scale
        self.clean = np.load(Path(args.cache) / "clean.npy", mmap_mode="r")
        self.restored = np.load(Path(args.restored_cache) / "restored.npy", mmap_mode="r")
        self.neighbors = None
        self.keys = None

    def process_sequence(self, sequence: int) -> None:
        frames = self.clean.shape[1]
        height, width = self.clean.shape[2], self.clean.shape[3]
        last_key = ((frames - 1) // self.gop) * self.gop
        for frame in range(frames):
            target = np.asarray(self.restored[sequence, frame])
            for index, offset in enumerate(self.offsets):
                position = int(min(max(frame + offset, 0), frames - 1))
                reference = np.asarray(self.restored[sequence, position])
                self.neighbors[sequence, frame, index] = aligned_warp(target, reference, self.flow_scale)
            prev_key = (frame // self.gop) * self.gop
            next_key = min(((frame + self.gop - 1) // self.gop) * self.gop, last_key)
            for index, key_index in enumerate((prev_key, next_key)):
                reference = np.asarray(self.clean[sequence, key_index])
                self.keys[sequence, frame, index] = aligned_warp(target, reference, self.flow_scale)


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    builder = CacheBuilder(args)
    clean = builder.clean
    sequences, frames, height, width = clean.shape
    offsets = builder.offsets
    extra: dict = {}
    if args.flow_model:
        extra = build_with_flow_model(args, out, offsets)
    else:
        builder.neighbors = np.lib.format.open_memmap(
            out / "warped_neighbors.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(sequences, frames, len(offsets), height, width),
        )
        builder.keys = np.lib.format.open_memmap(
            out / "warped_keys.npy", mode="w+", dtype=np.uint8, shape=(sequences, frames, 2, height, width)
        )

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(builder.process_sequence, sequence) for sequence in range(sequences)]
            done = 0
            for future in futures:
                future.result()
                done += 1
                if done % 10 == 0 or done == sequences:
                    elapsed = time.perf_counter() - started
                    rate = done / max(elapsed, 1e-6)
                    print(f"{done}/{sequences} sequences  {elapsed:.1f}s  ({rate:.1f} seq/s)", flush=True)

        builder.neighbors.flush()
        builder.keys.flush()
    summary = {
        "condition": args.condition,
        "cache": str(args.cache),
        "restored_cache": str(args.restored_cache),
        "gop": args.gop,
        "offsets": list(offsets),
        "offset_order": "warps the reference at frame+offset onto the target frame",
        "key_order": ["prev_key", "next_key"],
        "shape_neighbors": [sequences, frames, len(offsets), height, width],
        "shape_keys": [sequences, frames, 2, height, width],
        "dtype": "uint8",
        "flow": (
            f"learned FlowNet {args.flow_model}" if args.flow_model
            else f"Farneback at scale {args.flow_scale}, upscaled before the full-resolution warp"
        ),
        "note": "flow estimated from the single-frame restored target; Key references are clean frames",
        **extra,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
