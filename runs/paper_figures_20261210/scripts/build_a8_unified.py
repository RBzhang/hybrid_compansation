r"""A8 (optional): unified degradation of the reference sources, then re-alignment.

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A8.

A4 perturbs the already-warped, independent reference slots.  A8 instead degrades
the *source* frames (the clean Key and the restored neighbour at their own time),
with one fixed-seed perturbation per (condition, rate, scene, frame, slot), and
then re-estimates the Farneback flow from the SFP target and warps.  Every slot
derived from the same source therefore shares the same perturbation, and the warp
sees the degraded content -- which is the difference from A4.

Conditions: 30 dB Gaussian noise, 20 dB Gaussian noise, 30% 8x8 block loss.

Run:
    python build_a8_unified.py --out <A8 dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_a1_alignment import farneback, psnr, warp_image  # noqa: E402
from analog_key_augment import block_drop, noise  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analog_data import FRAMES, HEIGHT, SPLITS, WIDTH, key_indices  # noqa: E402

CONDITIONS = {
    "noise30": ("noise", 30.0),
    "noise20": ("noise", 20.0),
    "drop30": ("drop", 0.3),
}


def seed_for(*parts) -> int:
    return zlib.crc32("|".join(str(part) for part in parts).encode("utf-8"))


def degrade(image: np.ndarray, kind: str, value: float, seed: int) -> np.ndarray:
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0).view(1, 1, 1, HEIGHT, WIDTH)
    generator = torch.Generator().manual_seed(int(seed))
    if kind == "noise":
        tensor = noise(tensor, float(value), generator)
    elif kind == "drop":
        tensor = block_drop(tensor, float(value), generator=generator)
    else:
        raise ValueError(kind)
    return (tensor.view(HEIGHT, WIDTH).numpy() * 255.0).round().clip(0, 255).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--split", default="test", choices=tuple(SPLITS))
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--offsets", default="-3,-2,-1,1,2,3")
    parser.add_argument("--conditions", default="noise30,noise20,drop30")
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="paper_out/20261210/A8")
    args = parser.parse_args()

    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.offsets.split(",") if part.strip())
    conditions = [part.strip() for part in args.conditions.split(",") if part.strip()]
    scenes = [int(name) for name in SPLITS[args.split]]
    out = Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")
    started = time.perf_counter()
    stats = []

    for condition in conditions:
        kind, value = CONDITIONS[condition]
        for rate in rates:
            noisy = np.load(Path(args.cache_root) / f"noisy_{rate}.npy", mmap_mode="r")
            restored = np.load(Path(args.restored_root) / f"restored_{rate}.npy", mmap_mode="r")
            memory = np.lib.format.open_memmap(
                out / "cache" / f"a8_{condition}_{rate}.npy", mode="w+", dtype=np.uint8,
                shape=(len(scenes), FRAMES, len(offsets) + 2, HEIGHT, WIDTH),
            )

            def process(scene_id: int) -> list[float]:
                local = scenes.index(scene_id)
                rows = []
                for frame in range(FRAMES):
                    if frame % args.gop == 0:
                        continue
                    target = np.asarray(restored[scene_id, frame], dtype=np.float32)
                    target_clean = np.asarray(clean[scene_id, frame])
                    prev_key, next_key, _ = key_indices(frame, args.gop)
                    slots = [
                        (int(min(max(frame + offset, 0), FRAMES - 1)), "neighbor")
                        for offset in offsets
                    ] + [(prev_key, "key"), (next_key, "key")]
                    for index, (position, _kind) in enumerate(slots):
                        if _kind == "key":
                            source = np.asarray(clean[scene_id, position], dtype=np.float32)
                        else:
                            source = np.asarray(restored[scene_id, position], dtype=np.float32)
                        source = degrade(
                            source, kind, value,
                            seed_for(condition, rate, scene_id, frame, index),
                        )
                        flow = farneback(target, source, args.flow_scale)
                        warped, _ = warp_image(source, flow)
                        memory[local, frame, index] = warped
                        rows.append(psnr(warped, target_clean))
                return rows

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(process, scene_id) for scene_id in scenes]
                values = [value for future in futures for value in future.result()]
            memory.flush()
            del memory
            stats.append({
                "condition": condition, "rate": rate,
                "reference_psnr_mean": round(float(np.mean(values)), 4),
                "references": len(values),
            })
            print(f"{condition} {rate} kSPS done in {time.perf_counter() - started:.0f}s",
                  flush=True)

    summary = {
        "task": "A8 unified source-reference degradation",
        "split": args.split, "gop": args.gop, "rates": list(rates), "offsets": list(offsets),
        "conditions": {name: {"kind": CONDITIONS[name][0], "value": CONDITIONS[name][1]}
                       for name in conditions},
        "seeding": "one zlib.crc32 seed per (condition, rate, scene, frame, slot)",
        "flow": "Farneback from the SFP target (shipped decision), after the source was degraded",
        "per_rate": stats,
        "seconds": round(time.perf_counter() - started, 1),
        "note": "Fixed-weight OOD ablation shared with A6; not a retrained robust baseline.",
    }
    (out / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
