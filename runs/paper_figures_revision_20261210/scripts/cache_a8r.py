r"""A8-R: source-consistent degradation of the digital references.

Round 1 seeded the perturbation with (condition, rate, scene, target frame, slot),
so one source frame received a different perturbation at every target that used it.
This builder keys the seed on the source identity only:

    seed = crc32(condition | rate | scene | source_frame)

and never on the target frame or the slot, so a Key used by many targets (and by
the neighbour slot that lands on it) is degraded exactly once and reused.

Primary scope: only the digital-reference sources are degraded; the analog
neighbours keep their shipped content.  Two flow variants isolate the alignment
path:

    clean_flow : flow from the SFP target to the **clean** Key, then warp the
                 degraded Key (diagnostic: content degraded, flow not)
    deg_flow   : flow from the SFP target to the **degraded** Key, then warp it
                 (deployable: the flow also sees the degraded content)

Outputs: cache/{condition}_{variant}_{rate}.npy [27,100,2,240,320] uint8 for the
two Key slots (the Key-hit neighbour slots are copies of these by construction)
plus source_audit.json and summary.json.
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
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures_20261210" / "scripts"))

from analog_data import FRAMES, HEIGHT, SPLITS, WIDTH, key_indices  # noqa: E402
from analog_key_augment import block_drop, noise  # noqa: E402
from build_a1_alignment import farneback, warp_image  # noqa: E402

CONDITIONS = {"noise30": ("noise", 30.0), "noise20": ("noise", 20.0), "drop30": ("drop", 0.30)}
VARIANTS = ("clean_flow", "deg_flow")


def seed_for(condition: str, rate: int, scene: int, source_frame: int) -> int:
    return zlib.crc32(f"{condition}|{rate}|{scene}|{source_frame}".encode())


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
    parser.add_argument("--teacher-root", default="rev_work/cache/teacher")
    parser.add_argument("--split", default="test")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--conditions", default="noise30,noise20,drop30")
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="rev_work/cache/a8")
    args = parser.parse_args()

    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    conditions = [part.strip() for part in args.conditions.split(",") if part.strip()]
    scenes = [int(name) for name in SPLITS[args.split]]
    local_of = {scene: index for index, scene in enumerate(scenes)}
    targets = [frame for frame in range(FRAMES) if frame % args.gop != 0]
    out = Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")
    started = time.perf_counter()
    audit = {"seeding": "crc32(condition|rate|scene|source_frame); no target, no slot",
             "per_condition": {}}

    for condition in conditions:
        kind, value = CONDITIONS[condition]
        for rate in rates:
            teacher = np.load(Path(args.teacher_root) / f"teacher_{rate}.npy", mmap_mode="r")
            mem = {
                variant: np.lib.format.open_memmap(
                    out / "cache" / f"{condition}_{variant}_{rate}.npy", mode="w+",
                    dtype=np.uint8,
                    shape=(len(scenes), FRAMES, 2, HEIGHT, WIDTH),
                )
                for variant in VARIANTS
            }
            reuse_counter: dict[tuple[int, int], int] = {}

            def process(scene: int) -> None:
                local = local_of[scene]
                degraded_cache: dict[int, np.ndarray] = {}
                for frame in targets:
                    prev_key, next_key, _ = key_indices(frame, args.gop)
                    target = np.asarray(teacher[local, frame], dtype=np.float32)
                    for key_slot, source_frame in enumerate((prev_key, next_key)):
                        if source_frame not in degraded_cache:
                            source = np.asarray(clean[scene, source_frame], dtype=np.float32)
                            degraded_cache[source_frame] = degrade(
                                source, kind, value,
                                seed_for(condition, rate, scene, source_frame),
                            )
                        degraded = degraded_cache[source_frame]
                        flow_clean = farneback(
                            target, np.asarray(clean[scene, source_frame], dtype=np.float32),
                            args.flow_scale,
                        )
                        warped_clean, valid = warp_image(degraded, flow_clean)
                        flow_deg = farneback(target, degraded, args.flow_scale)
                        warped_deg, valid_deg = warp_image(degraded, flow_deg)
                        mem["clean_flow"][local, frame, key_slot] = warped_clean
                        mem["deg_flow"][local, frame, key_slot] = warped_deg
                        key = (scene, source_frame)
                        reuse_counter[key] = reuse_counter.get(key, 0) + 1
                return None

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(process, scenes))
            for variant in list(mem):
                mem[variant].flush()
                del mem[variant]
            reused = [count for count in reuse_counter.values() if count > 1]
            audit["per_condition"][f"{condition}@{rate}"] = {
                "unique_sources": len(reuse_counter),
                "source_reuse_max": max(reuse_counter.values()) if reuse_counter else 0,
                "sources_reused_more_than_once": len(reused),
            }
            print(f"{condition} {rate} kSPS done in {time.perf_counter() - started:.0f}s",
                  flush=True)

    summary = {
        "task": "A8-R source-consistent degradation",
        "scope": "only the two digital-Key sources are degraded; analog neighbours keep "
                 "their shipped content; Key-hit neighbour slots copy the same degraded Key",
        "conditions": {name: {"kind": CONDITIONS[name][0], "value": CONDITIONS[name][1]}
                       for name in conditions},
        "variants": {
            "clean_flow": "flow computed on the clean Key, degraded Key warped (diagnostic)",
            "deg_flow": "flow computed on the degraded Key (deployable)",
        },
        "seed": audit["seeding"],
        "split": args.split, "gop": args.gop,
        "targets_per_rate": len(scenes) * len(targets),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "source_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(audit["per_condition"], indent=2)[:500])


if __name__ == "__main__":
    main()
