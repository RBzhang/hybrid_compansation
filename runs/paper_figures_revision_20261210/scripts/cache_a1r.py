r"""A1-R: rebuild the pre-aligned reference cache with the *real* slot source map.

Round 1 took ``restored[position]`` for every neighbour slot.  The shipped dataset
(analog_data.py:220-241) instead substitutes the warped **clean digital Key** into
any neighbour slot that lands on the current GOP's prev/next Key.  Round 1
therefore changed both the reference content and the flow target at those slots,
which invalidates the -1.87 dB attribution.

This script mirrors the dataset exactly and stores, for every L=10 test target and
each of the eight slots, the aligned reference under three flow targets:

    sfp : flow from the 24k SFP target   (the shipped decision)
    raw : flow from the received frame   (deployable alternative)
    gt  : flow from the clean target     (oracle, not deployable)

The source array per slot is identical across the three variants; only the image
used to estimate the flow changes.  Sources are:
    digital  : clean[source_frame]                       (prev/next Key)
    analog   : teacher[source_frame]                     (teacher-only SFP cache)

Outputs:
    cache/aligned_{sfp,raw,gt}_{rate}.npy   [27, 100, 8, 240, 320] uint8
    source_map.csv                          one row per (rate, scene, frame, slot)
    summary.json                            counts, digital-hit stats, command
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures_20261210" / "scripts"))

from analog_data import FRAMES, HEIGHT, SPLITS, WIDTH, key_indices  # noqa: E402
from build_a1_alignment import farneback, psnr, warp_image  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--teacher-root", default="data/paper_figures_revision_20261210/teacher")
    parser.add_argument("--split", default="test")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--offsets", default="-3,-2,-1,1,2,3")
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="data/paper_figures_revision_20261210/a1r")
    args = parser.parse_args()

    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.offsets.split(",") if part.strip())
    scenes = [int(name) for name in SPLITS[args.split]]
    local_of = {scene: index for index, scene in enumerate(scenes)}
    targets = [frame for frame in range(FRAMES) if frame % args.gop != 0]
    out = Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")
    teacher_root = Path(args.teacher_root)
    rows: list[dict] = []
    digital_hits = 0
    started = time.perf_counter()

    for rate in rates:
        noisy = np.load(Path(args.cache_root) / f"noisy_{rate}.npy", mmap_mode="r")
        teacher = np.load(teacher_root / f"teacher_{rate}.npy", mmap_mode="r")
        mem = {
            mode: np.lib.format.open_memmap(
                out / "cache" / f"aligned_{mode}_{rate}.npy", mode="w+", dtype=np.uint8,
                shape=(len(scenes), FRAMES, len(offsets) + 2, HEIGHT, WIDTH),
            )
            for mode in ("sfp", "raw", "gt")
        }

        def process(scene: int) -> list[dict]:
            nonlocal digital_hits
            local = local_of[scene]
            local_rows: list[dict] = []
            for frame in targets:
                prev_key, next_key, next_valid = key_indices(frame, args.gop)
                target_images = {
                    "raw": np.asarray(noisy[scene, frame], dtype=np.float32),
                    "sfp": np.asarray(teacher[local, frame], dtype=np.float32),
                    "gt": np.asarray(clean[scene, frame], dtype=np.float32),
                }
                clean_target = np.asarray(clean[scene, frame])

                slots = []
                for slot_index, offset in enumerate(offsets):
                    position = int(min(max(frame + offset, 0), FRAMES - 1))
                    if position == prev_key or position == next_key:
                        slots.append({
                            "kind": "digital",
                            "source_frame": position,
                            "source": np.asarray(clean[scene, position], dtype=np.float32),
                            "duplicated": 0,
                        })
                        digital_hits += 1
                    else:
                        slots.append({
                            "kind": "analog",
                            "source_frame": position,
                            "source": np.asarray(teacher[local, position], dtype=np.float32),
                            "duplicated": 0,
                        })
                for key_slot, key_index in enumerate((prev_key, next_key)):
                    slots.append({
                        "kind": "digital",
                        "source_frame": key_index,
                        "source": np.asarray(clean[scene, key_index], dtype=np.float32),
                        "duplicated": int(key_slot == 1 and next_valid == 0),
                    })

                for slot_index, slot in enumerate(slots):
                    source = slot["source"]
                    for mode in ("sfp", "raw", "gt"):
                        flow = farneback(target_images[mode], source, args.flow_scale)
                        warped, valid = warp_image(source, flow)
                        mem[mode][local, frame, slot_index] = warped
                        if mode == "sfp":
                            local_rows.append({
                                "rate": rate, "scene": scene, "frame": frame,
                                "slot": slot_index, "kind": slot["kind"],
                                "source_frame": slot["source_frame"],
                                "distance": abs(frame - slot["source_frame"]),
                                "duplicated": slot["duplicated"],
                                "valid_fraction": round(float(valid.mean()), 6),
                                "psnr_vs_clean": round(psnr(warped, clean_target), 4),
                            })
            return local_rows

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process, scene) for scene in scenes]
            for future in futures:
                rows.extend(future.result())
        for mode in list(mem):
            mem[mode].flush()
            del mem[mode]
        print(f"{rate} kSPS done in {time.perf_counter() - started:.0f}s", flush=True)

    header = list(rows[0])
    with (out / "source_map.csv").open("w", encoding="utf-8") as handle:
        handle.write(",".join(header) + "\n")
        for row in rows:
            handle.write(",".join(str(row[name]) for name in header) + "\n")

    summary = {
        "task": "A1-R source-map cache",
        "split": args.split, "gop": args.gop, "scenes": len(scenes),
        "targets_per_rate": len(scenes) * len(targets),
        "total_targets": len(scenes) * len(targets) * len(rates),
        "offsets": list(offsets),
        "modes": ["sfp", "raw", "gt"],
        "source_rules": {
            "digital": "clean[source_frame] (prev/next Key, including Key-hit neighbour slots)",
            "analog": "teacher[source_frame] (teacher-only SFP cache)",
        },
        "digital_hit_neighbour_slots": digital_hits,
        "digital_hit_fraction_of_all_slots": round(
            digital_hits / (len(rows) / 1.0 * 1.0) if rows else 0.0, 6
        ),
        "quantisation": "uint8 after bilinear remap and round",
        "flow": f"Farneback scale {args.flow_scale}, 21x21/3-level, BORDER_REPLICATE",
        "seconds": round(time.perf_counter() - started, 1),
        "note": "Only the flow target changes across the three variants; sources are fixed.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("targets_per_rate", "digital_hit_neighbour_slots")}))
    print(f"wrote {out}/source_map.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
