r"""A6-R: GT-free reference variants at L=5 with the flow target held fixed.

The shipped ``data/analog_restored`` was audited to be teacher-only (a recomputed
24k SFP cache matches it bit-for-bit), so no GT leak exists there -- but the round-1
A6 ablation still changed *two* things at once: the reference content and the flow
target (it used the raw-target flow).  This builder produces the corrected set:

    a6/cache/sfp_{rate}.npy   all eight slots = teacher[source_frame], warped with the
                              shipped SFP-target flow
    a6/cache/raw_{rate}.npy   same sources, raw-target flow (old-A6 comparison only)

Both caches are built from the *actual dataset source map* (digital Keys and the
neighbour slots that land on them use the Key frame; other neighbours use the
teacher frame at their own time).  The only difference from the shipped cache is
the source content at digital slots: teacher output instead of the clean Key.

Outputs: cache/{sfp,raw}_{rate}.npy [27,100,8,240,320] uint8 + summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "paper_figures_20261210" / "scripts"))

from analog_data import FRAMES, HEIGHT, SPLITS, WIDTH, key_indices  # noqa: E402
from build_a1_alignment import farneback, warp_image  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--teacher-root", default="rev_work/cache/teacher")
    parser.add_argument("--split", default="test")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--offsets", default="-3,-2,-1,1,2,3")
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="rev_work/cache/a6")
    args = parser.parse_args()

    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.offsets.split(",") if part.strip())
    scenes = [int(name) for name in SPLITS[args.split]]
    local_of = {scene: index for index, scene in enumerate(scenes)}
    targets = [frame for frame in range(FRAMES) if frame % args.gop != 0]
    out = Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")
    started = time.perf_counter()

    for rate in rates:
        noisy = np.load(Path(args.cache_root) / f"noisy_{rate}.npy", mmap_mode="r")
        teacher = np.load(Path(args.teacher_root) / f"teacher_{rate}.npy", mmap_mode="r")
        mem = {
            mode: np.lib.format.open_memmap(
                out / "cache" / f"{mode}_{rate}.npy", mode="w+", dtype=np.uint8,
                shape=(len(scenes), FRAMES, len(offsets) + 2, HEIGHT, WIDTH),
            )
            for mode in ("sfp", "raw")
        }

        def process(scene: int) -> None:
            local = local_of[scene]
            for frame in targets:
                prev_key, next_key, _ = key_indices(frame, args.gop)
                key_slots = {prev_key: 0, next_key: 1}
                sources = []
                for offset in offsets:
                    position = int(min(max(frame + offset, 0), FRAMES - 1))
                    sources.append(np.asarray(teacher[local, position], dtype=np.float32))
                sources.append(np.asarray(teacher[local, prev_key], dtype=np.float32))
                sources.append(np.asarray(teacher[local, next_key], dtype=np.float32))
                targets_img = {
                    "sfp": np.asarray(teacher[local, frame], dtype=np.float32),
                    "raw": np.asarray(noisy[scene, frame], dtype=np.float32),
                }
                for slot, source in enumerate(sources):
                    for mode in ("sfp", "raw"):
                        flow = farneback(targets_img[mode], source, args.flow_scale)
                        warped, _ = warp_image(source, flow)
                        mem[mode][local, frame, slot] = warped
            return None

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(process, scenes))
        for mode in list(mem):
            mem[mode].flush()
            del mem[mode]
        print(f"{rate} kSPS done in {time.perf_counter() - started:.0f}s", flush=True)

    summary = {
        "task": "A6-R GT-free reference caches",
        "split": args.split, "gop": args.gop, "scenes": len(scenes),
        "targets_per_rate": len(scenes) * len(targets),
        "ours": "all eight slots = teacher[source_frame]; digital slots use the teacher "
                "output of the Key frame, never the clean frame",
        "modes": {"sfp": "flow from the SFP target (shipped decision)",
                  "raw": "flow from the raw target (old-A6 comparison only)"},
        "audit_note": "a recomputed teacher cache matched data/analog_restored bit-for-bit "
                      "on sampled frames, so the shipped cache is teacher-only",
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(summary)[:300])


if __name__ == "__main__":
    main()
