r"""A6: references with *no* ground-truth-derived pixels (strict analog ablation).

Plan: docs/PAPER_FIGURE_EXPERIMENT_PLAN.md, task A6.

The shipped protocol is hybrid: the two digital-Key slots, and any neighbour slot
that lands on a Key position, are filled with the clean ground-truth frame.  This
script builds the deployable alternative: every one of the eight slots -- the six
analog neighbours and the two Key slots -- is the single-frame prior (SFP) of the
received frame at that time, warped onto the target by a Farneback flow estimated
from the *raw* received target.  No clean pixel enters the model.

Outputs: cache/analog_{rate}.npy  [27, 100, 8, 240, 320] uint8 + summary.json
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

from build_a1_alignment import farneback, psnr, warp_image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analog_data import FRAMES, HEIGHT, SPLITS, WIDTH, key_indices  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--split", default="test", choices=tuple(SPLITS))
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--offsets", default="-3,-2,-1,1,2,3")
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="paper_out/20261210/A6")
    args = parser.parse_args()

    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.offsets.split(",") if part.strip())
    scenes = [int(name) for name in SPLITS[args.split]]
    out = Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")
    started = time.perf_counter()
    stats = []

    for rate in rates:
        noisy = np.load(Path(args.cache_root) / f"noisy_{rate}.npy", mmap_mode="r")
        restored = np.load(Path(args.restored_root) / f"restored_{rate}.npy", mmap_mode="r")
        memory = np.lib.format.open_memmap(
            out / "cache" / f"analog_{rate}.npy", mode="w+", dtype=np.uint8,
            shape=(len(scenes), FRAMES, len(offsets) + 2, HEIGHT, WIDTH),
        )

        def process(scene_id: int) -> list[float]:
            local = scenes.index(scene_id)
            rows = []
            for frame in range(FRAMES):
                if frame % args.gop == 0:
                    continue
                target = np.asarray(noisy[scene_id, frame], dtype=np.float32)
                prev_key, next_key, _ = key_indices(frame, args.gop)
                positions = [int(min(max(frame + offset, 0), FRAMES - 1)) for offset in offsets]
                positions += [prev_key, next_key]
                target_clean = np.asarray(clean[scene_id, frame])
                for index, position in enumerate(positions):
                    source = np.asarray(restored[scene_id, position], dtype=np.float32)
                    flow = farneback(target, source, args.flow_scale)
                    warped, valid = warp_image(source, flow)
                    memory[local, frame, index] = warped
                    rows.append(psnr(warped, target_clean))
            return rows

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process, scene_id) for scene_id in scenes]
            values = [value for future in futures for value in future.result()]
        memory.flush()
        del memory
        stats.append({"rate": rate, "reference_psnr_mean": round(float(np.mean(values)), 4),
                      "references": len(values)})
        print(f"{rate} kSPS done in {time.perf_counter() - started:.0f}s", flush=True)

    summary = {
        "task": "A6 strict no-digital-reference ablation",
        "split": args.split, "gop": args.gop, "rates": list(rates), "offsets": list(offsets),
        "source": "all eight slots = restored[ref_frame] (SFP of the received frame)",
        "flow": "Farneback from the raw received target (deployable)",
        "per_rate": stats,
        "seconds": round(time.perf_counter() - started, 1),
        "notes": [
            "No clean/GT pixel is used as an input anywhere; the only GT use left is the "
            "loss/metric target, which is not an input.",
            "This is a fixed-weight out-of-distribution ablation, not a retrained pure-analog "
            "baseline (the plan says so explicitly).",
        ],
    }
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                            encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
