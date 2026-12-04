r"""Build quality-filtered Key caches for the burst models.

The clean Key is warped onto the target frame, but where the flow is unreliable
(occlusion / large motion) the warped Key contains wrong content.  This script
blends the Key with the single-frame prior using the forward-backward consistency
mask:

    key_filtered = mask * warped_key + (1 - mask) * prior

so unreliable Key regions fall back to the teacher's restoration instead of
injecting wrong pixels.  The result is stored under a new suffix so the raw Key
cache stays reproducible.

    conda run -n kun python build_analog_masked_keys.py --gop 10 `
        --cache-root data\analog_cache --restored-root data\analog_restored `
        --warped-root data\analog_warped
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from analog_data import FRAMES, HEIGHT, WIDTH

OUT_H, OUT_W = HEIGHT // 4, WIDTH // 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--restored-root", default="data/analog_restored")
    parser.add_argument("--warped-root", default="data/analog_warped")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--suffix", default="masked")
    parser.add_argument("--scenes", type=int, default=270)
    parser.add_argument("--workers", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rates = [int(part) for part in args.rates.split(",") if part.strip()]
    cache_root = Path(args.cache_root)
    warped_root = Path(args.warped_root)
    restored_root = Path(args.restored_root)
    clean = np.load(cache_root / "clean.npy", mmap_mode="r")
    scenes = min(args.scenes, clean.shape[0])
    started = time.perf_counter()

    for rate in rates:
        restored = np.load(restored_root / f"restored_{rate}.npy", mmap_mode="r")
        keys = np.load(warped_root / f"warped_keys_{rate}_gop{args.gop}.npy", mmap_mode="r")
        masks = np.load(warped_root / f"warped_keys_mask_{rate}_gop{args.gop}.npy", mmap_mode="r")
        out = np.lib.format.open_memmap(
            warped_root / f"warped_keys_{rate}_gop{args.gop}_{args.suffix}.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(scenes, FRAMES, 2, HEIGHT, WIDTH),
        )
        for scene in range(scenes):
            for frame in range(FRAMES):
                prior = np.asarray(restored[scene, frame], dtype=np.float32)
                for slot in range(2):
                    mask = cv2.resize(
                        np.asarray(masks[scene, frame, slot], dtype=np.float32) / 255.0,
                        (WIDTH, HEIGHT),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    reference = np.asarray(keys[scene, frame, slot], dtype=np.float32)
                    blended = mask * reference + (1.0 - mask) * prior
                    out[scene, frame, slot] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
            if (scene + 1) % 30 == 0 or scene + 1 == scenes:
                elapsed = time.perf_counter() - started
                print(f"{rate} kSPS {scene+1}/{scenes} scenes {elapsed:.1f}s", flush=True)
        out.flush()
        del out

    summary = {
        "rates": rates,
        "gop": args.gop,
        "suffix": args.suffix,
        "rule": "key_filtered = mask*warped_key + (1-mask)*prior",
        "mask": "Farneback forward-backward consistency (1/4 res, tau=1.0)",
        "seconds": round(time.perf_counter() - started, 1),
    }
    (warped_root / f"masked_keys_{args.gop}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
