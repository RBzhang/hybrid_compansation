r"""First pass of the analog two-pass pipeline: run a single-frame teacher on
every received frame and cache the result.

    restored[scene, frame] = teacher(noisy[scene, frame])
    restored[scene, key frame] = clean[scene, key frame]   (Keys stay clean)

The cache feeds the second-pass fusion model as its single-frame prior and as
the source of the pre-aligned neighbour references.

Run:

    conda run -n kun python build_analog_restored_cache.py `
        --checkpoint runs\analog_nafnet_v1\best.pt --arch nafnet `
        --cache-root data\analog_cache --out data\analog_restored
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analog_data import FRAMES, HEIGHT, META_DIM, RATES, WIDTH, key_indices
from analog_models import build_analog_model, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arch", default="nafnet", choices=("nafnet", "v3"))
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--out", default="data/analog_restored")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--scenes", type=int, default=270, help="smoke test: only the first N scenes")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--keep-teacher", action="store_true",
                        help="never substitute clean Keys; the dataset applies the GOP at load time")
    parser.add_argument("--patch-keys", action="store_true",
                        help="recompute only the previously-clean Key frames (one cache for any GOP)")
    return parser.parse_args()


def meta_vector(rate: int, frame: int, gop: int) -> list[float]:
    prev_key, next_key, next_valid = key_indices(frame, gop)
    rate_norm = rate / float(max(RATES))
    one_hot = [1.0 if rate == item else 0.0 for item in RATES]
    return [
        1.0,
        float(next_valid),
        (frame - prev_key) / float(gop),
        (next_key - frame) / float(gop) if next_valid else 0.0,
        rate_norm,
        *one_hot,
        float(next_valid == 0),
        gop / 10.0,
    ]


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    cache_root = Path(args.cache_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_analog_model(args.arch, base=args.base).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"loaded {args.checkpoint} ({count_parameters(model)/1e6:.2f} M params)", flush=True)

    clean = np.load(cache_root / "clean.npy", mmap_mode="r")
    scenes = min(args.scenes, clean.shape[0])
    started = time.perf_counter()

    for rate in rates:
        noisy = np.load(cache_root / f"noisy_{rate}.npy", mmap_mode="r")
        if args.patch_keys:
            # Recompute only the frames a previous run kept clean, so one
            # restored cache can serve any GOP (the dataset itself substitutes
            # clean Keys for the current GOP).
            restored = np.lib.format.open_memmap(out / f"restored_{rate}.npy", mode="r+")
            frames = np.asarray([frame for frame in range(FRAMES) if frame % args.gop == 0])
        else:
            restored = np.lib.format.open_memmap(
                out / f"restored_{rate}.npy",
                mode="w+",
                dtype=np.uint8,
                shape=(clean.shape[0], FRAMES, HEIGHT, WIDTH),
            )
            frames = np.arange(FRAMES)
        for scene in range(scenes):
            for start in range(0, len(frames), args.batch_size):
                chunk = frames[start : start + args.batch_size]
                noisy_batch = torch.from_numpy(
                    np.ascontiguousarray(noisy[scene, chunk])
                ).float().div_(255.0).unsqueeze(1).to(device)
                meta = torch.tensor(
                    [meta_vector(rate, int(frame), args.gop) for frame in chunk],
                    dtype=torch.float32,
                    device=device,
                )
                with torch.no_grad(), torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
                ):
                    output = model(noisy_batch, meta=meta)
                prediction = (
                    output["restored"].float().clamp(0.0, 1.0).mul_(255.0).round().byte().cpu().numpy()[:, 0]
                )
                for offset, frame in enumerate(chunk):
                    frame = int(frame)
                    if args.patch_keys or args.keep_teacher:
                        restored[scene, frame] = prediction[offset]
                    else:
                        # Key frames are perfect references by construction.
                        restored[scene, frame] = (
                            clean[scene, frame] if frame % args.gop == 0 else prediction[offset]
                        )
            if (scene + 1) % 30 == 0 or scene + 1 == scenes:
                elapsed = time.perf_counter() - started
                print(f"{rate} kSPS  {scene+1}/{scenes} scenes  {elapsed:.1f}s", flush=True)
        restored.flush()
        del restored

    summary = {
        "checkpoint": str(args.checkpoint),
        "arch": args.arch,
        "gop": args.gop,
        "rates": list(rates),
        "scenes": scenes,
        "shape": [clean.shape[0], FRAMES, HEIGHT, WIDTH],
        "params_m": round(count_parameters(model) / 1e6, 3),
        "patch_keys": bool(args.patch_keys),
        "keep_teacher": bool(args.keep_teacher),
        "note": (
            "patched previously-clean Key frames with the teacher output"
            if args.patch_keys
            else "Key frames keep the clean ground-truth frame"
        ),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


