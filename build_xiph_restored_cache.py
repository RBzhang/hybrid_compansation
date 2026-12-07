r"""First pass of the Xiph two-pass pipeline: cache the single-frame teacher output.

    restored[position] = teacher(noisy[position])

``position`` is the flat scene-major index from ``index.npz``.  With
``--keep-teacher`` (the recipe that worked on REDS) every frame stores the
teacher output; the dataset substitutes clean Keys for the current GOP at load
time, so one cache serves GOP 5/10/20.

    conda run -n kun python build_xiph_restored_cache.py `
        --checkpoint runs\xiph_nafnet_v1\best.pt --arch nafnet `
        --cache-root data\xiph_cache --out data\xiph_restored --gop 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analog_models import build_analog_model, count_parameters
from xiph_data import META_DIM, load_split

RATES = (100, 200, 300, 400, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--arch", default="nafnet", choices=("nafnet", "vanilla", "b0"))
    parser.add_argument("--cache-root", default="data/xiph_cache")
    parser.add_argument("--out", default="data/xiph_restored")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--gop", type=int, default=5)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fold", type=int, default=None,
                        help="only used to label the summary; all scenes are always generated")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    cache_root = Path(args.cache_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    payload = load_split(cache_root, "train")
    scenes = payload["scenes"]
    total = payload["frames"]
    scene_id = np.empty(total, dtype=np.int32)
    frame_id = np.empty(total, dtype=np.int32)
    for scene_index, scene in enumerate(scenes):
        start, length = scene["offset"], scene["length"]
        scene_id[start:start + length] = scene_index
        frame_id[start:start + length] = np.arange(length)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_analog_model(args.arch, base=args.base).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"loaded {args.checkpoint} ({count_parameters(model)/1e6:.2f} M params)", flush=True)

    started = time.perf_counter()
    for rate in rates:
        noisy = np.load(cache_root / f"noisy_{rate}.npy", mmap_mode="r")
        restored = np.lib.format.open_memmap(
            out / f"restored_{rate}.npy", mode="w+", dtype=np.uint8, shape=(total, 240, 320)
        )
        for start in range(0, total, args.batch_size):
            stop = min(start + args.batch_size, total)
            # metadata uses each frame's own local GOP distance
            meta = torch.zeros(stop - start, META_DIM, dtype=torch.float32, device=device)
            for row, position in enumerate(range(start, stop)):
                scene = scenes[int(scene_id[position])]
                frame = int(frame_id[position])
                prev_key = (frame // args.gop) * args.gop
                last_key = ((scene["length"] - 1) // args.gop) * args.gop
                next_key = min(((frame // args.gop) + 1) * args.gop, last_key)
                next_valid = 1 if next_key > frame else 0
                rate_norm = rate / 500.0
                meta[row] = torch.tensor(
                    [
                        1.0,
                        float(next_valid),
                        (frame - prev_key) / float(args.gop),
                        (next_key - frame) / float(args.gop) if next_valid else 0.0,
                        rate_norm,
                        *[1.0 if rate == item else 0.0 for item in RATES],
                        float(next_valid == 0),
                        args.gop / 10.0,
                    ],
                    device=device,
                )
            batch = torch.from_numpy(np.ascontiguousarray(noisy[start:stop])).float().div_(255.0)
            batch = batch.unsqueeze(1).to(device)
            with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                output = model(batch, meta=meta)
            prediction = (
                output["restored"].float().clamp(0.0, 1.0).mul_(255.0).round().byte().cpu().numpy()[:, 0]
            )
            restored[start:stop] = prediction
            if (start // args.batch_size) % 200 == 0:
                elapsed = time.perf_counter() - started
                print(f"  {rate} kSPS  {stop}/{total}  {elapsed:.0f}s", flush=True)
        restored.flush()
        del restored, noisy
        print(f"{rate} kSPS done  {time.perf_counter() - started:.0f}s", flush=True)

    summary = {
        "checkpoint": str(args.checkpoint),
        "arch": args.arch,
        "gop": args.gop,
        "rates": list(rates),
        "frames": total,
        "shape": [total, 240, 320],
        "params_m": round(count_parameters(model) / 1e6, 3),
        "note": "teacher-only cache: clean Keys are substituted by the dataset at load time",
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
