r"""Revision A1-R/A6-R/A8-R prerequisite: a teacher-only SFP cache for the test split.

The shipped ``data/analog_restored`` was built WITHOUT ``--keep-teacher``, so its
Key frames hold the clean ground truth (see build_analog_restored_cache.py).  Any
experiment that must not see GT at a reference time needs a cache where *every*
frame, Key positions included, is the 24k SFP model's output.

Only the 27 test scenes are materialised (all previous experiments are test-only),
shape ``(27, 100, 240, 320)`` per rate, indexed by ``scene - 243``.

Output: <out>/teacher_<rate>.npy + summary.json (with the generation command).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analog_data import FRAMES, HEIGHT, META_DIM, RATES, SPLITS, WIDTH
from analog_models import build_analog_model


def meta_vector(rate: int, frame: int) -> list[float]:
    rate_norm = rate / float(max(RATES))
    one_hot = [1.0 if rate == item else 0.0 for item in RATES]
    # gop only enters as gop/10 and key distances; the SFP does not use keys, but
    # the shipped cache was generated with gop=5, so keep that for consistency.
    gop = 5
    prev_key = (frame // gop) * gop
    last_key = ((FRAMES - 1) // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    next_valid = 1 if next_key > frame else 0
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/analog_nafnet_24k_fft_v1/best.pt")
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--split", default="test")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", default="data/paper_figures_revision_20261210/teacher")
    parser.add_argument("--device", default="cuda")
    return_parser = parser.parse_args()
    args = return_parser

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = [int(name) for name in SPLITS[args.split]]
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_analog_model("nafnet", base=args.base).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    started = time.perf_counter()
    for rate in rates:
        noisy = np.load(Path(args.cache_root) / f"noisy_{rate}.npy", mmap_mode="r")
        memory = np.lib.format.open_memmap(
            out / f"teacher_{rate}.npy", mode="w+", dtype=np.uint8,
            shape=(len(scenes), FRAMES, HEIGHT, WIDTH),
        )
        for local, scene in enumerate(scenes):
            for start in range(0, FRAMES, args.batch_size):
                chunk = list(range(start, min(start + args.batch_size, FRAMES)))
                batch = torch.from_numpy(
                    np.ascontiguousarray(noisy[scene, chunk])
                ).float().div_(255.0).unsqueeze(1).to(device)
                meta = torch.tensor([meta_vector(rate, frame) for frame in chunk],
                                    dtype=torch.float32, device=device)
                with torch.no_grad(), torch.autocast(device_type=device.type,
                                                     dtype=torch.float16,
                                                     enabled=device.type == "cuda"):
                    prediction = model(batch, meta=meta)["restored"].float().clamp(0, 1)
                memory[local, chunk] = (
                    prediction.mul_(255.0).round().byte().cpu().numpy()[:, 0]
                )
        memory.flush()
        del memory
        print(f"{rate} kSPS done in {time.perf_counter() - started:.0f}s", flush=True)

    summary = {
        "purpose": "teacher-only SFP cache for the revision tasks (no GT at any frame)",
        "checkpoint": args.checkpoint,
        "checkpoint_note": "24k + spectral-loss single-frame prior (SFP)",
        "split": args.split,
        "scenes": scenes,
        "shape": [len(scenes), FRAMES, HEIGHT, WIDTH],
        "rates": list(rates),
        "gop_in_meta": 5,
        "quantisation": "uint8, round(x*255) after clamp[0,1]",
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(summary, indent=2)[:400])


if __name__ == "__main__":
    main()
