r"""A-S1 prerequisite: per-frame MSE/SSIM for the two L-independent baselines.

Pure Analog  = the received frame at every time (Raw).
Analog + SFP = the teacher-only single-frame prior at every time.
Ideal Digital (GT) is exact by definition, so it needs no computation.

The teacher cache is ``data/paper_figures_revision_20261210/teacher/teacher_<rate>.npy``
(27 test scenes x 100 frames, audited in the A6 evidence archive to be GT-free).

Metrics use the same implementation as every earlier dump: MSE on [0,1] after
x/255, SSIM from losses.ssim_per_sample, so ``mse == (rmse_255/255)**2``.

Output: data/full_metrics_<rate>.npz with arrays [27, 100] for raw/sfp.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from analog_data import FRAMES, SPLITS  # noqa: E402
from losses import ssim_per_sample  # noqa: E402

RATES = (100, 200, 300, 400, 500)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/analog_cache")
    parser.add_argument("--teacher", default="data/paper_figures_revision_20261210/teacher")
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", default="runs/system_baselines_20261211/data")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scenes = [int(name) for name in SPLITS[args.split]]
    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")
    started = time.perf_counter()

    for rate in RATES:
        noisy = np.load(Path(args.cache_root) / f"noisy_{rate}.npy", mmap_mode="r")
        teacher = np.load(Path(args.teacher) / f"teacher_{rate}.npy", mmap_mode="r")
        mse_raw = np.zeros((len(scenes), FRAMES), dtype=np.float64)
        ssim_raw = np.zeros((len(scenes), FRAMES), dtype=np.float64)
        mse_sfp = np.zeros((len(scenes), FRAMES), dtype=np.float64)
        ssim_sfp = np.zeros((len(scenes), FRAMES), dtype=np.float64)
        for local, scene in enumerate(scenes):
            for start in range(0, FRAMES, args.batch):
                chunk = list(range(start, min(start + args.batch, FRAMES)))
                target = torch.stack([
                    torch.from_numpy(np.array(clean[scene, frame])).float().div_(255.0)
                    for frame in chunk
                ]).unsqueeze(1).to(device)
                for name, source, mse_out, ssim_out in (
                    ("raw", noisy, mse_raw, ssim_raw),
                    ("sfp", teacher, mse_sfp, ssim_sfp),
                ):
                    if name == "raw":
                        pred = torch.stack([
                            torch.from_numpy(np.array(source[scene, frame])).float().div_(255.0)
                            for frame in chunk
                        ]).unsqueeze(1).to(device)
                    else:
                        pred = torch.stack([
                            torch.from_numpy(np.array(source[local, frame])).float().div_(255.0)
                            for frame in chunk
                        ]).unsqueeze(1).to(device)
                    mse = (pred - target).pow(2).flatten(1).mean(dim=1).cpu().numpy()
                    ssim = ssim_per_sample(pred, target).cpu().numpy()
                    mse_out[local, chunk] = mse
                    ssim_out[local, chunk] = ssim
        np.savez(out / f"full_metrics_{rate}.npz", mse_raw=mse_raw, ssim_raw=ssim_raw,
                 mse_sfp=mse_sfp, ssim_sfp=ssim_sfp)
        print(f"{rate} kSPS done in {time.perf_counter() - started:.0f}s", flush=True)

    (out / "full_metrics_summary.json").write_text(
        '{"definition": "MSE on [0,1] after /255; SSIM from losses.ssim_per_sample; '
        'arrays indexed [scene_local, frame]", "scenes": [243..269], "frames": 100}',
        encoding="utf-8")


if __name__ == "__main__":
    main()
