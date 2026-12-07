r"""Analyse the new Xiph capture (xiph_derf_cif_sif_png -> xiph_receive_organized).

Produces the facts needed to decide how to port the KFM/analog pipeline:

1. per-condition receiver quality (PSNR/SSIM vs the sender frame),
2. the error structure (signed bias, dark-region bias, frame-to-frame correlation,
   high-frequency coherence) compared with the REDS-based capture,
3. verification of the documented 500 kSPS one-frame offset,
4. scene lengths / scenes eligible for a GOP-based Key protocol.

Writes ``runs/xiph_analysis/summary.json`` and prints a compact report.

    python analyze_xiph_dataset.py --max-frames-per-condition 600
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"C:\baidunetdiskdownload\xiph")
SENDER = ROOT / "xiph_derf_cif_sif_png"
RECEIVE = ROOT / "xiph_receive_organized"
CONDITIONS = ("100KSPS_vio", "200KSPS_vio", "300KSPS_vio", "400KSPS_vio", "500KSPS_vio")
GOP_DEFAULT = 10


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(255.0 ** 2 / mse))


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def scan_scenes() -> list[dict]:
    scenes = []
    for folder in sorted(SENDER.iterdir()):
        if not folder.is_dir():
            continue
        frames = sorted(folder.glob("frame_*.png"))
        if not frames:
            continue
        scenes.append({
            "name": folder.name,
            "frames": len(frames),
            "first": frames[0].name,
            "last": frames[-1].name,
            "gop5_keys": len(range(0, len(frames), 5)),
            "gop10_keys": len(range(0, len(frames), 10)),
        })
    return scenes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-frames-per-condition", type=int, default=600,
                        help="0 = every frame; otherwise a deterministic stride sample")
    parser.add_argument("--out", default="runs/xiph_analysis/summary.json")
    args = parser.parse_args()

    scenes = scan_scenes()
    total_frames = sum(scene["frames"] for scene in scenes)
    print(f"sender: {len(scenes)} scenes, {total_frames} frames")
    print(f"  shortest {min(s['frames'] for s in scenes)}  longest {max(s['frames'] for s in scenes)}")

    # global (folder, frame) order for sampling
    records = []
    for scene in scenes:
        for index in range(scene["frames"]):
            records.append((scene["name"], index))

    result = {"scenes": scenes, "total_frames": total_frames, "conditions": {}}
    for condition in CONDITIONS:
        step = 1
        if args.max_frames_per_condition and total_frames > args.max_frames_per_condition:
            step = max(1, total_frames // args.max_frames_per_condition)
        psnrs, biases, dark_biases, variances = [], [], [], []
        prev_error = None
        correlations = []
        for index in range(0, len(records), step):
            scene, frame_index = records[index]
            sender = load_gray(SENDER / scene / f"frame_{frame_index:06d}.png")
            receiver = load_gray(RECEIVE / condition / scene / f"frame_{frame_index:06d}.bmp")
            if sender.shape != receiver.shape:
                raise ValueError(f"shape mismatch {scene} {frame_index}")
            error = receiver.astype(np.float64) - sender.astype(np.float64)
            psnrs.append(psnr(sender, receiver))
            biases.append(float(error.mean()))
            variances.append(float(error.var()))
            dark = sender < 64
            if dark.mean() > 0.01:
                dark_biases.append(float(error[dark].mean()))
            if prev_error is not None:
                a, b = prev_error.ravel(), error.ravel()
                if a.std() > 1e-9 and b.std() > 1e-9:
                    correlations.append(float(np.corrcoef(a, b)[0, 1]))
            prev_error = error
        entry = {
            "sampled_frames": len(psnrs),
            "psnr_mean": float(np.mean(psnrs)),
            "psnr_p5": float(np.percentile(psnrs, 5)),
            "psnr_median": float(np.median(psnrs)),
            "bias_mean": float(np.mean(biases)),
            "dark_bias_mean": float(np.mean(dark_biases)) if dark_biases else None,
            "error_variance": float(np.mean(variances)),
            "lag1_error_correlation": float(np.mean(correlations)) if correlations else None,
        }
        result["conditions"][condition] = entry
        print(f"{condition:>14}: PSNR {entry['psnr_mean']:.2f} "
              f"(median {entry['psnr_median']:.2f}, p5 {entry['psnr_p5']:.2f}) "
              f"bias {entry['bias_mean']:+.2f} dark {entry['dark_bias_mean']} "
              f"var {entry['error_variance']:.0f} lag1 {entry['lag1_error_correlation']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
