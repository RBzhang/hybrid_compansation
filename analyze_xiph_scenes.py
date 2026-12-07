r"""Per-scene receiver quality for the Xiph capture (all frames, exact).

Needed to design the train/val/test scene split: how much variance is between
scenes, and how many scenes are needed for a stable validation signal.

    python analyze_xiph_scenes.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"C:\baidunetdiskdownload\xiph")
SENDER = ROOT / "xiph_derf_cif_sif_png"
RECEIVE = ROOT / "xiph_receive_organized"
CONDITIONS = ("100KSPS_vio", "200KSPS_vio", "300KSPS_vio", "400KSPS_vio", "500KSPS_vio")


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(255.0 ** 2 / mse))


def gradient_correlation(a: np.ndarray, b: np.ndarray) -> float:
    def grad(image: np.ndarray) -> np.ndarray:
        gx = np.abs(np.diff(image, axis=1))[:-1, :]
        gy = np.abs(np.diff(image, axis=0))[:, :-1]
        return np.stack([gx, gy], axis=0).reshape(-1).astype(np.float64)
    ga, gb = grad(a), grad(b)
    ga = ga - ga.mean()
    gb = gb - gb.mean()
    denominator = np.sqrt((ga ** 2).sum() * (gb ** 2).sum())
    return float((ga * gb).sum() / denominator) if denominator > 0 else 0.0


def main() -> None:
    scenes = sorted(folder.name for folder in SENDER.iterdir() if folder.is_dir())
    rows = []
    for scene in scenes:
        frames = sorted((SENDER / scene).glob("frame_*.png"))
        entry = {"scene": scene, "frames": len(frames)}
        for condition in CONDITIONS:
            psnrs, gradients = [], []
            for path in frames:
                sender = load_gray(path)
                receiver = load_gray(RECEIVE / condition / scene / path.name.replace(".png", ".bmp"))
                psnrs.append(psnr(sender, receiver))
                gradients.append(gradient_correlation(sender, receiver))
            entry[condition] = {
                "psnr": float(np.mean(psnrs)),
                "psnr_p5": float(np.percentile(psnrs, 5)),
                "grad_corr": float(np.mean(gradients)),
            }
        rows.append(entry)
        means = " ".join(f"{entry[c]['psnr']:5.2f}" for c in CONDITIONS)
        print(f"{scene:<22}{entry['frames']:>5}  {means}  grad {entry[CONDITIONS[0]]['grad_corr']:.3f}")

    print("\nper-condition mean over scenes")
    for condition in CONDITIONS:
        values = np.array([row[condition]["psnr"] for row in rows])
        print(f"  {condition:>14}: mean {values.mean():.2f}  sd {values.std():.2f}  "
              f"min {values.min():.2f} ({rows[int(values.argmin())]['scene']})  "
              f"max {values.max():.2f} ({rows[int(values.argmax())]['scene']})")

    out = Path("runs/xiph_analysis/per_scene.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
