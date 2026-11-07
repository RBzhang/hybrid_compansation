from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(args.data_root)
    records = [
        json.loads(line)
        for line in (root / "metadata" / f"{args.split}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    conditions = ["0dB", "-10dB", "-20dB", "-40dB", "-50dB", "-60dB", "-70dB", "wireless"]
    result: dict[str, dict[str, float | int]] = {}
    for condition in conditions:
        selected = [
            r for r in records
            if r.get("condition") == condition and not bool(r.get("is_key", False))
        ]
        input_psnr: list[float] = []
        input_mae: list[float] = []
        prev_mse: list[float] = []
        next_mse: list[float] = []
        best_key_psnr: list[float] = []
        for record in selected:
            target = read_gray(root / record["clean_path"])
            noisy = read_gray(root / record["noisy_path"])
            noisy_mse = float(np.mean((noisy - target) ** 2))
            input_psnr.append(10.0 * math.log10(255.0 * 255.0 / max(noisy_mse, 1e-9)))
            input_mae.append(float(np.mean(np.abs(noisy - target))))
            prev = read_gray(
                root / f"clean/{record['sequence']}/{int(record['prev_key_index']):08d}.png"
            )
            nxt = read_gray(
                root / f"clean/{record['sequence']}/{int(record['next_key_index']):08d}.png"
            )
            pmse = float(np.mean((prev - target) ** 2))
            nmse = float(np.mean((nxt - target) ** 2))
            prev_mse.append(pmse)
            next_mse.append(nmse)
            best_key_psnr.append(
                10.0 * math.log10(255.0 * 255.0 / max(min(pmse, nmse), 1e-9))
            )
        result[condition] = {
            "count": len(selected),
            "input_psnr_db": float(np.mean(input_psnr)),
            "input_mae_255": float(np.mean(input_mae)),
            "prev_key_to_target_mse_255": float(np.mean(prev_mse)),
            "next_key_to_target_mse_255": float(np.mean(next_mse)),
            "best_key_psnr_db": float(np.mean(best_key_psnr)),
        }
    Path(args.out).write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
