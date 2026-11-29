from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data import CONDITION_ORDER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--conditions", nargs="+", default=["0dB"])
    args = parser.parse_args()
    # tolerate comma lists and negative-dB names passed as one token, e.g.
    # --conditions=-10dB,-20dB
    exploded: list[str] = []
    for item in args.conditions:
        exploded.extend(part.strip() for part in item.split(",") if part.strip())
    args.conditions = exploded
    return args


def read_uint8(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8).copy()


def build_array(
    data_root: Path,
    output: Path,
    kind: str,
    condition: str | None = None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    array = np.lib.format.open_memmap(
        output,
        mode="w+",
        dtype=np.uint8,
        shape=(270, 100, 180, 320),
    )
    for sequence in range(270):
        for frame in range(100):
            if kind == "clean":
                path = data_root / "clean" / f"{sequence:03d}" / f"{frame:08d}.png"
            else:
                assert condition is not None
                path = (
                    data_root
                    / "noisy"
                    / condition
                    / f"{sequence:03d}"
                    / f"{frame:08d}.bmp"
                )
            array[sequence, frame] = read_uint8(path)
        array.flush()
        if (sequence + 1) % 10 == 0 or sequence == 269:
            print(f"[{kind}/{condition or 'clean'}] {sequence + 1}/270", flush=True)
    del array


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    clean_path = cache_root / "clean.npy"
    if not clean_path.exists():
        build_array(data_root, clean_path, "clean")
    for condition in args.conditions:
        if condition not in CONDITION_ORDER:
            raise ValueError(f"Unknown condition {condition}")
        output = cache_root / "noisy" / f"{condition}.npy"
        if not output.exists():
            build_array(data_root, output, "noisy", condition)
    summary = {
        "shape": [270, 100, 180, 320],
        "dtype": "uint8",
        "conditions": args.conditions,
        "clean": str(clean_path),
    }
    (cache_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
