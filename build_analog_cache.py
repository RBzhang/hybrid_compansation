r"""Build uint8 memmap caches for the measured analog backscatter dataset.

Reads ``receivedImage/GT_320x240`` (clean) and ``receive_REDS/<rate>KSPS``
(analog) once and writes:

    <out>/clean.npy            [270, 100, 240, 320] uint8
    <out>/noisy_<rate>.npy     [270, 100, 240, 320] uint8   (five files)

Run:

    conda run -n kun python build_analog_cache.py `
        --root C:\baidunetdiskdownload\receivedImage `
        --out data\analog_cache
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

RATES = (100, 200, 300, 400, 500)
SCENES = 270
FRAMES = 100
HEIGHT, WIDTH = 240, 320


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=r"C:\baidunetdiskdownload\receivedImage")
    parser.add_argument("--out", default="data/analog_cache")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-scenes", type=int, default=0, help="smoke test: only the first N scenes")
    return parser.parse_args()


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8)
    if array.shape != (HEIGHT, WIDTH):
        raise ValueError(f"unexpected shape {array.shape} in {path}")
    return array


def main() -> None:
    args = parse_args()
    rates = tuple(int(part) for part in args.rates.split(",") if part.strip())
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = SCENES if args.limit_scenes <= 0 else min(args.limit_scenes, SCENES)

    clean = np.lib.format.open_memmap(
        out / "clean.npy", mode="w+", dtype=np.uint8, shape=(SCENES, FRAMES, HEIGHT, WIDTH)
    )
    noisy = {
        rate: np.lib.format.open_memmap(
            out / f"noisy_{rate}.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(SCENES, FRAMES, HEIGHT, WIDTH),
        )
        for rate in rates
    }

    started = time.perf_counter()
    done = 0

    def process(scene: int) -> None:
        scene_name = f"{scene:03d}"
        for frame in range(FRAMES):
            name = f"{frame:08d}"
            clean[scene, frame] = read_gray(root / "GT_320x240" / scene_name / f"{name}.png")
            for rate in rates:
                noisy[rate][scene, frame] = read_gray(
                    root / "receive_REDS" / f"{rate}KSPS" / scene_name / f"{name}.bmp"
                )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process, scene) for scene in range(scenes)]
        for future in futures:
            future.result()
            done += 1
            if done % 10 == 0 or done == scenes:
                elapsed = time.perf_counter() - started
                print(f"{done}/{scenes} scenes  {elapsed:.1f}s", flush=True)

    clean.flush()
    for array in noisy.values():
        array.flush()

    summary = {
        "root": str(root),
        "scenes": SCENES,
        "frames": FRAMES,
        "height": HEIGHT,
        "width": WIDTH,
        "rates": list(rates),
        "dtype": "uint8",
        "bytes_clean": SCENES * FRAMES * HEIGHT * WIDTH,
        "files": ["clean.npy"] + [f"noisy_{rate}.npy" for rate in rates],
        "seconds": round(time.perf_counter() - started, 1),
        "splits": {"train": "000-215", "val": "216-242", "test": "243-269"},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
