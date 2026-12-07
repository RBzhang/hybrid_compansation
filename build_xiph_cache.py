r"""Build the cached arrays and the scene-level split for the Xiph capture.

Input (read-only):

    C:\baidunetdiskdownload\xiph\xiph_derf_cif_sif_png\<scene>\frame_%06d.png
    C:\baidunetdiskdownload\xiph\xiph_receive_organized\<rate>\<scene>\frame_%06d.bmp

Output (``--out data/xiph_cache``):

    clean.npy                  [N, 240, 320] uint8, N = 17294 (flat, scene-major)
    noisy_<rate>.npy           5 files, same flat layout
    index.npz                  scene_id[N], frame[N], scene_names, scene_offsets,
                               scene_lengths
    splits.json                train / val / test scene lists + generator stats
    summary.json               shapes, bytes, timings

The flat layout keeps the cache ~4.3 GB per array instead of padding every scene
to the longest one. ``scene_offsets[scene] + frame`` gives the flat index.

    conda run -n kun python build_xiph_cache.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_ROOT = Path(r"C:\baidunetdiskdownload\xiph")
CONDITIONS = {
    "100": "100KSPS_vio",
    "200": "200KSPS_vio",
    "300": "300KSPS_vio",
    "400": "400KSPS_vio",
    "500": "500KSPS_vio",
}
HEIGHT, WIDTH = 240, 320


def read_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.uint8)
    if array.shape != (HEIGHT, WIDTH):
        raise ValueError(f"unexpected shape {array.shape} in {path}")
    return array


def scan(root: Path) -> list[dict]:
    sender_root = root / "xiph_derf_cif_sif_png"
    scenes = []
    offset = 0
    for folder in sorted(path.name for path in sender_root.iterdir() if path.is_dir()):
        names = sorted(path.stem for path in (sender_root / folder).glob("frame_*.png"))
        if not names:
            continue
        frames = [int(name.split("_")[1]) for name in names]
        if frames != list(range(len(frames))):
            raise ValueError(f"non-contiguous frames in {folder}")
        scenes.append({"name": folder, "length": len(frames), "offset": offset})
        offset += len(frames)
    return scenes


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(255.0 ** 2 / mse))


def quality_table(root: Path, scenes: list[dict], sample_step: int) -> list[dict]:
    """Sampled per-scene quality, used only to stratify the split."""
    sender_root = root / "xiph_derf_cif_sif_png"
    receive_root = root / "xiph_receive_organized"
    table = []
    for scene in scenes:
        scores = {rate: [] for rate in CONDITIONS}
        for frame in range(0, scene["length"], sample_step):
            clean = read_gray(sender_root / scene["name"] / f"frame_{frame:06d}.png")
            for rate, condition in CONDITIONS.items():
                noisy = read_gray(receive_root / condition / scene["name"] / f"frame_{frame:06d}.bmp")
                scores[rate].append(psnr(clean, noisy))
        table.append({
            "scene": scene["name"],
            "length": scene["length"],
            "psnr": {rate: float(np.mean(values)) for rate, values in scores.items()},
        })
    return table


def make_split(table: list[dict], train: int, val: int, test: int) -> dict:
    """Stratified assignment on receiver quality, balanced on scene length.

    1. Sort scenes by 100 kSPS receiver PSNR (hardest last).
    2. Cut into ``k`` contiguous strata, ``k`` = the smallest split size, so every
       split can receive one scene from every stratum.
    3. Inside a stratum, sort by scene length and alternate the splits, so no
       split collects all the long (or all the short) scenes.
    4. Leftover capacity is filled from the quality-sorted remainder.
    """
    targets = {"train": train, "val": val, "test": test}
    names = list(targets)
    ordered = sorted(table, key=lambda row: row["psnr"]["100"], reverse=True)
    split = {name: [] for name in names}
    strata_count = max(1, min(targets.values()))
    base, extra = divmod(len(ordered), strata_count)
    bounds, cursor = [], 0
    for index in range(strata_count):
        size = base + (1 if index < extra else 0)
        bounds.append((cursor, cursor + size))
        cursor += size
    for stratum_index, (start, stop) in enumerate(bounds):
        stratum = sorted(ordered[start:stop], key=lambda row: row["length"], reverse=True)
        for offset, row in enumerate(stratum):
            target = names[(stratum_index + offset) % len(names)]
            split[target].append(row["scene"])

    # rebalance to the requested sizes from the quality-sorted remainder
    assigned = {scene for scenes in split.values() for scene in scenes}
    leftover = [row["scene"] for row in ordered if row["scene"] not in assigned]
    for name in names:
        while len(split[name]) > targets[name]:
            scene = split[name].pop()
            leftover.append(scene)
    for name in names:
        while len(split[name]) < targets[name] and leftover:
            split[name].append(leftover.pop(0))
    return split


def summarize_split(split: dict, table: list[dict]) -> dict:
    by_name = {row["scene"]: row for row in table}
    summary = {}
    for name, scene_list in split.items():
        frames = sum(by_name[scene]["length"] for scene in scene_list)
        quality = {
            rate: float(np.mean([by_name[scene]["psnr"][rate] for scene in scene_list]))
            for rate in CONDITIONS
        }
        summary[name] = {
            "scenes": scene_list,
            "scene_count": len(scene_list),
            "frames": frames,
            "mean_psnr": quality,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--out", default="data/xiph_cache")
    parser.add_argument("--rates", default="100,200,300,400,500")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--quality-step", type=int, default=10, help="frame stride for the split quality table")
    parser.add_argument("--train-scenes", type=int, default=18)
    parser.add_argument("--val-scenes", type=int, default=7)
    parser.add_argument("--test-scenes", type=int, default=7)
    parser.add_argument("--skip-arrays", action="store_true", help="only (re)compute splits.json")
    parser.add_argument("--limit-scenes", type=int, default=0, help="smoke test: only the first N scenes")
    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rates = tuple(part.strip() for part in args.rates.split(",") if part.strip())
    unknown = set(rates) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"unknown rates {sorted(unknown)}")
    scenes = scan(root)
    if args.limit_scenes > 0:
        scenes = scenes[: args.limit_scenes]
    total = sum(scene["length"] for scene in scenes)
    print(f"{len(scenes)} scenes, {total} frames")

    started = time.perf_counter()
    if not args.skip_arrays:
        scene_id = np.empty(total, dtype=np.int32)
        frame = np.empty(total, dtype=np.int32)
        for scene_index, scene in enumerate(scenes):
            start = scene["offset"]
            stop = start + scene["length"]
            scene_id[start:stop] = scene_index
            frame[start:stop] = np.arange(scene["length"], dtype=np.int32)
        np.savez(
            out / "index.npz",
            scene_id=scene_id,
            frame=frame,
            scene_names=np.array([scene["name"] for scene in scenes]),
            scene_offsets=np.array([scene["offset"] for scene in scenes], dtype=np.int64),
            scene_lengths=np.array([scene["length"] for scene in scenes], dtype=np.int64),
        )

        clean = np.lib.format.open_memmap(out / "clean.npy", mode="w+", dtype=np.uint8,
                                          shape=(total, HEIGHT, WIDTH))
        noisy = {
            rate: np.lib.format.open_memmap(out / f"noisy_{rate}.npy", mode="w+", dtype=np.uint8,
                                            shape=(total, HEIGHT, WIDTH))
            for rate in rates
        }

        def process(scene: dict) -> None:
            base = scene["offset"]
            for local in range(scene["length"]):
                position = base + local
                name = f"frame_{local:06d}"
                clean[position] = read_gray(root / "xiph_derf_cif_sif_png" / scene["name"] / f"{name}.png")
                for rate in rates:
                    noisy[rate][position] = read_gray(
                        root / "xiph_receive_organized" / CONDITIONS[rate] / scene["name"] / f"{name}.bmp"
                    )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process, scene) for scene in scenes]
            for done, future in enumerate(futures, 1):
                future.result()
                if done % 4 == 0 or done == len(scenes):
                    print(f"  arrays: {done}/{len(scenes)} scenes  {time.perf_counter() - started:.0f}s", flush=True)
        clean.flush()
        for array in noisy.values():
            array.flush()
        del clean, noisy

    table = quality_table(root, scenes, args.quality_step)
    split = make_split(table, args.train_scenes, args.val_scenes, args.test_scenes)
    payload = {
        "root": str(root),
        "rates": list(rates),
        "conditions": {rate: CONDITIONS[rate] for rate in rates},
        "height": HEIGHT,
        "width": WIDTH,
        "frames": total,
        "scenes": [{"name": scene["name"], "length": scene["length"], "offset": scene["offset"]}
                   for scene in scenes],
        "quality": table,
        "split": split,
        "split_summary": summarize_split(split, table),
        "generator": {
            "strategy": "stratified round-robin on 100 kSPS scene PSNR",
            "train_scenes": args.train_scenes,
            "val_scenes": args.val_scenes,
            "test_scenes": args.test_scenes,
            "quality_step": args.quality_step,
        },
    }
    (out / "splits.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "root": str(root),
        "arrays": ["clean.npy"] + [f"noisy_{rate}.npy" for rate in rates],
        "shape": [total, HEIGHT, WIDTH],
        "dtype": "uint8",
        "bytes_per_array": int(total * HEIGHT * WIDTH),
        "scenes": len(scenes),
        "frames": total,
        "seconds": round(time.perf_counter() - started, 1),
        "split_summary": payload["split_summary"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, entry in payload["split_summary"].items():
        print(f"{name:>5}: {entry['scene_count']} scenes / {entry['frames']} frames  "
              f"100k {entry['mean_psnr']['100']:.2f}  500k {entry['mean_psnr']['500']:.2f}")
    print(json.dumps({key: summary[key] for key in ("shape", "bytes_per_array", "seconds")}, indent=2))


if __name__ == "__main__":
    main()
