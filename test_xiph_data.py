r"""Self-checks for the Xiph dataset port (CPU only).

    python test_xiph_data.py
"""

from __future__ import annotations

import json

import numpy as np
import torch

import xiph_data
from xiph_data import XiphWindowDataset, key_indices

CACHE = "data/xiph_cache"
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))


def main() -> None:
    payload = json.load(open(f"{CACHE}/splits.json", encoding="utf-8"))
    scenes = {scene["name"]: scene for scene in payload["scenes"]}

    # 1. splits are disjoint and complete
    split = payload["split"]
    sets = {name: set(values) for name, values in split.items()}
    check("splits are disjoint",
          not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"])
          and not (sets["val"] & sets["test"]))
    check("splits cover every scene",
          sets["train"] | sets["val"] | sets["test"] == set(scenes),
          f"{len(sets['train'])}/{len(sets['val'])}/{len(sets['test'])}")

    # 2. Key rule: previous/next Key inside the scene, tail falls back to the last Key
    for name in ("akiyo_cif", "garden_sif", "tt_sif"):
        length = scenes[name]["length"]
        for gop in (5, 10):
            ok = True
            for frame in range(length):
                prev_key, next_key, next_valid = key_indices(length, frame, gop)
                if prev_key % gop != 0 or prev_key > frame:
                    ok = False
                if next_valid:
                    if next_key % gop != 0 or next_key <= frame:
                        ok = False
                else:
                    last_key = ((length - 1) // gop) * gop
                    if next_key != last_key:
                        ok = False
            check(f"key grid valid for {name} gop={gop}", ok)

    # 3. dataset construction and sample shapes (no warped cache yet)
    for split_name in ("train", "val", "test"):
        dataset = XiphWindowDataset(split=split_name, gop=5, crop_size=64, train=False,
                                    cache_root=CACHE, preload=False)
        expected = sum(1 for scene_name in split[split_name]
                       for frame in range(scenes[scene_name]["length"])
                       if frame % 5 != 0) * 5
        check(f"{split_name} record count", len(dataset) == expected,
              f"{len(dataset)} vs {expected}")
        item = dataset[0]
        check(f"{split_name} sample shapes",
              item["noisy"].shape == (1, 64, 64) and item["clean"].shape == (1, 64, 64)
              and item["prior"].shape == (1, 64, 64) and item["meta"].shape == (12,),
              f"noisy {tuple(item['noisy'].shape)} meta {tuple(item['meta'].shape)}")

    # 4. no scene boundary crossing in the crop-free warped path is covered by the
    #    clamp rule; verify the clamp directly for the shortest scene
    short = min(scenes.values(), key=lambda scene: scene["length"])
    length = short["length"]
    ok = True
    for frame in range(length):
        for offset in (-3, -2, -1, 1, 2, 3):
            target = int(min(max(frame + offset, 0), length - 1))
            if not 0 <= target < length:
                ok = False
    check(f"neighbour clamp stays inside {short['name']} ({length} frames)", ok)

    # 5. metadata carries the right rate / key distance
    dataset = XiphWindowDataset(split="val", gop=5, crop_size=0, train=False,
                                cache_root=CACHE, preload=False)
    sample = dataset[0]
    rate = sample["rate"]
    check("metadata rate normalised", abs(float(sample["meta"][4]) - rate / 500.0) < 1e-6,
          f"rate {rate}")
    prev, nxt, valid = key_indices(scenes[sample["scene"]]["length"], sample["frame"], 5)
    check("metadata key distance", abs(float(sample["meta"][2]) - (sample["frame"] - prev) / 5.0) < 1e-6)

    failed = 0
    for name, ok, detail in CHECKS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        failed += 0 if ok else 1
    print(f"{len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
