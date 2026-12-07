"""Fold-based scene splits for the Xiph cross-validation (8 folds).

Each fold's test scenes are disjoint and together cover every scene exactly once.
The remaining scenes form the training pool; two of them rotate as validation
scenes, used only for checkpoint selection.  The result is written to
``data/xiph_cache/xiph_folds.json`` (the 18/7/7 split in ``splits.json`` is left
untouched, so the earlier results stay reproducible).

    python make_xiph_folds.py --folds 8 --val-per-fold 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CACHE = Path("data/xiph_cache")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=8)
    parser.add_argument("--val-per-fold", type=int, default=2)
    parser.add_argument("--cache-root", default=str(CACHE))
    args = parser.parse_args()

    cache_root = Path(args.cache_root)
    payload = json.loads((cache_root / "splits.json").read_text(encoding="utf-8"))
    quality = {row["scene"]: row for row in payload["quality"]}
    scenes = list(quality)

    # 1. quality-stratified test folds: equal-size contiguous quality strata,
    #    one scene per fold from each stratum, ordered by length inside a stratum
    fold_count = args.folds
    ordered = sorted(scenes, key=lambda name: quality[name]["psnr"]["100"], reverse=True)
    base, extra = divmod(len(ordered), fold_count)
    strata, cursor = [], 0
    for index in range(fold_count):
        size = base + (1 if index < extra else 0)
        strata.append(ordered[cursor:cursor + size])
        cursor += size
    tests: list[list[str]] = [[] for _ in range(fold_count)]
    for stratum_index, stratum in enumerate(strata):
        for position, scene in enumerate(sorted(stratum, key=lambda name: quality[name]["length"], reverse=True)):
            # rotate by stratum so folds receive both quality levels and lengths
            tests[(stratum_index + position) % fold_count].append(scene)

    # 2. rotating validation scenes + the rest as training pool
    folds = []
    used_for_val: list[str] = []
    for fold_index, test_scenes in enumerate(tests):
        pool = [scene for scene in ordered if scene not in test_scenes]
        start = (fold_index * args.val_per_fold) % len(pool)
        rotation = pool[start:] + pool[:start]
        val_scenes = [scene for scene in rotation if scene not in used_for_val][: args.val_per_fold]
        if len(val_scenes) < args.val_per_fold:
            val_scenes = rotation[: args.val_per_fold]
        used_for_val.extend(val_scenes)
        train_scenes = [scene for scene in pool if scene not in val_scenes]
        folds.append({
            "fold": fold_index,
            "test": test_scenes,
            "val": val_scenes,
            "train": train_scenes,
            "frames": {
                role: sum(quality[scene]["length"] for scene in scene_list)
                for role, scene_list in (("train", train_scenes), ("val", val_scenes), ("test", test_scenes))
            },
        })

    covered = [scene for fold in folds for scene in fold["test"]]
    assert sorted(covered) == sorted(scenes), "test folds do not cover every scene exactly once"
    for fold in folds:
        assert not set(fold["train"]) & set(fold["test"])
        assert not set(fold["val"]) & set(fold["test"])

    result = {
        "generator": {
            "strategy": "quality-stratified disjoint test folds, rotating validation scenes",
            "fold_count": fold_count,
            "val_per_fold": args.val_per_fold,
        },
        "folds": folds,
    }
    out = cache_root / "xiph_folds.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    for fold in folds:
        test_text = ", ".join(fold["test"])
        print(f"fold {fold['fold']}: train {len(fold['train'])} scenes/{fold['frames']['train']} frames  "
              f"val {fold['val']}  test {test_text}")
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
