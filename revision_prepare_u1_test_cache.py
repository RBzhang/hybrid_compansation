r"""P0-B1 helper: build the test-scene (27) cache set for U1.

The reference caches were deleted after the first round.  To evaluate U1 at
L=5/10/20 on all ten conditions without rebuilding all 270 scenes, this script
creates a self-contained test-scene cache tree:

    data/multi_channel_u1_test/cache/clean.npy                  (27, 100, 240, 320)
    data/multi_channel_u1_test/cache/noisy_<stem>.npy           (10 conditions, sliced)
    data/multi_channel_u1_test/restored/restored_<stem>.npy     (sliced from restored_u1)
    data/multi_channel_u1_test/warped/warped_*                  (built, scene_list=243..269)
    data/multi_channel_u1_test/summary.json                     (scene_list + source hashes)

All arrays are indexed by the position in ``scene_list`` (243..269); the loader
is given ``scene_list`` and maps global scene ids to those positions.

Usage::

    python revision_prepare_u1_test_cache.py            # slice + warped build
    python revision_prepare_u1_test_cache.py --slice-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from multi_channel_spec import ATT_CONDITIONS, FRAMES, HEIGHT, ORIG_CONDITIONS, SPLITS, WIDTH, condition

TEST_SCENES = [int(name) for name in SPLITS["test"]]
ALL10 = list(ORIG_CONDITIONS) + list(ATT_CONDITIONS)
OUT = Path("data/multi_channel_u1_test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slice_array(source: Path, target: Path, scenes: list[int]) -> dict:
    target.parent.mkdir(parents=True, exist_ok=True)
    array = np.load(source, mmap_mode="r")
    out = np.lib.format.open_memmap(
        target, mode="w+", dtype=np.uint8,
        shape=(len(scenes), FRAMES, HEIGHT, WIDTH),
    )
    for position, scene in enumerate(scenes):
        out[position] = array[scene]
    out.flush()
    del out
    return {"source": str(source), "source_sha256": sha256_file(source),
            "target": str(target), "sha256": sha256_file(target),
            "scene_list": scenes, "shape": [len(scenes), FRAMES, HEIGHT, WIDTH]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice-only", action="store_true")
    parser.add_argument("--rewarped", action="store_true", help="rebuild warped even if complete")
    args = parser.parse_args()
    started = time.perf_counter()
    cache = OUT / "cache"
    restored = OUT / "restored"
    warped = OUT / "warped"
    for directory in (cache, restored, warped):
        directory.mkdir(parents=True, exist_ok=True)

    summary_path = OUT / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {
        "kind": "u1_test_scene_cache", "scene_list": TEST_SCENES,
        "note": "self-contained 27-scene test cache for U1 density evaluation; all arrays are "
                "indexed by the position in scene_list (global scene 243 -> row 0)",
        "sources": {},
    }
    summary["scene_list"] = TEST_SCENES
    summary["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    jobs = [("clean", Path("data/multi_channel_cache/clean.npy"), cache / "clean.npy")]
    for cid in ALL10:
        spec = condition(cid)
        noisy_source = (
            Path("data/multi_channel_cache") / f"noisy_{spec.cache_stem}.npy"
            if spec.family == "att"
            else Path("data/analog_cache") / f"noisy_{spec.cache_stem}.npy"
        )
        jobs.append((f"noisy_{cid}", noisy_source, cache / f"noisy_{spec.cache_stem}.npy"))
        jobs.append((f"restored_{cid}", Path("data/multi_channel_restored_u1")
                     / f"restored_{spec.cache_stem}.npy",
                     restored / f"restored_{spec.cache_stem}.npy"))
    for name, source, target in jobs:
        if target.exists() and not args.slice_only:
            print(f"skip slice {target.name} (exists)", flush=True)
            summary["sources"].setdefault(name, {"source": str(source), "target": str(target),
                                                 "reused": True})
            continue
        info = slice_array(source, target, TEST_SCENES)
        summary["sources"][name] = info
        print(f"sliced {target.name} ({len(TEST_SCENES)} scenes)", flush=True)
    summary["sources"]["clean"]["role"] = "GT target"
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    # summaries the warped builder and the evaluator read
    source_restored_summary = Path("data/multi_channel_restored_u1/summary.json")
    source_meta = json.loads(source_restored_summary.read_text(encoding="utf-8")) \
        if source_restored_summary.exists() else {}
    restored_summary = {
        "kind": "multi_channel_restored_cache",
        "schema_version": 2,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "teacher_only": True,
        "checkpoint_sha256": source_meta.get("checkpoint_sha256"),
        "gop_for_metadata": int(source_meta.get("gop_for_metadata", 10)),
        "scene_list": TEST_SCENES,
        "scenes": len(TEST_SCENES),
        "conditions": {
            cid: {"array": f"restored_{condition(cid).cache_stem}.npy",
                  "sha256": summary["sources"][f"restored_{cid}"]["sha256"]}
            for cid in ALL10
        },
        "source": {
            "root": "data/multi_channel_restored_u1",
            "summary_sha256": sha256_file(source_restored_summary)
            if source_restored_summary.exists() else None,
            "note": "test-scene slice (243-269) of the full U1 teacher-only prior cache",
        },
        "complete": True,
    }
    (restored / "summary.json").write_text(
        json.dumps(restored_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    cache_summary = {
        "kind": "multi_channel_cache",
        "schema_version": 2,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scene_list": TEST_SCENES,
        "scenes": len(TEST_SCENES),
        "conditions": [condition(cid).cache_stem for cid in ALL10],
        "source": "test-scene slice (243-269) of data/multi_channel_cache and data/analog_cache",
        "complete": True,
    }
    (cache / "summary.json").write_text(
        json.dumps(cache_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.slice_only:
        print("slice only; done")
        return
    warped_summary = warped / "summary.json"
    if warped_summary.exists() and not args.rewarped:
        meta = json.loads(warped_summary.read_text(encoding="utf-8"))
        if meta.get("scene_list") == TEST_SCENES and meta.get("complete"):
            print("warped test cache already complete:", warped_summary)
            return
    cmd = [
        sys.executable, "build_multi_channel_warped_cache.py",
        "--cache-root", str(cache), "--analog-cache-root", str(cache),
        "--restored-root", str(restored), "--out", str(warped),
        "--conditions", ",".join(ALL10), "--gops", "5,10,20",
        "--offsets=-3,-2,-1,1,2,3", "--flow-source", "restored", "--allow-orig",
        "--scene-list", ",".join(str(scene) for scene in TEST_SCENES),
        "--workers", "6",
    ]
    if args.rewarped:
        cmd.append("--force")
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    summary["warped"] = {"path": str(warped), "summary_sha256": sha256_file(warped_summary),
                         "scene_list": TEST_SCENES}
    summary["seconds"] = round(time.perf_counter() - started, 1)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(f"done in {summary['seconds']} s")


if __name__ == "__main__":
    main()
