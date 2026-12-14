r"""Pre-aligned reference cache for the multi-channel protocol (§4.2).

For every condition, scene and frame the offline Farneback flow is estimated from
the **teacher-only restored target** to each reference, the reference is warped
onto the target coordinate system and stored:

    warped_neighbors_<condition>_<K>ref.npy   [270, 100, K, 240, 320]
    warped_keys_<condition>_gop<L>.npy        [270, 100, 2, 240, 320]

Pointers to the hard rules:

* the analogue neighbour source is the teacher-only prior, never GT;
* a key cache is built **per L** from the clean GT frame at that L's own
  ``prev_key``/``next_key`` positions -- an L=5 reference is never written into
  an L=10 slot;
* head/tail frames clamp to the scene bounds and the tail has no future Key, so
  ``warped_keys[...,1]`` repeats the last real Key (flagged in the loader via
  ``next_valid``), exactly like the shipped 2026-12 protocol.

Run::

    python build_multi_channel_warped_cache.py `
        --cache-root data/multi_channel_cache --restored-root data/multi_channel_restored `
        --out data/multi_channel_warped --gops 10 --offsets -3,-2,-1,1,2,3 --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from multi_channel_spec import ATT_CONDITIONS, FRAMES, HEIGHT, WIDTH, condition, key_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/multi_channel_cache")
    parser.add_argument("--analog-cache-root", default="data/analog_cache",
                        help="historical rate arrays (--flow-source noisy with --allow-orig)")
    parser.add_argument("--restored-root", default="data/multi_channel_restored")
    parser.add_argument("--out", default="data/multi_channel_warped")
    parser.add_argument("--conditions", default="", help="default = the five att_r300_* conditions")
    parser.add_argument("--gops", default="10", help="comma-separated GOPs to build Key caches for")
    parser.add_argument("--offsets", default="-3,-2,-1,1,2,3")
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scenes", type=int, default=270, help="smoke test: first N scenes")
    parser.add_argument("--keys-only", action="store_true")
    parser.add_argument("--neighbors-only", action="store_true")
    parser.add_argument("--allow-orig", action="store_true",
                        help="also build the historical rate conditions (U1); requires a distinct "
                             "output root, the shipped data/analog_warped is never overwritten")
    parser.add_argument("--flow-source", default="restored", choices=("restored", "clean", "noisy"),
                        help="which image the Farneback flow is estimated from (D3 diagnostic: "
                             "restored = shipped recipe, clean = GT-target oracle, noisy = raw target)")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def farneback(source: np.ndarray, reference: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return cv2.calcOpticalFlowFarneback(source, reference, None, 0.5, 3, 21, 5, 7, 1.5, 0)
    small_source = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_reference = cv2.resize(reference, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(
        small_source, small_reference, None, 0.5, 3, 21, 5, 7, 1.5, 0
    )
    flow = cv2.resize(flow, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_LINEAR)
    return flow / scale


def warp_image(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    grid_x, grid_y = np.meshgrid(
        np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32)
    )
    return cv2.remap(
        image,
        grid_x + flow[..., 0],
        grid_y + flow[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def build_neighbors(scenes_array, restored, flow_array, out: Path, stem: str,
                    offsets: tuple[int, ...], flow_scale: float, workers: int, scenes: int,
                    force: bool) -> dict:
    target = out / f"warped_neighbors_{stem}_{len(offsets)}ref.npy"
    if target.exists() and not force:
        print(f"skip {target.name} (exists)", flush=True)
        return {"path": str(target), "sha256": sha256_file(target), "reused": True}
    temporary = out / f"warped_neighbors_{stem}_{len(offsets)}ref.tmp.npy"
    temporary.unlink(missing_ok=True)
    array = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.uint8,
        shape=(scenes_array, FRAMES, len(offsets), HEIGHT, WIDTH),
    )

    def process(scene: int) -> None:
        for frame in range(FRAMES):
            source = np.asarray(flow_array[scene, frame], dtype=np.float32)
            for index, offset in enumerate(offsets):
                position = int(min(max(frame + offset, 0), FRAMES - 1))
                reference = np.asarray(restored[scene, position], dtype=np.float32)
                flow = farneback(source, reference, flow_scale)
                array[scene, frame, index] = warp_image(reference, flow)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, scene) for scene in range(scenes)]
        for done, future in enumerate(futures, start=1):
            future.result()
            if done % 30 == 0 or done == scenes:
                print(f"  {stem}: neighbours {done}/{scenes} scenes "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    array.flush()
    del array
    target.unlink(missing_ok=True)
    temporary.replace(target)
    return {
        "path": str(target),
        "sha256": sha256_file(target),
        "bytes": target.stat().st_size,
        "reused": False,
        "offsets": list(offsets),
        "seconds": round(time.perf_counter() - started, 1),
    }


def build_keys(clean, restored, flow_array, out: Path, stem: str, gop: int,
               flow_scale: float, workers: int, scenes: int, force: bool) -> dict:
    target = out / f"warped_keys_{stem}_gop{gop}.npy"
    if target.exists() and not force:
        print(f"skip {target.name} (exists)", flush=True)
        return {"path": str(target), "sha256": sha256_file(target), "reused": True}
    temporary = out / f"warped_keys_{stem}_gop{gop}.tmp.npy"
    temporary.unlink(missing_ok=True)
    array = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.uint8,
        shape=(scenes, FRAMES, 2, HEIGHT, WIDTH),
    )

    def process(scene: int) -> None:
        for frame in range(FRAMES):
            # Flow is always estimated from the *teacher-only restored target*
            # (same estimator as the neighbours).  Only the warped image source
            # is the clean GT Key at this L's own prev/next positions, so an
            # L=5 reference can never enter an L=10 slot.
            source = np.asarray(flow_array[scene, frame], dtype=np.float32)
            prev_key, next_key, _ = key_indices(frame, gop)
            for index, key_index in enumerate((prev_key, next_key)):
                reference = np.asarray(clean[scene, key_index], dtype=np.float32)
                flow = farneback(source, reference, flow_scale)
                array[scene, frame, index] = warp_image(reference, flow)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, scene) for scene in range(scenes)]
        for done, future in enumerate(futures, start=1):
            future.result()
            if done % 30 == 0 or done == scenes:
                print(f"  {stem}: keys gop{gop} {done}/{scenes} scenes "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    array.flush()
    del array
    target.unlink(missing_ok=True)
    temporary.replace(target)
    return {
        "path": str(target),
        "sha256": sha256_file(target),
        "bytes": target.stat().st_size,
        "reused": False,
        "gop": gop,
        "seconds": round(time.perf_counter() - started, 1),
    }


def main() -> None:
    args = parse_args()
    crop = Path(args.cache_root)
    restored_root = Path(args.restored_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conditions = tuple(part.strip() for part in args.conditions.split(",") if part.strip())
    conditions = conditions or ATT_CONDITIONS
    gops = tuple(int(part) for part in args.gops.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.offsets.split(",") if part.strip())

    restored_summary = restored_root / "summary.json"
    if not restored_summary.exists():
        raise SystemExit(f"{restored_summary} missing; build the teacher cache first")
    restored_meta = json.loads(restored_summary.read_text(encoding="utf-8"))
    clean = np.load(crop / "clean.npy", mmap_mode="r")
    scenes = min(args.scenes, clean.shape[0])

    summary: dict = {
        "kind": "multi_channel_warped_cache",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code_commit": git_commit(),
        "flow": f"Farneback scale {args.flow_scale} from the teacher-only restored target",
        "offsets": list(offsets),
        "gops": list(gops),
        "scenes": scenes,
        "teacher_cache": {"path": str(restored_root), "sha256": sha256_file(restored_summary),
                          "teacher_only": restored_meta.get("teacher_only", False),
                          "checkpoint_sha256": restored_meta.get("checkpoint_sha256")},
        "conditions": {},
    }
    started = time.perf_counter()
    for cid in conditions:
        spec = condition(cid)
        if spec.family != "att" and not args.allow_orig:
            raise ValueError(
                f"{cid}: the historical rates keep data/analog_warped; pass --allow-orig with a "
                "distinct output root for a ten-condition (U1) rebuild"
            )
        if spec.family == "orig" and out.resolve() == Path("data/analog_warped").resolve():
            raise ValueError("refusing to overwrite the shipped data/analog_warped cache")
        restored_path = restored_root / f"restored_{spec.cache_stem}.npy"
        if not restored_path.exists():
            raise SystemExit(f"{restored_path} missing; build the teacher cache for {cid} first")
        restored = np.load(restored_path, mmap_mode="r")
        if args.flow_source == "clean":
            flow_array = clean
        elif args.flow_source == "noisy":
            noisy_path = Path(args.cache_root) / f"noisy_{spec.cache_stem}.npy"
            if not noisy_path.exists():
                noisy_path = Path(args.analog_cache_root) / f"noisy_{spec.cache_stem}.npy"
            flow_array = np.load(noisy_path, mmap_mode="r")
        else:
            flow_array = restored
        entry: dict = {
            "restored": {"path": str(restored_path), "sha256": sha256_file(restored_path)},
            "flow_source": args.flow_source,
            "neighbors": None,
            "keys": {},
        }
        if not args.keys_only:
            entry["neighbors"] = build_neighbors(
                clean.shape[0], restored, flow_array, out, spec.cache_stem, offsets,
                args.flow_scale, args.workers, scenes, args.force,
            )
        if not args.neighbors_only:
            for gop in gops:
                entry["keys"][str(gop)] = build_keys(
                    clean, restored, flow_array, out, spec.cache_stem, gop, args.flow_scale,
                    args.workers, scenes, args.force,
                )
        del restored
        summary["conditions"][cid] = entry

    previous = out / "summary.json"
    if previous.exists():
        try:
            prior = json.loads(previous.read_text(encoding="utf-8"))
            for cid, entry in prior.get("conditions", {}).items():
                summary["conditions"].setdefault(cid, entry)
        except Exception:  # noqa: BLE001
            pass
    summary["seconds"] = round(time.perf_counter() - started, 1)
    summary["complete"] = bool(scenes == 270)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "conditions": sorted(summary["conditions"]),
                      "seconds": summary["seconds"]}, indent=2))


if __name__ == "__main__":
    main()



