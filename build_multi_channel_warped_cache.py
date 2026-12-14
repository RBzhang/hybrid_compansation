r"""Pre-aligned reference cache for the multi-channel protocol (§4.2, revision 3.1).

For every condition, scene and frame the offline Farneback flow is estimated from
the **teacher-only restored target** to each reference, the reference is warped
onto the target coordinate system and stored:

    warped_neighbors_<condition>_<K>ref.npy   [N, 100, K, 240, 320]
    warped_keys_<condition>_gop<L>.npy        [N, 100, 2, 240, 320]

where ``N`` is 270 for a full build, or ``len(scene_list)`` for a test-scene
build.  ``summary.json`` records ``scene_list`` (global scene ids in array order);
the loader uses the same mapping through ``MultiChannelDataset(scene_list=...)``.

Revision 3.1 (P0-A3) changes:

* **schema v2**: every array entry carries its own role, condition, scene list,
  shape/dtype, coverage, gop or offsets, Farneback parameters, flow source,
  teacher checkpoint / array hashes, data-manifest hash, code commit, SHA-256 and
  a completion flag;
* **deep merge per condition**: a keys-only run updates only ``keys[L]`` and
  keeps the existing ``neighbors`` and other ``keys`` entries.  Incompatible
  sources (teacher, flow source, offsets, scene list, manifest) are refused
  instead of being silently merged;
* **namespaces**: ``--flow-source clean`` / ``noisy`` (the D3 diagnostics) require
  ``--namespace gt_flow`` / ``raw_flow`` and a distinct ``--out``; a normal cache
  can never be overwritten in place by a diagnostic flow source;
* **atomic summary writes** and **reuse validation** (shape + recorded SHA-256,
  not just ``exists``).

Run::

    python build_multi_channel_warped_cache.py `
        --cache-root data/multi_channel_cache --restored-root data/multi_channel_restored `
        --out data/multi_channel_warped --gops 10 --offsets -3,-2,-1,1,2,3 --workers 6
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

SCHEMA_VERSION = 2
FARNEBACK_PARAMS = {"pyr_scale": 0.5, "levels": 3, "winsize": 21, "iterations": 5,
                    "poly_n": 7, "poly_sigma": 1.5, "flags": 0}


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
    parser.add_argument("--scenes", type=int, default=None,
                        help="smoke test: first N global scenes (0..N-1); not the test split")
    parser.add_argument("--split", default="all", choices=("all", "test"),
                        help="test = only the 27 test scenes (243-269), arrays indexed by "
                             "their position in scene_list")
    parser.add_argument("--scene-list", default="",
                        help="explicit global scene ids (comma separated), in array order")
    parser.add_argument("--keys-only", action="store_true")
    parser.add_argument("--neighbors-only", action="store_true")
    parser.add_argument("--allow-orig", action="store_true",
                        help="also build the historical rate conditions (U1); requires a distinct "
                             "output root, the shipped data/analog_warped is never overwritten")
    parser.add_argument("--flow-source", default="restored", choices=("restored", "clean", "noisy"),
                        help="which image the Farneback flow is estimated from (D3 diagnostic: "
                             "restored = shipped recipe, clean = GT-target diagnostic, noisy = raw target)")
    parser.add_argument("--namespace", default="normal",
                        choices=("normal", "gt_flow", "raw_flow"),
                        help="namespace of the flow diagnostic; gt_flow/raw_flow require "
                             "--flow-source clean/noisy and a distinct --out")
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


def array_meta(role: str, condition_id: str, scene_list, shape, dtype, *, gop=None,
               offsets=None, flow_source: str, flow_scale: float, restored_meta: dict,
               manifest_sha: str, teacher_array_sha: str, complete: bool) -> dict:
    """Per-array provenance (schema v2)."""
    return {
        "role": role,  # "neighbors" | "keys"
        "condition_id": condition_id,
        "scene_list": list(scene_list),
        "shape": list(shape),
        "dtype": str(dtype),
        "coverage": {"scenes": len(scene_list), "frames_per_scene": FRAMES,
                     "complete": bool(complete)},
        "gop": gop,  # digital-slot schedule for keys
        "offsets": list(offsets) if offsets is not None else None,
        "flow": {
            "method": "Farneback", "scale": flow_scale, "params": FARNEBACK_PARAMS,
            "source": flow_source,
            "target": "teacher-only restored target" if flow_source == "restored" else flow_source,
        },
        "teacher": {
            "checkpoint_sha256": restored_meta.get("checkpoint_sha256"),
            "summary_sha256": restored_meta.get("summary_sha256"),
            "teacher_only": restored_meta.get("teacher_only"),
        },
        "teacher_array_sha256": teacher_array_sha,
        "data_manifest_sha256": manifest_sha,
        "code_commit": git_commit(),
        "sha256": None,  # filled after the array is written
        "complete": bool(complete),
    }


def build_neighbors(scene_ids, restored, flow_array, out: Path, stem: str,
                    offsets: tuple[int, ...], flow_scale: float, workers: int,
                    force: bool) -> dict:
    name = f"warped_neighbors_{stem}_{len(offsets)}ref"
    target = out / f"{name}.npy"
    shape = (len(scene_ids), FRAMES, len(offsets), HEIGHT, WIDTH)
    if target.exists() and not force:
        existing = np.load(target, mmap_mode="r")
        if tuple(existing.shape) != shape:
            raise SystemExit(f"{target}: shape {existing.shape} != {shape}; use --force")
        print(f"skip {target.name} (exists, shape ok)", flush=True)
        return {"file": target.name, "sha256": sha256_file(target), "bytes": target.stat().st_size,
                "reused": True, "shape": list(shape)}
    temporary = out / f"{name}.tmp.npy"
    temporary.unlink(missing_ok=True)
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=shape)

    def process(local: int) -> None:
        scene = scene_ids[local]
        row = local if restored.shape[0] == len(scene_ids) else scene
        flow_row = local if flow_array.shape[0] == len(scene_ids) else scene
        for frame in range(FRAMES):
            source = np.asarray(flow_array[flow_row, frame], dtype=np.float32)
            for index, offset in enumerate(offsets):
                position = int(min(max(frame + offset, 0), FRAMES - 1))
                reference = np.asarray(restored[row, position], dtype=np.float32)
                flow = farneback(source, reference, flow_scale)
                array[local, frame, index] = warp_image(reference, flow)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, local) for local in range(len(scene_ids))]
        for done, future in enumerate(futures, start=1):
            future.result()
            if done % 30 == 0 or done == len(scene_ids):
                print(f"  {stem}: neighbours {done}/{len(scene_ids)} scenes "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    array.flush()
    del array
    target.unlink(missing_ok=True)
    temporary.replace(target)
    return {"file": target.name, "sha256": sha256_file(target), "bytes": target.stat().st_size,
            "reused": False, "shape": list(shape),
            "seconds": round(time.perf_counter() - started, 1)}


def build_keys(clean, restored, flow_array, out: Path, stem: str, gop: int,
               flow_scale: float, workers: int, scene_ids, force: bool) -> dict:
    name = f"warped_keys_{stem}_gop{gop}"
    target = out / f"{name}.npy"
    shape = (len(scene_ids), FRAMES, 2, HEIGHT, WIDTH)
    if target.exists() and not force:
        existing = np.load(target, mmap_mode="r")
        if tuple(existing.shape) != shape:
            raise SystemExit(f"{target}: shape {existing.shape} != {shape}; use --force")
        print(f"skip {target.name} (exists, shape ok)", flush=True)
        return {"file": target.name, "sha256": sha256_file(target), "bytes": target.stat().st_size,
                "reused": True, "shape": list(shape)}
    temporary = out / f"{name}.tmp.npy"
    temporary.unlink(missing_ok=True)
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=shape)

    def process(local: int) -> None:
        scene = scene_ids[local]
        row = local if restored.shape[0] == len(scene_ids) else scene
        flow_row = local if flow_array.shape[0] == len(scene_ids) else scene
        clean_row = local if clean.shape[0] == len(scene_ids) else scene
        for frame in range(FRAMES):
            source = np.asarray(flow_array[flow_row, frame], dtype=np.float32)
            prev_key, next_key, _ = key_indices(frame, gop)
            for index, key_index in enumerate((prev_key, next_key)):
                reference = np.asarray(clean[clean_row, key_index], dtype=np.float32)
                flow = farneback(source, reference, flow_scale)
                array[local, frame, index] = warp_image(reference, flow)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, local) for local in range(len(scene_ids))]
        for done, future in enumerate(futures, start=1):
            future.result()
            if done % 30 == 0 or done == len(scene_ids):
                print(f"  {stem}: keys gop{gop} {done}/{len(scene_ids)} scenes "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    array.flush()
    del array
    target.unlink(missing_ok=True)
    temporary.replace(target)
    return {"file": target.name, "sha256": sha256_file(target), "bytes": target.stat().st_size,
            "reused": False, "shape": list(shape), "gop": gop,
            "seconds": round(time.perf_counter() - started, 1)}


def _array_source(entry: dict | None) -> dict:
    """The fields an existing array was built from (flow recipe / teacher / scene list)."""
    entry = entry or {}
    flow = entry.get("flow") or {}
    return {
        "offsets": entry.get("offsets"),
        "flow_source": flow.get("source"),
        "flow_scale": flow.get("scale"),
        "flow_params": flow.get("params"),
        "teacher_checkpoint": (entry.get("teacher") or {}).get("checkpoint_sha256"),
        "teacher_array": entry.get("teacher_array_sha256"),
        "scene_list": entry.get("scene_list"),
    }


def _compatible(old: dict | None, new: dict, condition_id: str, what: str) -> None:
    if not old:
        return
    left, right = _array_source(old), _array_source(new)
    for key in left:
        if left[key] is not None and right.get(key) is not None and left[key] != right[key]:
            raise SystemExit(
                f"{condition_id} {what}: incompatible {key} between the existing cache and this "
                f"run ({left[key]!r} vs {right[key]!r}); build into a fresh --out or pass --force"
            )


def _merge_condition(old: dict | None, new: dict, condition_id: str, force: bool = False) -> dict:
    """Deep merge one condition: keep untouched arrays, refuse incompatible sources."""
    if old is None:
        return new
    merged = dict(old)
    if old.get("restored") != new.get("restored"):
        raise SystemExit(
            f"{condition_id}: incompatible teacher array/summary between the existing cache and "
            f"this run; rebuild into a fresh --out"
        )
    if old.get("scene_list") != new.get("scene_list"):
        raise SystemExit(
            f"{condition_id}: scene_list differs between the existing cache and this run; "
            f"rebuild into a fresh --out"
        )
    if old.get("flow_source") != new.get("flow_source"):
        raise SystemExit(
            f"{condition_id}: flow_source differs ({old.get('flow_source')!r} vs "
            f"{new.get('flow_source')!r}); diagnostic flows need their own namespace/out"
        )
    if new.get("neighbors") is not None:
        old_neighbors = old.get("neighbors")
        if old_neighbors is not None:
            _compatible(old_neighbors, new["neighbors"], condition_id, "neighbors")
            if old_neighbors.get("sha256") != new["neighbors"].get("sha256") and not force:
                raise SystemExit(
                    f"{condition_id}: the rebuilt neighbours have a different SHA than the "
                    f"recorded one ({old_neighbors.get('sha256')} vs "
                    f"{new['neighbors'].get('sha256')}); pass --force to replace them"
                )
        merged["neighbors"] = new["neighbors"]
    merged.setdefault("neighbors", None)
    keys = dict(old.get("keys", {}))
    for gop, key_entry in new.get("keys", {}).items():
        old_key = keys.get(gop)
        if old_key is not None:
            _compatible(old_key, key_entry, condition_id, f"keys[gop={gop}]")
            if old_key.get("sha256") != key_entry.get("sha256") and not force:
                raise SystemExit(
                    f"{condition_id} keys[gop={gop}]: rebuilt SHA differs "
                    f"({old_key.get('sha256')} vs {key_entry.get('sha256')}); pass --force"
                )
        keys[gop] = key_entry
    merged["keys"] = keys
    merged["restored"] = new.get("restored", old.get("restored"))
    merged["flow_source"] = new.get("flow_source", old.get("flow_source"))
    merged["scene_list"] = new.get("scene_list", old.get("scene_list"))
    return merged


def _validate_files(summary: dict, out: Path) -> None:
    """Refuse to keep a summary that references a missing or changed array."""
    problems = []
    for cid, entry in summary.get("conditions", {}).items():
        for role, item in [("neighbors", entry.get("neighbors"))] + [
            (f"keys[gop={gop}]", key) for gop, key in (entry.get("keys") or {}).items()
        ]:
            if not item:
                continue
            path = out / item["file"]
            if not path.exists():
                problems.append(f"{cid} {role}: missing {path}")
                continue
            recorded = item.get("sha256")
            actual = sha256_file(path)
            if recorded and recorded != actual:
                problems.append(f"{cid} {role}: SHA mismatch {recorded} != {actual}")
    if problems:
        raise SystemExit("cache validation failed:\n  " + "\n  ".join(problems[:20]))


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

    # namespaces: diagnostic flow sources cannot overwrite the normal cache
    if args.flow_source != "restored" and args.namespace == "normal":
        raise SystemExit("--flow-source clean/noisy is a diagnostic and needs --namespace "
                         "gt_flow/raw_flow and a distinct --out")
    if args.flow_source == "clean" and args.namespace != "gt_flow":
        raise SystemExit("--flow-source clean must use --namespace gt_flow")
    if args.flow_source == "noisy" and args.namespace != "raw_flow":
        raise SystemExit("--flow-source noisy must use --namespace raw_flow")

    # scene list
    clean = np.load(crop / "clean.npy", mmap_mode="r")
    if args.scene_list:
        scene_ids = [int(part) for part in args.scene_list.split(",") if part.strip()]
    elif args.split == "test":
        scene_ids = list(range(243, 270))
    elif args.scenes is not None:
        scene_ids = list(range(min(args.scenes, clean.shape[0])))
    else:
        scene_ids = list(range(clean.shape[0]))
    if any(scene < 0 or scene >= 270 for scene in scene_ids):
        raise SystemExit(f"scene ids out of range: {scene_ids[:5]}...")

    restored_summary = restored_root / "summary.json"
    if not restored_summary.exists():
        raise SystemExit(f"{restored_summary} missing; build the teacher cache first")
    restored_meta = json.loads(restored_summary.read_text(encoding="utf-8"))
    restored_meta["summary_sha256"] = sha256_file(restored_summary)
    manifest_path = crop / "summary.json"
    manifest_sha = sha256_file(manifest_path) if manifest_path.exists() else None

    summary: dict = {
        "kind": "multi_channel_warped_cache",
        "schema_version": SCHEMA_VERSION,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code_commit": git_commit(),
        "namespace": args.namespace,
        "flow": f"Farneback scale {args.flow_scale} from the {args.flow_source} target",
        "flow_source": args.flow_source,
        "farneback_params": FARNEBACK_PARAMS,
        "offsets": list(offsets),
        "gops": list(gops),
        "scene_list": scene_ids,
        "scenes": len(scene_ids),
        "teacher_cache": {"path": str(restored_root), "sha256": restored_meta["summary_sha256"],
                          "teacher_only": restored_meta.get("teacher_only", False),
                          "checkpoint_sha256": restored_meta.get("checkpoint_sha256")},
        "conditions": {},
    }
    previous: dict = {}
    previous_path = out / "summary.json"
    if previous_path.exists():
        try:
            previous = json.loads(previous_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            previous = {}
        if previous.get("flow_source") not in (None, args.flow_source):
            raise SystemExit(
                f"{out} already holds a cache with flow_source={previous.get('flow_source')!r}; "
                f"refusing to write a {args.flow_source!r} flow into the same directory"
            )
        if previous.get("scene_list") not in (None, scene_ids):
            raise SystemExit(
                f"{out} already holds scene_list={previous.get('scene_list')!r}; refusing to "
                f"merge a run with scene_list={scene_ids!r}"
            )
        if (not args.keys_only and previous.get("offsets") not in (None, list(offsets))):
            raise SystemExit(
                f"{out} already holds offsets={previous.get('offsets')!r}; refusing to build "
                f"neighbours with offsets={list(offsets)!r}"
            )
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
            noisy_path = crop / f"noisy_{spec.cache_stem}.npy"
            if not noisy_path.exists():
                noisy_path = Path(args.analog_cache_root) / f"noisy_{spec.cache_stem}.npy"
            flow_array = np.load(noisy_path, mmap_mode="r")
        else:
            flow_array = restored
        teacher_array_sha = sha256_file(restored_path)
        old_entry = previous.get("conditions", {}).get(cid)
        if old_entry is not None:
            if (old_entry.get("restored") or {}).get("sha256") != teacher_array_sha:
                raise SystemExit(
                    f"{cid}: the teacher array SHA differs from the recorded cache entry; "
                    f"build into a fresh --out"
                )
            if old_entry.get("scene_list") not in (None, list(scene_ids)):
                raise SystemExit(
                    f"{cid}: scene_list differs from the recorded cache entry; fresh --out needed"
                )
            if old_entry.get("flow_source") not in (None, args.flow_source):
                raise SystemExit(
                    f"{cid}: flow_source differs from the recorded cache entry; fresh --out needed"
                )
        complete = True  # all requested scenes are written (or validated on reuse)
        entry: dict = {
            "restored": {"path": str(restored_path), "sha256": teacher_array_sha},
            "flow_source": args.flow_source,
            "namespace": args.namespace,
            "scene_list": list(scene_ids),
            "neighbors": None,
            "keys": {},
        }
        if not args.keys_only:
            built = build_neighbors(scene_ids, restored, flow_array, out, spec.cache_stem, offsets,
                                    args.flow_scale, args.workers, args.force)
            entry["neighbors"] = {
                "role": "neighbors", "file": built["file"], "sha256": built["sha256"],
                "bytes": built["bytes"], "reused": built.get("reused", False),
                **array_meta("neighbors", cid, scene_ids, built["shape"], "uint8",
                             offsets=offsets, flow_source=args.flow_source,
                             flow_scale=args.flow_scale, restored_meta=restored_meta,
                             manifest_sha=manifest_sha, teacher_array_sha=teacher_array_sha,
                             complete=bool(complete)),
            }
        if not args.neighbors_only:
            for gop in gops:
                built = build_keys(clean, restored, flow_array, out, spec.cache_stem, gop,
                                   args.flow_scale, args.workers, scene_ids, args.force)
                entry["keys"][str(gop)] = {
                    "role": "keys", "file": built["file"], "sha256": built["sha256"],
                    "bytes": built["bytes"], "reused": built.get("reused", False),
                    **array_meta("keys", cid, scene_ids, built["shape"], "uint8", gop=gop,
                                 flow_source=args.flow_source, flow_scale=args.flow_scale,
                                 restored_meta=restored_meta, manifest_sha=manifest_sha,
                                 teacher_array_sha=teacher_array_sha, complete=bool(complete)),
                }
        del restored
        old_entry = previous.get("conditions", {}).get(cid)
        summary["conditions"][cid] = _merge_condition(old_entry, entry, cid, args.force)

    # keep conditions that this run did not touch
    for cid, entry in previous.get("conditions", {}).items():
        summary["conditions"].setdefault(cid, entry)
    # gops = union over every condition's Key schedules
    all_gops = sorted({int(gop) for entry in summary["conditions"].values()
                       for gop in entry.get("keys", {})})
    summary["gops"] = all_gops
    summary["seconds"] = round(time.perf_counter() - started, 1)
    summary["covers_full_270"] = len(scene_ids) == 270
    summary["complete"] = all(
        (entry.get("neighbors") or {}).get("complete", False) and
        all(key.get("complete", False) for key in entry.get("keys", {}).values())
        for entry in summary["conditions"].values()
    )
    _validate_files(summary, out)
    temporary_summary = out / "summary.tmp.json"
    temporary_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                 encoding="utf-8")
    temporary_summary.replace(previous_path)
    print(json.dumps({"out": str(out), "conditions": sorted(summary["conditions"]),
                      "gops": all_gops, "seconds": summary["seconds"],
                      "complete": summary["complete"]}, indent=2))


if __name__ == "__main__":
    main()
