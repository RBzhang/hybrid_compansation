r"""Build uint8 memmap caches for the new multi-channel conditions.

Writes, under ``data/multi_channel_cache``::

    clean.npy                        (270, 100, 240, 320) uint8  -- GT PNG decode
    noisy_att_r300_a000.npy          (270, 100, 240, 320) uint8  -- 0 dB capture
    noisy_att_r300_a060.npy ... a090

The historical five pixel rates keep using ``data/analog_cache/noisy_<rate>.npy``
(byte-identical to the raw BMPs, verified by ``build_multi_channel_manifest.py``),
so nothing is duplicated for them.

Every array is written to ``*.tmp`` and moved into place only after all frames
decode with the expected 320x240 shape, so an interrupted run can never leave a
half-filled cache that looks complete.  ``summary.json`` records the manifest
hash, the source commit and per-array SHA-256 so downstream caches can pin their
provenance.

Run::

    python build_multi_channel_cache.py --out data/multi_channel_cache `
        --manifest runs/attenuation_300ksps_20261213/manifest.csv.gz
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from multi_channel_probe import decode_scene_job, sha256_hex
from multi_channel_spec import ATT_CONDITIONS, FRAMES, GT_ROOT, HEIGHT, WIDTH, condition

SHAPE = (270, FRAMES, HEIGHT, WIDTH)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/multi_channel_cache")
    parser.add_argument("--manifest", default="runs/attenuation_300ksps_20261213/manifest.csv.gz")
    parser.add_argument("--conditions", default="", help="comma-separated condition_ids; default = all new att conditions")
    parser.add_argument("--include-clean", action="store_true", help="also rebuild clean.npy from the GT PNGs")
    parser.add_argument("--workers", type=int, default=max(4, (os.cpu_count() or 8) // 2))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def decode_u8(path: str) -> np.ndarray:
    import cv2

    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cv2 failed to decode {path}")
    if image.ndim == 3:
        image = image[..., 0]
    if image.dtype != np.uint8:
        raise ValueError(f"{path}: dtype {image.dtype}, expected uint8")
    if image.shape != (HEIGHT, WIDTH):
        raise ValueError(f"{path}: shape {image.shape}, expected {(HEIGHT, WIDTH)}")
    return image


def build_array(name: str, source_root: Path, ext: str, out: Path, workers: int, force: bool) -> dict:
    target = out / f"{name}.npy"
    if target.exists() and not force:
        array = np.load(target, mmap_mode="r")
        if array.shape != SHAPE:
            raise ValueError(f"{target}: shape {array.shape} != {SHAPE}; use --force")
        print(f"skip {target.name} (exists, shape ok)", flush=True)
        return {"path": str(target), "sha256": sha256_hex(target),
                "bytes": target.stat().st_size, "reused": True}
    temporary = out / f"{name}.tmp.npy"
    if temporary.exists():
        temporary.unlink()
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=SHAPE)
    del array
    started = time.perf_counter()
    scene_hashes: dict[int, str] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(str(temporary), scene, str(source_root), ext) for scene in range(270)]
        for index, (scene, scene_hash) in enumerate(pool.map(decode_scene_job, jobs, chunksize=1)):
            scene_hashes[scene] = scene_hash
            if (index + 1) % 30 == 0:
                print(f"  {name}: {index + 1}/270 scenes "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    check = np.load(temporary, mmap_mode="r")
    if check.shape != SHAPE:
        raise ValueError(f"{temporary}: shape {check.shape} != {SHAPE}")
    del check
    if target.exists():
        target.unlink()
    temporary.replace(target)
    print(f"wrote {target} in {time.perf_counter() - started:.0f}s", flush=True)
    return {
        "path": str(target),
        "sha256": sha256_hex(target),
        "bytes": target.stat().st_size,
        "reused": False,
        "seconds": round(time.perf_counter() - started, 1),
        "scene_hash_sample": {str(key): value for key, value in sorted(scene_hashes.items())[:5]},
    }


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest)
    if not manifest.exists():
        raise FileNotFoundError(
            f"{manifest} missing; run build_multi_channel_manifest.py first (P0 hard gate)"
        )
    condition_ids = (
        tuple(part.strip() for part in args.conditions.split(",") if part.strip())
        or ATT_CONDITIONS
    )
    for cid in condition_ids:
        if condition(cid).family != "att":
            raise ValueError(f"{cid} is not a new attenuation condition; old rates stay in data/analog_cache")
    audit_path = Path("runs/attenuation_300ksps_20261213/audit/dataset_audit.json")
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("status") != "pass":
            raise SystemExit(
                f"dataset audit status is {audit.get('status')!r}, refusing to build caches; "
                "fix the audit first (fail closed)"
            )
        print(f"dataset audit: pass ({audit['manifest_rows']} records)", flush=True)
    else:
        raise SystemExit(f"{audit_path} missing; the dataset must be audited before caching")

    summary = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_commit": git_commit(),
        "manifest": {"path": str(manifest), "sha256": sha256_hex(manifest)},
        "audit": {"path": str(audit_path), "sha256": sha256_hex(audit_path)},
        "shape": list(SHAPE),
        "dtype": "uint8",
        "arrays": {},
    }
    if args.include_clean:
        summary["arrays"]["clean"] = build_array("clean", GT_ROOT, ".png", out, args.workers, args.force)
    for cid in condition_ids:
        spec = condition(cid)
        summary["arrays"][cid] = build_array(
            f"noisy_{spec.cache_stem}", spec.image_root, spec.image_ext, out, args.workers, args.force
        )
    previous = out / "summary.json"
    if previous.exists():
        try:
            prior = json.loads(previous.read_text(encoding="utf-8"))
            for key, value in prior.get("arrays", {}).items():
                summary["arrays"].setdefault(key, value)
        except Exception:  # noqa: BLE001
            pass
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "arrays": sorted(summary["arrays"])}, indent=2))


if __name__ == "__main__":
    main()

