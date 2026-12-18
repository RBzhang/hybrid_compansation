r"""P0-A: build the isolated real-digital-reference cache namespace.

Structure under data/real_digital_reference_20261218/:

    digital/<digital_condition>.npy           (27,100,240,320) uint8 test-scene BMPs
    digital/<digital_condition>.json          source summary (bit_rate, A, sha256, files)
    test_bmp_sha256.csv.gz                    sha256 of every test-scene BMP used
    base/cache/clean.npy                       GT test scenes (evaluation only)
    base/cache/noisy_att_r300_a090.npy         analog noisy frames (att 300 kSPS / 90 dB)
    base/restored/restored_att_r300_a090.npy   U1 teacher-only prior (SFP raw24k)
    warped_ideal/                              GT-reference warped keys (L5/10/20) + analog neighbours
    refs/<digital_condition>/clean.npy         hardlink to digital/<...>.npy (builder input only)
    warped_measured/<digital_condition>/       measured-reference warped keys + hardlinked analog neighbours

The measured-reference keys are built by the *same* Farneback recipe and builder:
the flow is estimated from the U1 teacher-only prior target to the actual measured
digital BMP at that Key, and the BMP itself is warped.  The GT-reference ideal
cache is built from the clean GT array in a separate directory; the measured
keys never read that GT array.

Usage::

    python real_digital_build_caches.py --stage digital base ideal measured
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from real_digital_spec import (
    ANALOG_CONDITION,
    ANALOG_STEM,
    CONDITIONS,
    DATA,
    GT_ROOT,
    RAW_ROOT,
    REF_DESIGNS,
    RUN,
    SCENES,
)

SCENE_LIST = ",".join(str(scene) for scene in SCENES)
OFFSETS = "-3,-2,-1,1,2,3"
# gops per reference design: main 3 Mbps gets L5/10/20; low-rate and stress refs L10
REF_GOPS = {
    "digital_3Mbps_90dB": [5, 10, 20],
    "digital_1Mbps_90dB": [10],
    "digital_2Mbps_90dB": [10],
    "digital_4Mbps_90dB": [10],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_img(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (240, 320) or image.dtype != np.uint8:
        raise SystemExit(f"bad digital BMP: {path}: {None if image is None else (image.shape, image.dtype)}")
    return image


def stage_digital() -> None:
    started = time.perf_counter()
    digital = DATA / "digital"
    digital.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, rate_mbps, att in CONDITIONS:
        target = digital / f"{name}.npy"
        if target.exists():
            print("skip digital", name, flush=True)
            continue
        temporary = digital / f"{name}.tmp.npy"
        array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8,
                                          shape=(len(SCENES), 100, 240, 320))
        for local, scene in enumerate(SCENES):
            scene_dir = RAW_ROOT / name / f"{scene:03d}"
            for frame in range(100):
                bmp = scene_dir / f"{frame:08d}.bmp"
                array[local, frame] = read_img(bmp)
                rows.append((name, rate_mbps, att, f"{scene:03d}", frame, sha256_file(bmp)))
        array.flush()
        del array
        temporary.replace(target)
        summary = {
            "kind": "real_digital_reference_array",
            "condition": name, "bit_rate_mbps": rate_mbps, "attenuation_db": att,
            "shape": [len(SCENES), 100, 240, 320], "dtype": "uint8",
            "scene_list": SCENES,
            "source_root": str(RAW_ROOT / name),
            "source_pattern": "<scene>/<frame>.bmp",
            "npy_sha256": sha256_file(target),
            "note": "decoded BMP pixels of the real digital receive tree; test scenes 243-269 only; "
                    "GT is NOT substituted for any pixel",
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (digital / f"{name}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
        print("digital", name, summary["npy_sha256"][:12], f"{time.perf_counter()-started:.0f}s", flush=True)
    if rows:
        with gzip.open(DATA / "test_bmp_sha256.csv.gz", "wt", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["condition", "bit_rate_mbps", "attenuation_db", "scene", "frame", "bmp_sha256"])
            writer.writerows(rows)


def slice_copy(source: Path, target: Path, scenes=SCENES) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    array = np.load(source, mmap_mode="r")
    if array.ndim == 4 and array.shape[1:] == (100, 240, 320) and array.shape[0] >= 270:
        shape = (len(scenes), 100, 240, 320)
        out = np.lib.format.open_memmap(target, mode="w+", dtype=np.uint8, shape=shape)
        for position, scene in enumerate(scenes):
            out[position] = array[scene]
        out.flush()
        del out
    else:
        raise SystemExit(f"unexpected source shape {array.shape} for {source}")


def stage_base() -> None:
    cache = DATA / "base" / "cache"
    restored = DATA / "base" / "restored"
    cache.mkdir(parents=True, exist_ok=True)
    restored.mkdir(parents=True, exist_ok=True)
    target = cache / "clean.npy"
    if not target.exists():
        slice_copy(Path("data/multi_channel_cache/clean.npy"), target)
    target = cache / f"noisy_{ANALOG_STEM}.npy"
    if not target.exists():
        slice_copy(Path("data/multi_channel_cache") / f"noisy_{ANALOG_STEM}.npy", target)
    target = restored / f"restored_{ANALOG_STEM}.npy"
    if not target.exists():
        slice_copy(Path("data/multi_channel_restored_u1") / f"restored_{ANALOG_STEM}.npy", target)
    u1_summary = json.loads(Path("data/multi_channel_restored_u1/summary.json").read_text(encoding="utf-8"))
    (cache / "summary.json").write_text(json.dumps({
        "kind": "multi_channel_cache", "scene_list": SCENES, "scenes": len(SCENES),
        "conditions": [ANALOG_STEM],
        "note": "test-scene slice of data/multi_channel_cache for the real-digital round",
        "complete": True,
    }, indent=2), encoding="utf-8")
    (restored / "summary.json").write_text(json.dumps({
        "kind": "multi_channel_restored_cache", "teacher_only": True,
        "checkpoint_sha256": u1_summary.get("checkpoint_sha256"),
        "gop_for_metadata": 10, "scene_list": SCENES,
        "conditions": [ANALOG_CONDITION],
        "source": "test-scene slice of data/multi_channel_restored_u1 (U1 SFP raw 24k, frozen)",
        "complete": True,
    }, indent=2), encoding="utf-8")
    print("base ready", flush=True)


def run(cmd: list[str]) -> None:
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def stage_ideal() -> None:
    out = DATA / "warped_ideal"
    summary = out / "summary.json"
    if summary.exists():
        meta = json.loads(summary.read_text(encoding="utf-8"))
        if meta.get("complete") and meta.get("scene_list") == SCENES and \
                all(str(gop) in meta["conditions"].get(ANALOG_CONDITION, {}).get("keys", {}) for gop in (5, 10, 20)):
            print("skip ideal (complete)", flush=True)
            return
    run([sys.executable, "build_multi_channel_warped_cache.py",
         "--cache-root", str(DATA / "base" / "cache"),
         "--analog-cache-root", str(DATA / "base" / "cache"),
         "--restored-root", str(DATA / "base" / "restored"),
         "--out", str(out), "--conditions", ANALOG_CONDITION, "--gops", "5,10,20",
         "--offsets=" + OFFSETS, "--flow-scale", "0.5", "--flow-source", "restored",
         "--scene-list", SCENE_LIST, "--workers", "6"])


def stage_measured() -> None:
    ideal_summary = json.loads((DATA / "warped_ideal" / "summary.json").read_text(encoding="utf-8"))
    ideal_neighbors = ideal_summary["conditions"][ANALOG_CONDITION]["neighbors"]
    for name in REF_DESIGNS:
        ref_dir = DATA / "refs" / name
        ref_dir.mkdir(parents=True, exist_ok=True)
        src = DATA / "digital" / f"{name}.npy"
        dst = ref_dir / "clean.npy"
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        digital_summary = json.loads((DATA / "digital" / f"{name}.json").read_text(encoding="utf-8"))
        (ref_dir / "summary.json").write_text(json.dumps({
            "kind": "real_digital_reference_clean_input",
            "condition": name, "bit_rate_mbps": digital_summary["bit_rate_mbps"],
            "attenuation_db": digital_summary["attenuation_db"],
            "scene_list": SCENES, "source": str(src),
            "source_sha256": sha256_file(src), "note": "builder input: measured digital BMPs only",
        }, indent=2), encoding="utf-8")
        out = DATA / "warped_measured" / name
        out.mkdir(parents=True, exist_ok=True)
        gops = REF_GOPS[name]
        for gop in gops:
            key_file = out / f"warped_keys_{ANALOG_STEM}_gop{gop}.npy"
            existing_keys = {}
            if (out / "summary.json").exists():
                existing_keys = json.loads((out / "summary.json").read_text(encoding="utf-8")) \
                    ["conditions"][ANALOG_CONDITION].get("keys", {})
            if key_file.exists() and str(gop) in existing_keys:
                print("skip measured", name, "gop", gop, flush=True)
                continue
            run([sys.executable, "build_multi_channel_warped_cache.py",
                 "--cache-root", str(ref_dir), "--analog-cache-root", str(ref_dir),
                 "--restored-root", str(DATA / "base" / "restored"),
                 "--out", str(out), "--conditions", ANALOG_CONDITION, "--gops", str(gop),
                 "--offsets=" + OFFSETS, "--flow-scale", "0.5", "--flow-source", "restored",
                 "--scene-list", SCENE_LIST, "--workers", "6", "--keys-only"])
        # hardlink analog-only neighbours (teacher-prior warped; independent of the reference)
        neighbor_name = ideal_neighbors["file"]
        neighbor_target = out / neighbor_name
        if not neighbor_target.exists():
            try:
                os.link(DATA / "warped_ideal" / neighbor_name, neighbor_target)
            except OSError:
                shutil.copy2(DATA / "warped_ideal" / neighbor_name, neighbor_target)
        summary_path = out / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        entry = summary["conditions"][ANALOG_CONDITION]
        entry["neighbors"] = dict(ideal_neighbors)
        entry["neighbors"]["reused_from"] = "warped_ideal (analog-only teacher-prior warps)"
        entry["neighbors"]["reused_reason"] = "six analogue neighbour slots are pure analog prior content; " \
                                               "slots that collide with a reference time are replaced by the key cache at load time"
        entry["digital_reference"] = {
            "condition": name, "bit_rate_mbps": digital_summary["bit_rate_mbps"],
            "attenuation_db": digital_summary["attenuation_db"],
            "digital_array_sha256": digital_summary["npy_sha256"],
            "source_kind": "measured_digital_bmp",
        }
        summary["source_kind"] = "measured_digital_reference"
        summary["digital_reference_condition"] = name
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("measured ready", name, gops, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", nargs="+", default=["digital", "base", "ideal", "measured"],
                        choices=["digital", "base", "ideal", "measured"])
    args = parser.parse_args()
    if "digital" in args.stage:
        stage_digital()
    if "base" in args.stage:
        stage_base()
    if "ideal" in args.stage:
        stage_ideal()
    if "measured" in args.stage:
        stage_measured()
    print("done", args.stage)


if __name__ == "__main__":
    main()
