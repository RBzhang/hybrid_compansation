r"""D3: how reliable is the flow / how much does the flow source matter (§6 D3).

Three flow sources are compared on the same frames of the 0 / 80 / 90 dB conditions
(scenes 243-246, all non-reference frames at L=10):

* ``noisy``  -- Farneback estimated from the raw received frame (no model);
* ``prior``  -- from the teacher-only single-frame prior (the shipped recipe);
* ``clean``  -- from the GT target (oracle diagnostic, not deployable).

For each frame and each of its two digital Keys this measures the aligned Key PSNR,
the forward-backward consistency error (an occlusion proxy), and the fraction of
pixels above 1 px.  It then correlates, per frame, the aligned-Key PSNR with the
PRAF gain (from the committed per-frame dump) and with the prior error, which is
the question the task book asks: is the reference problem "alignment" or "the
reference simply has little correct high frequency left"?

Usage::

    python analyze_multi_channel_alignment.py `
      --dump runs/attenuation_300ksps_20261213/metrics/a1_test_l10.csv.gz `
      --restored-root data/multi_channel_restored `
      --out runs/attenuation_300ksps_20261213/metrics/alignment_a1.json
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import cv2
import numpy as np

from multi_channel_spec import FRAMES, HEIGHT, WIDTH, key_indices

SCENES = (243, 244, 245, 246)
CONDITIONS = ("att_r300_a000", "att_r300_a080", "att_r300_a090")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", default="data/multi_channel_cache")
    parser.add_argument("--restored-root", default="data/multi_channel_restored")
    parser.add_argument("--dump", default="runs/attenuation_300ksps_20261213/metrics/a1_test_l10.csv.gz")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--flow-scale", type=float, default=0.5)
    parser.add_argument("--out", required=True)
    parser.add_argument("--csv-out", default=None)
    return parser.parse_args()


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


def warp(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    grid_x, grid_y = np.meshgrid(
        np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32)
    )
    return cv2.remap(
        image, grid_x + flow[..., 0], grid_y + flow[..., 1],
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )


def warp_flow(flow: np.ndarray, other: np.ndarray) -> np.ndarray:
    grid_x, grid_y = np.meshgrid(
        np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32)
    )
    warped = np.stack([
        cv2.remap(other[..., index], grid_x + flow[..., 0], grid_y + flow[..., 1],
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for index in range(2)
    ], axis=-1)
    return warped


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())
    return 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-9))


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denominator = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denominator) if denominator > 0 else float("nan")


def load_gain(dump: Path, gop: int) -> dict[tuple[str, int, int], float]:
    """Per-frame PRAF-SFP PSNR gain from the committed per-frame dump."""
    values: dict[tuple[str, int, int], dict[str, float]] = {}
    with gzip.open(dump, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["gop"]) != gop:
                continue
            key = (row["condition_id"], int(row["scene"]), int(row["frame"]))
            values.setdefault(key, {})[row["method"]] = float(row["psnr"])
    return {
        key: pair["praf"] - pair["sfp"]
        for key, pair in values.items()
        if "praf" in pair and "sfp" in pair
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    clean = np.load(Path(args.cache_root) / "clean.npy", mmap_mode="r")
    gains = load_gain(Path(args.dump), args.gop)
    result = {
        "kind": "alignment_reliability",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "subset": {"scenes": list(SCENES),
                   "note": "test scenes 243-246, all non-reference frames at L=%d" % args.gop},
        "sources": {"noisy": "Farneback from the raw received frame",
                    "prior": "Farneback from the teacher-only single-frame prior (shipped)",
                    "clean": "Farneback from the GT target (oracle diagnostic, not deployable)"},
        "conditions": {},
    }
    rows: list[dict] = []
    for cid in CONDITIONS:
        condition_name = cid
        noisy = np.load(Path(args.cache_root) / f"noisy_{condition_name}.npy", mmap_mode="r")
        restored = np.load(Path(args.restored_root) / f"restored_{condition_name}.npy", mmap_mode="r")
        per_source: dict[str, dict[str, list]] = {
            source: {"key_psnr": [], "fb_error": [], "fb_fraction": [], "distance": [],
                     "gain": [], "prior_error": []}
            for source in ("noisy", "prior", "clean")
        }
        for scene in SCENES:
            for frame in range(FRAMES):
                if frame % args.gop == 0:
                    continue
                gt = np.asarray(clean[scene, frame], dtype=np.float32)
                sources = {
                    "noisy": np.asarray(noisy[scene, frame], dtype=np.float32),
                    "prior": np.asarray(restored[scene, frame], dtype=np.float32),
                    "clean": gt,
                }
                prior_error = float(np.abs(sources["prior"] - gt).mean())
                prev_key, next_key, next_valid = key_indices(frame, args.gop)
                gain = gains.get((cid, scene, frame))
                for slot, key_index in enumerate((prev_key, next_key)):
                    if slot == 1 and not next_valid:
                        continue
                    key = np.asarray(clean[scene, key_index], dtype=np.float32)
                    for source_name, source in sources.items():
                        flow = farneback(source, key, args.flow_scale)
                        aligned = warp(key, flow)
                        back = farneback(key, source, args.flow_scale)
                        fb_error = float(np.abs(flow + warp_flow(flow, back)).mean())
                        fb_fraction = float(
                            (np.abs(flow + warp_flow(flow, back)).sum(axis=-1) > 1.0).mean()
                        )
                        per_source[source_name]["key_psnr"].append(psnr(aligned, gt))
                        per_source[source_name]["fb_error"].append(fb_error)
                        per_source[source_name]["fb_fraction"].append(fb_fraction)
                        per_source[source_name]["distance"].append(abs(frame - key_index))
                        per_source[source_name]["gain"].append(gain if gain is not None else np.nan)
                        per_source[source_name]["prior_error"].append(prior_error)
        entry = {"attenuation_db": int(cid.split("_a")[-1]), "sources": {}}
        for source_name, data in per_source.items():
            key_psnr = np.asarray(data["key_psnr"])
            gain = np.asarray(data["gain"], dtype=np.float64)
            prior_error = np.asarray(data["prior_error"])
            entry["sources"][source_name] = {
                "pairs": int(key_psnr.size),
                "aligned_key_psnr_mean": float(key_psnr.mean()),
                "aligned_key_psnr_p5": float(np.percentile(key_psnr, 5)),
                "fb_error_mean_px": float(np.mean(data["fb_error"])),
                "fb_fraction_over_1px": float(np.mean(data["fb_fraction"])),
                "r_key_psnr_vs_gain": correlation(key_psnr[np.isfinite(gain)],
                                                 gain[np.isfinite(gain)]),
                "r_prior_error_vs_gain": correlation(prior_error[np.isfinite(gain)],
                                                     gain[np.isfinite(gain)]),
                "by_distance": {
                    str(distance): {
                        "pairs": int((np.asarray(data["distance"]) == distance).sum()),
                        "psnr": float(key_psnr[np.asarray(data["distance"]) == distance].mean())
                        if (np.asarray(data["distance"]) == distance).any() else None,
                    }
                    for distance in sorted(set(data["distance"]))
                },
            }
            rows.append({
                "condition_id": cid,
                "attenuation_db": entry["attenuation_db"],
                "source": source_name,
                "pairs": int(key_psnr.size),
                "aligned_key_psnr_mean": round(float(key_psnr.mean()), 3),
                "fb_error_mean_px": round(float(np.mean(data["fb_error"])), 4),
                "fb_fraction_over_1px": round(float(np.mean(data["fb_fraction"])), 4),
                "r_key_psnr_vs_gain": round(
                    entry["sources"][source_name]["r_key_psnr_vs_gain"], 4),
                "r_prior_error_vs_gain": round(
                    entry["sources"][source_name]["r_prior_error_vs_gain"], 4),
            })
        result["conditions"][cid] = entry
        print(f"{cid}: " + "  ".join(
            f"{source}: keyPSNR={entry['sources'][source]['aligned_key_psnr_mean']:.2f} "
            f"FB={entry['sources'][source]['fb_error_mean_px']:.3f}px "
            f"r(gain)={entry['sources'][source]['r_key_psnr_vs_gain']:.2f}"
            for source in ("noisy", "prior", "clean")
        ), flush=True)

    result["seconds"] = round(time.perf_counter() - started, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.csv_out:
        with open(args.csv_out, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"out": args.out, "seconds": result["seconds"]}))


if __name__ == "__main__":
    main()
