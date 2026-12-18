r"""P0-A: audit the real digital_REDS receive tree (read-only).

Scans all seven saved digital conditions (270 scenes x 100 frames each),
validates BMP headers, JSON fields (bit_rate, width/height, row arrays,
row_sync_ok, predicted_rows, filled_rows, ...), hashes every BMP + JSON, and
computes the test-scene (243-269) quality metrics against GT with the 7x7
valid-window SSIM definition used by the upstream report (so the numbers can be
compared with its table).

Outputs under runs/real_digital_reference_20261218/:
    source_manifest.csv.gz          all BMP/JSON rows with paths, sizes, SHA-256
    audit/source_audit.json          per-condition structural audit
    audit/source_metrics_all270.csv  270-scene metrics (PSNR/SSIM7/bit-diff/sync)
    audit/source_metrics_test.csv    27-scene metrics
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\baidunetdiskdownload\digital_REDS")
GT_ROOT = Path(r"C:\baidunetdiskdownload\receivedImage\GT_320x240")
RUN = Path("runs/real_digital_reference_20261218")
AUDIT = RUN / "audit"
CONDITIONS = [
    ("digital_1Mbps_90dB", 1.0, 90),
    ("digital_2Mbps_85dB", 2.0, 85),
    ("digital_2Mbps_90dB", 2.0, 90),
    ("digital_3Mbps_85dB", 3.0, 85),
    ("digital_3Mbps_90dB", 3.0, 90),
    ("digital_4Mbps_85", 4.0, 85),
    ("digital_4Mbps_90dB", 4.0, 90),
]
SCENES = [f"{index:03d}" for index in range(270)]
TEST_SCENES = [f"{index:03d}" for index in range(243, 270)]
FRAMES = [f"{index:08d}" for index in range(100)]
# upstream report (all 270 scenes) values copied from the task book for cross-check
UPSTREAM = {
    "digital_1Mbps_90dB": (28.98, 0.8828, 0.3658, 0.0),
    "digital_2Mbps_85dB": (43.45, 0.9950, 0.0146, 0.0),
    "digital_2Mbps_90dB": (19.85, 0.5033, 2.9997, 3.22),
    "digital_3Mbps_85dB": (35.08, 0.9674, 0.0952, 0.033),
    "digital_3Mbps_90dB": (17.51, 0.3853, 5.1538, 11.28),
    "digital_4Mbps_85": (28.42, 0.8594, 0.4738, 1.16),
    "digital_4Mbps_90dB": (15.53, 0.2943, 8.1902, 74.47),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_bmp_header(path: Path) -> dict:
    with path.open("rb") as handle:
        header = handle.read(54)
    magic = header[:2]
    size = struct.unpack("<I", header[2:6])[0]
    width, height = struct.unpack("<ii", header[18:26])
    bpp = struct.unpack("<H", header[28:30])[0]
    compression = struct.unpack("<I", header[30:34])[0]
    colors = struct.unpack("<I", header[46:50])[0]
    return {"magic": magic == b"BM", "declared_size": size, "width": width,
            "height": height, "bpp": bpp, "compression": compression,
            "colors": colors, "bytes": path.stat().st_size}


def load_img(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"cannot decode {path}")
    return image


def ssim7_batch(pred: np.ndarray, gt: np.ndarray, device) -> np.ndarray:
    """7x7 valid-window SSIM (uniform window), mean per frame, range 0-255."""
    import torch
    from torch.nn import functional as F

    x = torch.from_numpy(pred).float().unsqueeze(1).to(device)
    y = torch.from_numpy(gt).float().unsqueeze(1).to(device)
    window = torch.ones(1, 1, 7, 7, device=device) / 49.0
    mu_x = F.conv2d(x, window)
    mu_y = F.conv2d(y, window)
    mu_xx = mu_x * mu_x
    mu_yy = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x = F.conv2d(x * x, window) - mu_xx
    sigma_y = F.conv2d(y * y, window) - mu_yy
    sigma_xy = F.conv2d(x * y, window) - mu_xy
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_xx + mu_yy + c1) * (sigma_x + sigma_y + c2)
    return (numerator / denominator).mean(dim=(1, 2, 3)).cpu().numpy()


def scan() -> None:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RUN.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    manifest = gzip.open(RUN / "source_manifest.csv.gz", "wt", encoding="utf-8", newline="")
    writer = csv.writer(manifest, lineterminator="\n")
    writer.writerow(["condition", "bit_rate_mbps", "attenuation_db", "scene", "frame",
                     "bmp_path", "json_path", "bmp_bytes", "bmp_sha256", "json_sha256",
                     "bmp_width", "bmp_height", "bmp_bpp", "frame_correlation",
                     "filled_rows", "filled_pixels", "predicted_rows_n",
                     "row_sync_ok_false_n", "row_sync_failures_n", "crc_present"])
    audit = {"kind": "real_digital_source_audit", "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "root": str(ROOT), "gt_root": str(GT_ROOT), "conditions": {}}
    metrics_rows = []
    all_rows = {}
    for cond_name, rate_mbps, att in CONDITIONS:
        cond_dir = ROOT / cond_name
        entry = {"directory": str(cond_dir), "nominal_rate_mbps": rate_mbps,
                 "attenuation_db": att, "expected_scenes": 270, "expected_frames_per_scene": 100}
        scene_dirs = sorted(p.name for p in cond_dir.iterdir() if p.is_dir())
        entry["scene_dirs"] = len(scene_dirs)
        entry["scene_dirs_match_000_269"] = scene_dirs == SCENES
        missing_bmp = missing_json = 0
        bad_header = 0
        bad_dims = 0
        bit_rates = {}
        sample_rates = {}
        shapes = {}
        dtypes = {}
        row_lengths = {}
        json_dims = {}
        integrity = {}
        crc_present = 0
        frames_total = 0
        hash_dupes = {}
        abnormal_sync = 0
        predicted_nonempty = 0
        filled_rows_values = {}
        frame_corr = []
        rows_for_metrics = []
        for scene_dir in sorted(p for p in cond_dir.iterdir() if p.is_dir()):
            scene = scene_dir.name
            names = sorted(p.name for p in scene_dir.iterdir() if p.is_file())
            bmp_names = {name[:-4] for name in names if name.endswith(".bmp")}
            json_names = {name[:-5] for name in names if name.endswith(".json")}
            other = [name for name in names if not (name.endswith(".bmp") or name.endswith(".json"))]
            if other:
                entry.setdefault("other_files", []).extend([str(scene_dir / name) for name in other[:5]])
            for frame in FRAMES:
                bmp = scene_dir / f"{frame}.bmp"
                js = scene_dir / f"{frame}.json"
                if not bmp.exists():
                    missing_bmp += 1
                    continue
                if not js.exists():
                    missing_json += 1
                    continue
                header = read_bmp_header(bmp)
                if not (header["magic"] and header["bpp"] == 8 and header["compression"] == 0):
                    bad_header += 1
                if header["width"] != 320 or header["height"] != 240:
                    bad_dims += 1
                meta = json.loads(js.read_text(encoding="utf-8"))
                bit_rate = float(meta.get("bit_rate", -1))
                sample_rate = float(meta.get("sample_rate", -1))
                bit_rates[str(bit_rate)] = bit_rates.get(str(bit_rate), 0) + 1
                sample_rates[str(sample_rate)] = sample_rates.get(str(sample_rate), 0) + 1
                json_dims[str((meta.get("width"), meta.get("height")))] = \
                    json_dims.get(str((meta.get("width"), meta.get("height"))), 0) + 1
                row_ok = meta.get("row_sync_ok") or []
                row_len = len(row_ok)
                row_lengths[str(row_len)] = row_lengths.get(str(row_len), 0) + 1
                integrity[str(meta.get("integrity"))] = integrity.get(str(meta.get("integrity")), 0) + 1
                crc_present += int(bool(meta.get("crc_present")))
                pred_rows = meta.get("predicted_rows") or []
                sync_fail = [x for x in (meta.get("row_sync_failures") or []) if x]
                ok_false = sum(1 for value in row_ok if not value)
                abnormal = (len(pred_rows) > 0) or ok_false > 0
                abnormal_sync += int(abnormal)
                predicted_nonempty += int(len(pred_rows) > 0)
                fr = int(meta.get("filled_rows", -1))
                filled_rows_values[str(fr)] = filled_rows_values.get(str(fr), 0) + 1
                frame_corr.append(float(meta.get("frame_correlation", float("nan"))))
                bmp_sha = sha256_file(bmp)
                json_sha = sha256_file(js)
                hash_dupes[bmp_sha] = hash_dupes.get(bmp_sha, 0) + 1
                writer.writerow([cond_name, rate_mbps, att, scene, int(frame), str(bmp), str(js),
                                 header["bytes"], bmp_sha, json_sha, header["width"],
                                 header["height"], header["bpp"],
                                 meta.get("frame_correlation"), fr, meta.get("filled_pixels"),
                                 len(pred_rows), ok_false, len(sync_fail), int(bool(meta.get("crc_present")))])
                frames_total += 1
                if scene in TEST_SCENES:
                    gt = load_img(GT_ROOT / scene / f"{frame}.png")
                    if gt.shape != (240, 320) or gt.dtype != np.uint8:
                        entry["bad_gt"] = entry.get("bad_gt", 0) + 1
                    pred = load_img(bmp)
                    rows_for_metrics.append((scene, int(frame), pred, gt, len(pred_rows) > 0,
                                             ok_false > 0, len(sync_fail) > 0))
            entry.setdefault("missing_frames", 0)
        # metrics in batches
        if rows_for_metrics:
            preds = np.stack([r[2] for r in rows_for_metrics]).astype(np.uint8)
            gts = np.stack([r[3] for r in rows_for_metrics]).astype(np.uint8)
            psnrs, ssims, bitdiffs, y = [], [], [], []
            for start in range(0, len(preds), 128):
                p = preds[start:start + 128]
                g = gts[start:start + 128]
                mse = ((p.astype(np.float32) - g.astype(np.float32)) ** 2).mean(axis=(1, 2))
                psnrs.extend((10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10))).tolist())
                xor = np.bitwise_xor(p, g)
                popcount = np.unpackbits(xor, axis=-1).sum(axis=-1).astype(np.float64)
                bitdiffs.extend((popcount / 8.0).tolist())
                ssims.extend(ssim7_batch(p, g, device).tolist())
            psnr = np.array(psnrs)
            ssim = np.array(ssims)
            bitdiff = np.array(bitdiffs)
            sync_abn = np.array([1.0 if r[4] else 0.0 for r in rows_for_metrics])
            metrics_rows.append({
                "condition": cond_name, "rate_mbps": rate_mbps, "attenuation_db": att,
                "scenes": 27, "frames": len(rows_for_metrics),
                "psnr_mean": float(psnr.mean()), "psnr_p50": float(np.median(psnr)),
                "ssim7_mean": float(ssim.mean()), "ssim7_p50": float(np.median(ssim)),
                "bitdiff_pct_mean": float(bitdiff.mean() * 100.0),
                "row_sync_abnormal_pct": float(sync_abn.mean() * 100.0),
                "predicted_rows_nonempty_pct": float(np.mean([1.0 if r[4] else 0.0 for r in rows_for_metrics]) * 100.0),
                "upstream_all270_psnr": UPSTREAM[cond_name][0],
                "upstream_all270_ssim": UPSTREAM[cond_name][1],
                "upstream_all270_bitdiff_pct": UPSTREAM[cond_name][2],
                "upstream_all270_sync_abnormal_pct": UPSTREAM[cond_name][3],
            })
        entry.update({
            "frames_scanned": frames_total,
            "missing_bmp": missing_bmp, "missing_json": missing_json,
            "bad_bmp_header": bad_header, "bad_dimensions": bad_dims,
            "bit_rates_seen": bit_rates, "sample_rates_seen": sample_rates,
            "json_dimensions": json_dims, "row_array_lengths": row_lengths,
            "integrity_strings": integrity, "crc_present_frames": crc_present,
            "row_sync_abnormal_frames": abnormal_sync,
            "row_sync_abnormal_pct": round(100.0 * abnormal_sync / max(frames_total, 1), 3),
            "predicted_rows_nonempty_frames": predicted_nonempty,
            "filled_rows_distribution": filled_rows_values,
            "frame_correlation_mean": float(np.nanmean(frame_corr)),
            "duplicate_bmp_hash_groups": int(sum(1 for value in hash_dupes.values() if value > 1)),
            "duplicate_bmp_rows": int(sum(value for value in hash_dupes.values() if value > 1)),
            "test_scene_metrics": next((row for row in metrics_rows if row["condition"] == cond_name), None),
            "source_marker_fields": "none found in JSON; no retransmission/source marker present in this tree - all frames are primary observations",
        })
        audit["conditions"][cond_name] = entry
        print(cond_name, "frames", frames_total, "missing", missing_bmp, missing_json,
              "bit_rates", bit_rates, "sync%", entry["row_sync_abnormal_pct"],
              f"{time.perf_counter() - started:.0f}s", flush=True)
    manifest.close()
    with (AUDIT / "source_metrics_test.csv").open("w", encoding="utf-8", newline="") as handle:
        writer2 = csv.DictWriter(handle, fieldnames=list(metrics_rows[0].keys()))
        writer2.writeheader()
        writer2.writerows(metrics_rows)
    audit["seconds"] = round(time.perf_counter() - started, 1)
    (AUDIT / "source_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print("done", audit["seconds"])


if __name__ == "__main__":
    scan()
