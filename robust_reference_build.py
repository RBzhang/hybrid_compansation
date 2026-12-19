r"""Build isolated, input-mask-audited caches for the robust-reference round.

Only the receiver-legal side of each instant is read by the online candidates:
K frames use measured digital pixels (or their restored variants); A frames use
measured analog pixels and their frozen-SFP outputs.  Builder loops explicitly
iterate the allowed targets, so hidden values never influence a flow or warp.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from robust_reference_spec import (
    ANALOG_CONDITION,
    CONDITIONS,
    DATA,
    EXPECTED_SFP_SHA,
    FRAMES,
    HEIGHT,
    MEDIAN_CANDIDATES,
    OFFSETS,
    PRAF_CHECKPOINT,
    PREV_DATA,
    RAW_DIGITAL,
    RUN,
    SCENES,
    SFP_CHECKPOINT,
    SFP_META_GOP,
    TEST_CONFIGS,
    U1_PRIOR,
    U1_PRIOR_SUMMARY,
    WIDTH,
    condition_of,
    digital_path,
    key_indices,
    keys_path,
    median_ref_path,
    mkdirs,
    nearest_analog_for_key,
    neighbors_path,
    praf_pred_path,
    prior_path,
    restored_ref_path,
    schedule,
    selected_digital_path,
    sfp_eval_path,
    temporal_average_path,
    temporal_legacy_path,
    temporal_ref_path,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_summary(path: Path, payload: dict) -> None:
    write_json(path, payload)


def require_weights() -> dict:
    got_s = sha256_file(SFP_CHECKPOINT)
    got_p = sha256_file(PRAF_CHECKPOINT)
    if got_s != "7cab8f1f959d5f41a2d565ea97ac6f9d6368ac438ecaad2a4c55835c23bb0c9c":
        raise RuntimeError("U1 SFP checkpoint hash mismatch")
    if got_p != "aa8e1c8227ee98fc6f06a0555522a8608c4347d8de3ed1fe56cb156350d13da8":
        raise RuntimeError("U1 PRAF checkpoint hash mismatch")
    return {"u1_sfp_raw24k": {"path": str(SFP_CHECKPOINT), "sha256": got_s},
            "u1_praf_ema52k": {"path": str(PRAF_CHECKPOINT), "sha256": got_p}}


# ---- Farneback / warp (same recipe as the frozen U1 caches) -----------------
def farneback(source: np.ndarray, reference: np.ndarray, scale: float = 0.5) -> np.ndarray:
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
    """Sample ``image`` at ``grid + flow``; float input -> float output."""
    grid_x, grid_y = np.meshgrid(
        np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32)
    )
    sampled = cv2.remap(
        np.asarray(image, dtype=np.float32), grid_x + flow[..., 0], grid_y + flow[..., 1],
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
    return sampled


def warp_uint8(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(warp_image(image, flow)), 0, 255).astype(np.uint8)


def warp_field(field: np.ndarray, flow: np.ndarray) -> np.ndarray:
    out = np.empty_like(field)
    for c in range(field.shape[-1]):
        out[..., c] = warp_image(field[..., c], flow)
    return out


def target_to_source_displacement(forward_flow: np.ndarray, tau: float,
                                  iterations: int = 12) -> np.ndarray:
    """Solve midpoint target x -> source u displacement w=x-u.

    ``forward_flow`` is Farneback(source, reference), i.e. defined on *source*
    coordinates and satisfying reference(x + F(x)) ~= source(x).  For an
    intermediate time fraction tau, u satisfies x = u + tau*F(u).  We solve
    w = -tau*F(x+w) by fixed-point iteration.  For constant displacement d this
    returns w=-tau*d; positive tau*d (the historical wrong direction) is not
    accepted.  General non-rigid/occluded regions are an approximation.
    """
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must be in [0,1]")
    if not np.isfinite(forward_flow).all():
        raise ValueError("non-finite forward flow")
    w = np.zeros_like(forward_flow, dtype=np.float32)
    for _ in range(iterations):
        w = (-float(tau) * warp_field(forward_flow.astype(np.float32), w)).astype(np.float32)
    return w


def _midpoint_weights(sl: np.ndarray, sr: np.ndarray, flr: np.ndarray, frl: np.ndarray,
                      tau: float = 0.5, confidence_tau: float = 1.0) -> tuple:
    """Return target-coordinate source warps, normalized confidence weights, validity and total confidence."""
    wl = target_to_source_displacement(flr, tau)
    wr = target_to_source_displacement(frl, 1.0 - tau)
    gx, gy = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    ulx, uly = gx + wl[..., 0], gy + wl[..., 1]
    urx, ury = gx + wr[..., 0], gy + wr[..., 1]
    vl = (ulx >= 0) & (ulx <= WIDTH - 1) & (uly >= 0) & (uly <= HEIGHT - 1)
    vr = (urx >= 0) & (urx <= WIDTH - 1) & (ury >= 0) & (ury <= HEIGHT - 1)
    left = warp_image(sl, wl); right = warp_image(sr, wr)
    # Source-coordinate FB cycle error, transported to midpoint samples.
    err_l = np.sqrt(((flr + warp_field(frl, flr)) ** 2).sum(-1))[..., None]
    err_r = np.sqrt(((frl + warp_field(flr, frl)) ** 2).sum(-1))[..., None]
    el = warp_field(err_l, wl)[..., 0]; er = warp_field(err_r, wr)[..., 0]
    cl = np.exp(-el / confidence_tau) * vl
    cr = np.exp(-er / confidence_tau) * vr
    total = cl + cr
    wl_mid = np.divide(cl, total, out=np.full_like(cl, 0.5), where=total > 1e-12)
    wr_mid = np.divide(cr, total, out=np.full_like(cr, 0.5), where=total > 1e-12)
    return left, right, (wl_mid, wr_mid), (vl, vr), total


def interpolate_midpoint(sl: np.ndarray, sr: np.ndarray, flr: np.ndarray, frl: np.ndarray,
                         tau: float = 0.5, confidence_tau: float = 1.0) -> tuple[np.ndarray, dict]:
    """Production corrected midpoint for nearest legal A neighbours.

    Two-sided interior only. Invalid/low-confidence pixels conservatively use
    the unaligned two-sided average; R production may additionally choose D on
    fallback.  A single side is handled by hold in the cache builder, not here.
    """
    left, right, weights, valid, total = _midpoint_weights(sl, sr, flr, frl, tau, confidence_tau)
    wl, wr = weights
    vl, vr = valid
    # Where both sides have negligible confidence (out-of-frame, very large FB
    # error or saturated flow) fall back to the no-alignment bilateral average.
    avg = 0.5 * (sl.astype(np.float32) + sr.astype(np.float32))
    fused = wl * left + wr * right
    conf_floor = total <= 1e-6
    out = np.where(conf_floor, avg, fused)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), {
        "valid_left_fraction": float(vl.mean()), "valid_right_fraction": float(vr.mean()),
        "valid_both_fraction": float((vl & vr).mean()), "fallback_fraction": float(conf_floor.mean()),
        "weight_left_mean": float(wl.mean()), "weight_right_mean": float(wr.mean()),
    }


def interpolate_legacy(sl: np.ndarray, sr: np.ndarray, flr: np.ndarray, frl: np.ndarray) -> np.ndarray:
    """Archived first-round formula: deliberate wrong-sign diagnostic only."""
    left_mid = warp_image(sl, 0.5 * flr)
    right_mid = warp_image(sr, 0.5 * frl)
    return np.clip(np.rint(0.5 * (left_mid + right_mid)), 0, 255).astype(np.uint8)


# ---- stage: fresh digital slices -------------------------------------------
def stage_digital(splits: list[str]) -> None:
    for split in splits:
        needed = sorted({key for key, _ in TEST_CONFIGS}) if split in {"test", "val"} else ["3M"]
        for key in needed:
            cond = condition_of(key)
            out = digital_path(split, key)
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                arr = np.load(out, mmap_mode="r")
                if arr.shape == (len(SCENES[split]), FRAMES, HEIGHT, WIDTH) and arr.dtype == np.uint8:
                    print("skip digital", split, key)
                    continue
                raise RuntimeError(f"existing {out} has wrong shape/dtype")
            tmp = out.with_suffix(".tmp.npy")
            array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                             shape=(len(SCENES[split]), FRAMES, HEIGHT, WIDTH))
            # The previous round already audited and verified these exact BMP
            # slices; copy pixels into the fresh namespace (never overwrite).
            prev = PREV_DATA / "digital" / f"{cond.condition}.npy"
            if split == "test" and prev.exists():
                source = np.load(prev, mmap_mode="r")
                if tuple(source.shape) != tuple(array.shape):
                    raise RuntimeError(f"previous digital slice shape mismatch {prev}")
                for i in range(len(SCENES[split])):
                    array[i] = source[i]
                provenance = {"mode": "copy_from_audited_previous_test_slice",
                              "source": str(prev), "source_sha256": sha256_file(prev)}
            else:
                for li, scene in enumerate(SCENES[split]):
                    root = cond.raw_dir() / f"{scene:03d}"
                    for frame in range(FRAMES):
                        image = cv2.imread(str(root / f"{frame:08d}.bmp"), cv2.IMREAD_UNCHANGED)
                        if image is None or image.shape != (HEIGHT, WIDTH) or image.dtype != np.uint8:
                            raise RuntimeError(f"bad BMP {root} frame {frame}")
                        array[li, frame] = image
                provenance = {"mode": "decode_raw_bmp", "source_root": str(cond.raw_dir())}
            array.flush()
            del array
            tmp.replace(out)
            write_summary(out.with_suffix(".json"), {
                "kind": "measured_digital_slice", "split": split, "condition": cond.condition,
                "rate_mbps": cond.rate_mbps, "attenuation_db": cond.attenuation_db,
                "scene_list": list(SCENES[split]), "shape": [len(SCENES[split]), FRAMES, HEIGHT, WIDTH],
                "dtype": "uint8", "sha256": sha256_file(out), **provenance,
                "code_commit": git_commit(),
            })
            print("built digital", split, key, out, flush=True)


# ---- stage: strict A-only SFP prior ----------------------------------------
def stage_prior(splits: list[str]) -> None:
    summary_doc = json.loads(U1_PRIOR_SUMMARY.read_text(encoding="utf-8"))
    if summary_doc.get("teacher_only") is not True:
        raise RuntimeError("U1 prior summary is not teacher_only")
    source = np.load(U1_PRIOR, mmap_mode="r")
    for split in splits:
        out = prior_path(split)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            print("skip prior", split)
            continue
        rows = np.asarray(SCENES[split], dtype=np.int64)
        tmp = out.with_suffix(".tmp.npy")
        array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                         shape=(len(rows), FRAMES, HEIGHT, WIDTH))
        for local in range(len(rows)):
            for frame in range(FRAMES):
                # Union of A across L in {5,10,20}: only frames divisible by 20
                # are K in all schedules. Per-schedule masks are enforced again
                # by StrictReferenceDataset (so L5 can never read frame 5).
                array[local, frame] = 0 if frame % 20 == 0 else source[int(rows[local]), frame]
        array.flush()
        del array
        tmp.replace(out)
        write_summary(out.with_suffix(".json"), {
            "kind": "sfp_legal_A_prior", "split": split, "scene_list": list(SCENES[split]),
            "source_teacher_prior": str(U1_PRIOR), "teacher_only": True,
            "sfp_checkpoint_sha256": EXPECTED_SFP_SHA, "all_frames_derived": False,
            "stored_union_A": "frame % 20 != 0", "sentinel_frames": "frame % 20 == 0 -> 0",
            "access_rule": "StrictReferenceDataset additionally permits only frame % L != 0",
            "sha256": sha256_file(out), "code_commit": git_commit(),
        })
        print("built strict A-only prior", split, out, flush=True)


# ---- stage: frozen SFP FP32 evaluation -------------------------------------
def stage_sfp(splits: list[str]) -> None:
    import torch
    from analog_models import build_analog_model
    from multi_channel_spec import build_metadata

    require_weights()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(SFP_CHECKPOINT, map_location=device, weights_only=False)
    model = build_analog_model("nafnet", base=32).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    noisy_all = np.load("data/multi_channel_cache/noisy_att_r300_a090.npy", mmap_mode="r")
    with torch.no_grad():
        for split in splits:
            out = sfp_eval_path(split)
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                print("skip sfp_eval", split)
                continue
            started = time.perf_counter()
            rows = np.asarray(SCENES[split], dtype=np.int64)
            tmp = out.with_suffix(".tmp.npy")
            array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32,
                                             shape=(len(rows), FRAMES, HEIGHT, WIDTH))
            indices = [(local, frame) for local in range(len(rows)) for frame in range(FRAMES)]
            for start in range(0, len(indices), 16):
                chunk = indices[start:start + 16]
                raw = np.stack([np.asarray(noisy_all[int(rows[i]), f]) for i, f in chunk])
                x = torch.from_numpy(np.array(raw, dtype=np.float32)).div_(255.0).unsqueeze(1).to(device)
                meta = torch.tensor([build_metadata(ANALOG_CONDITION, f, SFP_META_GOP) for _, f in chunk],
                                    dtype=torch.float32, device=device)
                pred = model(x, meta=meta)["restored"].float().clamp(0.0, 1.0)
                pred = pred.cpu().numpy()[:, 0]
                for n, (i, f) in enumerate(chunk):
                    array[i, f] = pred[n]
                if start % 1024 == 0:
                    print(f"  sfp_eval {split} {start}/{len(indices)}", flush=True)
            array.flush()
            del array
            tmp.replace(out)
            write_summary(out.with_suffix(".json"), {
                "kind": "u1_sfp_fp32_all_frames_eval", "split": split, "scene_list": list(SCENES[split]),
                "checkpoint": str(SFP_CHECKPOINT), "checkpoint_sha256": EXPECTED_SFP_SHA,
                "precision": "fp32_no_autocast", "target": "real clean GT in data/multi_channel_cache",
                "sha256": sha256_file(out), "seconds": round(time.perf_counter() - started, 1),
                "code_commit": git_commit(),
            })
            print("built SFP fp32 eval", split, f"{time.perf_counter()-started:.1f}s", flush=True)


# ---- stage: val-only median selection / D1 --------------------------------
def _uint8_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    import torch
    from losses import ssim_per_sample
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = pred.shape[0]
    psnr, mse, ssim, mae = [], [], [], []
    with torch.no_grad():
        for start in range(0, n, 64):
            p = torch.from_numpy(np.asarray(pred[start:start + 64], dtype=np.float32)).div_(255.0).unsqueeze(1).to(device)
            g = torch.from_numpy(np.asarray(target[start:start + 64], dtype=np.float32)).div_(255.0).unsqueeze(1).to(device)
            err = p - g
            m = err.pow(2).flatten(1).mean(dim=1)
            mse.append(m.cpu().numpy())
            psnr.append((10 * torch.log10(1.0 / m.clamp_min(1e-12))).cpu().numpy())
            ssim.append(ssim_per_sample(p, g).cpu().numpy())
            mae.append((255.0 * err.abs().flatten(1).mean(dim=1)).cpu().numpy())
    return {"mse": np.concatenate(mse), "psnr": np.concatenate(psnr),
            "ssim": np.concatenate(ssim), "mae": np.concatenate(mae)}


def stage_select_median() -> None:
    out = RUN / "configs" / "val_calibration.json"
    if out.exists():
        cfg = json.loads(out.read_text(encoding="utf-8"))
        if "median_kernel" in cfg:
            print("median already selected", cfg["median_kernel"])
            return
    cfg = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    digital = np.load(digital_path("val", "3M"), mmap_mode="r")
    clean = np.load("data/multi_channel_cache/clean.npy", mmap_mode="r")
    target = np.asarray(clean[np.asarray(SCENES["val"])]).reshape(-1, HEIGHT, WIDTH)
    results = {}
    for k in MEDIAN_CANDIDATES:
        print("val median candidate", k, flush=True)
        pred = np.empty((digital.shape[0] * FRAMES, HEIGHT, WIDTH), dtype=np.uint8)
        for i in range(digital.shape[0]):
            for f in range(FRAMES):
                pred[i * FRAMES + f] = cv2.medianBlur(np.asarray(digital[i, f]), k)
        m = _uint8_metrics(pred, target)
        results[str(k)] = {
            "complete_video_pooled_psnr": float(10 * np.log10(1.0 / m["mse"].mean())),
            "complete_video_ssim": float(m["ssim"].mean()), "frames": int(len(m["mse"])),
        }
    best = max(results, key=lambda k: (results[k]["complete_video_pooled_psnr"],
                                      results[k]["complete_video_ssim"]))
    cfg["median_kernel"] = int(best)
    cfg["median_selection"] = {"split": "val", "scene_list": list(SCENES["val"]),
                               "metric": "all-frame pooled PSNR on pure-digital D1 vs GT",
                               "candidates": results, "selected": int(best)}
    write_json(out, cfg)
    print("selected median", best, results[best], flush=True)


def stage_median(splits: list[str]) -> None:
    cfg = json.loads((RUN / "configs" / "val_calibration.json").read_text(encoding="utf-8"))
    k = int(cfg["median_kernel"])
    for split in splits:
        needed = sorted({key for key, _ in TEST_CONFIGS}) if split in {"test", "val"} else ["3M"]
        for key in needed:
            src = digital_path(split, key)
            out = median_ref_path(split, key)
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                print("skip D1", split, key)
                continue
            started = time.perf_counter()
            digital = np.load(src, mmap_mode="r")
            tmp = out.with_suffix(".tmp.npy")
            array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=digital.shape)
            for i in range(digital.shape[0]):
                for f in range(FRAMES):
                    array[i, f] = cv2.medianBlur(np.asarray(digital[i, f]), k)
            array.flush()
            del array
            tmp.replace(out)
            write_summary(out.with_suffix(".json"), {
                "kind": "digital_only_median_reference", "split": split, "key": key,
                "source": str(src), "source_sha256": sha256_file(src), "kernel": k,
                "selected_on": "val complete-video pooled PSNR", "covers_all_frames": True,
                "sha256": sha256_file(out), "seconds": round(time.perf_counter() - started, 1),
                "code_commit": git_commit(),
            })
            print("built D1", split, key, f"{time.perf_counter()-started:.1f}s", flush=True)


# ---- stage: T_k from legal A SFP neighbours and R_k ------------------------
def stage_temporal(split: str, gops: list[int]) -> None:
    prior = np.load(prior_path(split), mmap_mode="r")
    for gop in gops:
        outs = {"corrected": temporal_ref_path(split, gop),
                "average": temporal_average_path(split, gop),
                "legacy_wrong_direction": temporal_legacy_path(split, gop)}
        diag_path = temporal_ref_path(split, gop).with_name(f"T_L{gop}_diagnostics.csv")
        if all(p.exists() for p in outs.values()) and diag_path.exists():
            print("skip T trio", split, gop)
            continue
        started = time.perf_counter()
        tmp, arrays = {}, {}
        for label, out in outs.items():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp[label] = out.with_suffix(".tmp.npy")
            arrays[label] = np.lib.format.open_memmap(tmp[label], mode="w+", dtype=np.uint8, shape=prior.shape)
        rows = []
        for local in range(prior.shape[0]):
            for key_frame in range(0, FRAMES, gop):
                left, right = nearest_analog_for_key(key_frame, gop)
                if left is not None and schedule(left, gop) != "A":
                    raise RuntimeError("left neighbour is not A")
                if right is not None and schedule(right, gop) != "A":
                    raise RuntimeError("right neighbour is not A")
                if left is None and right is None:
                    continue
                sl = np.asarray(prior[local, left], dtype=np.float32) if left is not None else None
                sr = np.asarray(prior[local, right], dtype=np.float32) if right is not None else None
                if sl is not None and sr is not None:
                    flr = farneback(sl, sr, 0.5)
                    frl = farneback(sr, sl, 0.5)
                    # Legacy confidence/weights retained for the diagnostic only.
                    fb_l = np.sqrt(((flr + warp_field(frl, flr)) ** 2).sum(axis=-1))
                    fb_r = np.sqrt(((frl + warp_field(flr, frl)) ** 2).sum(axis=-1))
                    conf_l = float(np.mean(np.exp(-fb_l)))
                    conf_r = float(np.mean(np.exp(-fb_r)))
                    total = max(conf_l + conf_r, 1e-12)
                    avg = np.clip(np.rint(0.5 * (sl + sr)), 0, 255).astype(np.uint8)
                    legacy = interpolate_legacy(sl, sr, flr, frl)
                    corrected, stats = interpolate_midpoint(sl, sr, flr, frl, tau=0.5, confidence_tau=1.0)
                    arrays["corrected"][local, key_frame] = corrected
                    arrays["average"][local, key_frame] = avg
                    arrays["legacy_wrong_direction"][local, key_frame] = legacy
                    conf = 2 * conf_l * conf_r / total
                    fb_mean = float(fb_l.mean() + fb_r.mean()) / 2
                    wl, wr = conf_l / total, conf_r / total
                    mode = "two_sided_corrected_midflow"
                    stats.update({"weight_left": stats["weight_left_mean"], "weight_right": stats["weight_right_mean"],
                                  "mean_confidence": conf, "fallback_fraction": stats["fallback_fraction"]})
                elif sl is not None:
                    hold = np.clip(np.rint(sl), 0, 255).astype(np.uint8)
                    for arr in arrays.values():
                        arr[local, key_frame] = hold
                    conf, fb_mean, wl, wr, mode = float("nan"), float("nan"), 1.0, 0.0, "one_sided_left_hold"
                    stats = {"valid_left_fraction": 1.0, "valid_right_fraction": 0.0, "valid_both_fraction": 0.0,
                             "fallback_fraction": 0.0, "weight_left_mean": 1.0, "weight_right_mean": 0.0,
                             "mean_confidence": float("nan")}
                else:
                    hold = np.clip(np.rint(sr), 0, 255).astype(np.uint8)
                    for arr in arrays.values():
                        arr[local, key_frame] = hold
                    conf, fb_mean, wl, wr, mode = float("nan"), float("nan"), 0.0, 1.0, "one_sided_right_hold"
                    stats = {"valid_left_fraction": 0.0, "valid_right_fraction": 1.0, "valid_both_fraction": 0.0,
                             "fallback_fraction": 0.0, "weight_left_mean": 0.0, "weight_right_mean": 1.0,
                             "mean_confidence": float("nan")}
                rows.append({"split": split, "L": gop, "local_scene": local,
                             "scene": f"{SCENES[split][local]:03d}", "key_frame": key_frame,
                             "left_A_frame": "" if left is None else left,
                             "right_A_frame": "" if right is None else right,
                             "tau_left": 0.5 if left is not None and right is not None else "",
                             "mode": mode,
                             "corrected_weight_left": f"{stats.get('weight_left_mean', stats.get('weight_left', 0)):.8f}",
                             "corrected_weight_right": f"{stats.get('weight_right_mean', stats.get('weight_right', 0)):.8f}",
                             "corrected_valid_left_fraction": f"{stats.get('valid_left_fraction', 0):.8f}",
                             "corrected_valid_right_fraction": f"{stats.get('valid_right_fraction', 0):.8f}",
                             "corrected_fallback_fraction": f"{stats.get('fallback_fraction', 0):.8f}",
                             "legacy_weight_left": f"{wl:.8f}", "legacy_weight_right": f"{wr:.8f}",
                             "mean_confidence": "" if np.isnan(conf) else f"{conf:.8f}",
                             "mean_fb_error_px": "" if np.isnan(fb_mean) else f"{fb_mean:.8f}"})
            if (local + 1) % 10 == 0 or local + 1 == prior.shape[0]:
                print(f"  T {split} L{gop} scenes {local+1}/{prior.shape[0]}", flush=True)
        # The loop variable from the one-sided branches can still hold a memmap.
        if "arr" in locals():
            del arr
        for label, out in outs.items():
            mm = arrays.pop(label); mm.flush()
            if getattr(mm, "_mmap", None) is not None:
                mm._mmap.close()
            del mm; gc.collect(); tmp[label].replace(out)
        with diag_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for label, out in outs.items():
            rule = {
                "corrected": "target-to-source displacement solved by fixed-point iteration: w=-tau*F(x+w); FB confidence and bounds weights; no wrong-sign approximation",
                "average": "no alignment; arithmetic average of legal left/right A SFP neighbours (diagnostic ablation)",
                "legacy_wrong_direction": "archived first-round wrong-sign +0.5*flow diagnostic only; NOT a valid candidate",
            }[label]
            write_summary(out.with_suffix(".json"), {
                "kind": "analog_A_spatiotemporal_key_prior", "variant": label, "split": split, "L": gop,
                "scene_list": list(SCENES[split]), "tau_interior": 0.5,
                "inputs_only": "strict A SFP prior at nearest legal A neighbours; no D_k, GT, or k-time analog",
                "temporal_rule": rule,
                "one_sided": "hold the only legal A SFP output; no extrapolation",
                "flow": {"method": "Farneback", "scale": 0.5, "source": "SFP prior at A"},
                "confidence_tau_px": 1.0, "fixed_point_iterations": 12,
                "valid_for_candidate": label != "legacy_wrong_direction",
                "nonzero_only_at_K": True, "sha256": sha256_file(out),
                "seconds": round(time.perf_counter() - started, 1), "code_commit": git_commit(),
            })
        print("built T trio", split, gop, f"{time.perf_counter()-started:.1f}s", flush=True)


def stage_restored(split: str, configs: list[tuple[str, int]]) -> None:
    cfg = json.loads((RUN / "configs" / "val_calibration.json").read_text(encoding="utf-8"))
    w = float(cfg["blend_weight"])
    for key, gop in configs:
        out = restored_ref_path(split, key, gop)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            print("skip R", split, key, gop)
            continue
        started = time.perf_counter()
        d1 = np.load(median_ref_path(split, key), mmap_mode="r")
        temporal = np.load(temporal_ref_path(split, gop), mmap_mode="r")
        tmp = out.with_suffix(".tmp.npy")
        array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=d1.shape)
        for local in range(d1.shape[0]):
            for kframe in range(0, FRAMES, gop):
                mixed = w * np.asarray(d1[local, kframe], dtype=np.float32) + \
                        (1.0 - w) * np.asarray(temporal[local, kframe], dtype=np.float32)
                array[local, kframe] = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
        array.flush()
        del array
        tmp.replace(out)
        write_summary(out.with_suffix(".json"), {
            "kind": "repaired_digital_reference", "split": split, "key": key, "L": gop,
            "D1": str(median_ref_path(split, key)), "T": str(temporal_ref_path(split, gop)),
            "weight_D1": w, "weight_T": 1.0 - w,
            "formula": "R_K = round(w * D1_K + (1-w) * T_K); R_A sentinel 0",
            "selection": "fixed weight selected on val K-slot pooled PSNR vs GT",
            "sha256": sha256_file(out), "seconds": round(time.perf_counter() - started, 1),
            "code_commit": git_commit(),
        })
        print("built R", split, key, gop, f"{time.perf_counter()-started:.1f}s", flush=True)


# ---- stage: strict legal warped caches -------------------------------------
def build_keys(split: str, key: str, gop: int, variant: str, workers: int = 6) -> None:
    if variant == "D":
        source_path = digital_path(split, key)
    elif variant == "D1":
        source_path = median_ref_path(split, key)
    elif variant == "R":
        source_path = restored_ref_path(split, key, gop)
    elif variant == "B4":
        source_path = selected_digital_path(split, key)
    else:
        raise ValueError(variant)
    out = keys_path(split, key, gop, variant)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print("skip keys", split, key, gop, variant)
        return
    prior = np.load(prior_path(split), mmap_mode="r")
    source = np.load(source_path, mmap_mode="r")
    n = prior.shape[0]
    shape = (n, FRAMES, 2, HEIGHT, WIDTH)
    tmp = out.with_suffix(".tmp.npy")
    array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
    started = time.perf_counter()
    targets = tuple(f for f in range(FRAMES) if schedule(f, gop) == "A")

    def process(local: int) -> None:
        for frame in targets:
            # Legal flow target: frozen SFP prior at A only.
            target = np.asarray(prior[local, frame], dtype=np.float32)
            prev_key, next_key, _ = key_indices(frame, gop)
            for index, key_frame in enumerate((prev_key, next_key)):
                if schedule(key_frame, gop) != "K":
                    raise RuntimeError("key reference is not K")
                reference = np.asarray(source[local, key_frame], dtype=np.float32)
                flow = farneback(target, reference, 0.5)
                array[local, frame, index] = warp_uint8(reference, flow)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, local) for local in range(n)]
        for done, future in enumerate(futures, start=1):
            future.result()
            if done % 30 == 0 or done == n:
                print(f"  keys {split} {key} L{gop} {variant} {done}/{n}", flush=True)
    array.flush()
    del array
    tmp.replace(out)
    summary = {
        "kind": "legal_A_target_keys", "split": split, "key": key, "L": gop, "variant": variant,
        "variant_array": {"path": str(source_path), "sha256": sha256_file(source_path)},
        "flow_target": str(prior_path(split)), "flow_target_sha256": sha256_file(prior_path(split)),
        "flow_target_rule": "only A targets; prior at A; no K-time analog or SFP feature",
        "flow_source": "frozen-SFP prior target -> measured/restored digital reference",
        "only_A_targets_nonzero": True, "nonzero_target_frames": list(targets),
        "flow": {"method": "Farneback", "scale": 0.5},
        "sha256": sha256_file(out), "seconds": round(time.perf_counter() - started, 1),
        "code_commit": git_commit(),
    }
    if variant == "R":
        summary["R_source_sha256"] = sha256_file(out)
    write_summary(out.with_suffix(".json"), summary)
    print("built keys", split, key, gop, variant, f"{time.perf_counter()-started:.1f}s", flush=True)


def build_neighbors(split: str, workers: int = 6) -> None:
    """Base warps for every A target in the union L∈{5,10,20}.

    The union of A is ``frame % 20 != 0``.  Positions that can be K in any
    schedule are left at zero here and substituted by the strict loader with
    the concrete schedule's variant key cache.  This avoids reading the same
    instant's analog modality at any K position.
    """
    out = neighbors_path(split)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print("skip neighbors", split)
        return
    prior = np.load(prior_path(split), mmap_mode="r")
    n = prior.shape[0]
    shape = (n, FRAMES, len(OFFSETS), HEIGHT, WIDTH)
    tmp = out.with_suffix(".tmp.npy")
    array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
    started = time.perf_counter()
    targets = tuple(f for f in range(FRAMES) if f % 20 != 0)

    def process(local: int) -> None:
        for frame in targets:
            target = np.asarray(prior[local, frame], dtype=np.float32)
            for si, offset in enumerate(OFFSETS):
                position = min(max(frame + offset, 0), FRAMES - 1)
                if position % 20 == 0:
                    # K in every schedule: never read prior there.
                    continue
                reference = np.asarray(prior[local, position], dtype=np.float32)
                flow = farneback(target, reference, 0.5)
                array[local, frame, si] = warp_uint8(reference, flow)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, local) for local in range(n)]
        for done, future in enumerate(futures, start=1):
            future.result()
            if done % 20 == 0 or done == n:
                print(f"  neighbors {split} {done}/{n}", flush=True)
    array.flush()
    del array
    tmp.replace(out)
    write_summary(out.with_suffix(".json"), {
        "kind": "legal_A_base_neighbors", "split": split, "scene_list": list(SCENES[split]),
        "flow_target": str(prior_path(split)), "flow_target_sha256": sha256_file(prior_path(split)),
        "targets": "frame % 20 != 0 only (union A over L=5/10/20); other targets sentinel zero",
        "references": "prior only at frame % 20 != 0; positions divisible by 20 sentinel zero",
        "position_rule": "loader replaces any K position (frame % L == 0) by keys variant",
        "flow": {"method": "Farneback", "scale": 0.5},
        "sha256": sha256_file(out), "seconds": round(time.perf_counter() - started, 1),
        "code_commit": git_commit(),
    })
    print("built neighbors", split, f"{time.perf_counter()-started:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("digital", "prior", "sfp", "median"):
        p = sub.add_parser(name)
        p.add_argument("--splits", nargs="+", default=["val", "test"], choices=("train", "val", "test"))
    p = sub.add_parser("select-median")
    p = sub.add_parser("temporal")
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=("train", "val", "test"))
    p.add_argument("--gops", nargs="+", type=int, default=[5, 10, 20])
    p = sub.add_parser("restored")
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=("train", "val", "test"))
    p = sub.add_parser("keys")
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=("train", "val", "test"))
    p.add_argument("--configs", nargs="+", default=["3M_L5", "3M_L10", "3M_L20", "1M_L10", "2M_L10", "4M_L10"])
    p.add_argument("--variants", nargs="+", default=["D", "D1", "R"], choices=("D", "D1", "R", "B4"))
    p.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("neighbors")
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=("train", "val", "test"))
    p.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    mkdirs()
    if args.stage == "digital":
        stage_digital(args.splits)
    elif args.stage == "prior":
        stage_prior(args.splits)
    elif args.stage == "sfp":
        stage_sfp(args.splits)
    elif args.stage == "select-median":
        stage_select_median()
    elif args.stage == "median":
        stage_median(args.splits)
    elif args.stage == "temporal":
        for split in args.splits:
            stage_temporal(split, args.gops)
    elif args.stage == "restored":
        for split in args.splits:
            cfgs = TEST_CONFIGS if split == "test" else (("3M", 5), ("3M", 10), ("3M", 20)) if split == "val" else (("3M", 10),)
            stage_restored(split, [c for c in cfgs if temporal_ref_path(split, c[1]).exists()])
    elif args.stage == "keys":
        for split in args.splits:
            for cfg in args.configs:
                key, ltxt = cfg.split("_L")
                for variant in args.variants:
                    build_keys(split, key, int(ltxt), variant, args.workers)
    elif args.stage == "neighbors":
        for split in args.splits:
            build_neighbors(split, args.workers)


if __name__ == "__main__":
    main()
