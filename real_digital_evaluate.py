r"""P0-B: six-arm evaluation with measured real digital reference frames.

Frozen weights: U1 SFP raw 24k best.pt, U1 PRAF EMA 52k best_ema.pt.  SFP meta is
fixed at its training L=10; PRAF meta uses the current test L.  Condition:
att_r300_a090 (300 kSPS analog, A=90 dB) with real digital reference frames from
the matching 3 Mbps / 90 dB receive (and 1/2/4 Mbps as reference design points).

For every (ref condition, L) the script evaluates all 27x100 common frames:

  pure_analog         real analog noisy (every slot)
  analog_sfp          teacher-only U1 SFP applied to real analog noisy (every slot)
  pure_digital        real measured digital BMP (every slot)
  hybrid_measured     measured BMP at the L reference slots; U1 PRAF elsewhere,
                      with keys built by warping the measured BMPs (flow from the
                      U1 teacher-only prior target)
  hybrid_ideal        GT at the L reference slots; U1 PRAF elsewhere with the
                      rebuilt GT-key cache (ideal reference control)
  ideal_digital       GT (lossless: PSNR inf -> null, SSIM 1, MSE 0)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from analog_models import build_analog_model
from losses import ssim_per_sample
from multi_channel_data import MultiChannelDataset, multi_channel_collate
from real_digital_spec import ANALOG_CONDITION, ANALOG_STEM, CONDITIONS, DATA, RUN, SCENES

METRICS = ["psnr", "ssim", "mse", "mae"]
BASE = DATA
PER_FRAME_SFP = RUN / "metrics" / "allframes_analog_sfp.csv.gz"


def load_model(path: str, arch: str, base: int, num_neighbors: int, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if arch == "nafnet":
        model = build_analog_model(arch, base=base).to(device)
    else:
        model = build_analog_model(arch, base=base, num_neighbors=num_neighbors, num_keys=2).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def tensor_metrics(pred: torch.Tensor, clean: torch.Tensor) -> dict[str, np.ndarray]:
    """pred, clean: float [B,1,H,W] in [0,1]."""
    error = pred - clean
    mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
    psnr = 10.0 * torch.log10(1.0 / mse)
    ssim = ssim_per_sample(pred, clean)
    mae = 255.0 * error.abs().flatten(1).mean(dim=1)
    return {"psnr": psnr.cpu().numpy(), "ssim": ssim.cpu().numpy(),
            "mse": mse.cpu().numpy(), "mae": mae.cpu().numpy()}


def uint8_metrics(pred: np.ndarray, clean: np.ndarray, device) -> dict[str, np.ndarray]:
    """pred, clean uint8 [N,H,W] -> metric arrays (same definitions as the evaluator)."""
    n = pred.shape[0]
    out = {key: np.empty(n, dtype=np.float64) for key in METRICS}
    for start in range(0, n, 64):
        p = torch.from_numpy(np.array(pred[start:start + 64], dtype=np.float32)).div_(255.0).unsqueeze(1).to(device)
        c = torch.from_numpy(np.array(clean[start:start + 64], dtype=np.float32)).div_(255.0).unsqueeze(1).to(device)
        values = tensor_metrics(p, c)
        for key in METRICS:
            out[key][start:start + 64] = values[key]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-scenes", type=int, default=None, help="smoke: first N test scenes")
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--skip-sfp-allframes", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    scenes = SCENES if args.max_scenes is None else SCENES[: args.max_scenes]
    scene_list = tuple(int(scene) for scene in scenes)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "metrics").mkdir(exist_ok=True)

    clean = np.load(BASE / "base/cache/clean.npy")
    noisy = np.load(BASE / f"base/cache/noisy_{ANALOG_STEM}.npy")
    # verify slices equal the source caches for the listed scenes
    source_clean = np.load("data/multi_channel_cache/clean.npy", mmap_mode="r")
    if not np.array_equal(clean, np.asarray(source_clean[np.asarray(scene_list, dtype=np.int64)])) and args.max_scenes is None:
        raise SystemExit("base clean slice mismatch with data/multi_channel_cache")
    n_scenes = len(scene_list)
    clean = clean[:n_scenes]
    noisy = noisy[:n_scenes]
    n_frames = n_scenes * 100

    sfp_model, _ = load_model("runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt", "nafnet", 32, 0, device)
    praf_model, praf_ckpt = load_model(
        "runs/attenuation_300ksps_20261213/u1_praf_ssim/best_ema.pt", "burstk", 64, 6, device)
    print("models loaded", time.strftime("%H:%M:%S"), f"{time.perf_counter()-started:.0f}s", flush=True)

    # ---- all-frames analog arms (raw / SFP) --------------------------------
    flat_noisy = noisy.reshape(n_frames, 240, 320)
    flat_clean = clean.reshape(n_frames, 240, 320)
    raw_values = uint8_metrics(flat_noisy, flat_clean, device)
    sfp_values = {"psnr": [], "ssim": [], "mse": [], "mae": []}
    with torch.no_grad():
        for start in range(0, n_frames, 16):
            chunk = flat_noisy[start:start + 16]
            x = torch.from_numpy(np.array(chunk, dtype=np.float32)).div_(255.0).unsqueeze(1).to(device)
            # SFP meta: fixed L=10 (training gop); per-frame rate one-hot is the same att condition
            from multi_channel_spec import build_metadata

            frame_indices = [index % 100 for index in range(start, min(start + 16, n_frames))]
            meta = torch.tensor([build_metadata(ANALOG_CONDITION, frame, 10) for frame in frame_indices],
                                dtype=torch.float32, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                out = sfp_model(x, meta=meta)["restored"].float().clamp(0, 1)
            clean_chunk = flat_clean[start:start + 16]
            values = tensor_metrics(out, torch.from_numpy(np.array(clean_chunk, dtype=np.float32)).div_(255.0).unsqueeze(1).to(device))
            for key in METRICS:
                sfp_values[key].append(values[key])
    sfp_values = {key: np.concatenate(values) for key, values in sfp_values.items()}
    with gzip.open(PER_FRAME_SFP, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scene", "frame", "arm", "psnr", "ssim", "mse", "mae"])
        for index in range(n_frames):
            scene = scene_list[index // 100]
            frame = index % 100
            writer.writerow([f"{scene:03d}", frame, "pure_analog", *[f"{raw_values[k][index]:.6f}" for k in METRICS]])
            writer.writerow([f"{scene:03d}", frame, "analog_sfp", *[f"{sfp_values[k][index]:.6f}" for k in METRICS]])
    print("analog arms done", time.strftime("%H:%M:%S"), f"{time.perf_counter()-started:.0f}s", flush=True)

    # ---- digital reference metrics for all conditions ---------------------
    digital_metrics = {}
    with gzip.open(RUN / "metrics" / "digital_reference_per_frame.csv.gz", "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ref_condition", "scene", "frame", "psnr", "ssim", "mse", "mae"])
        for name, rate_mbps, att in CONDITIONS:
            digital = np.load(BASE / "digital" / f"{name}.npy")[:n_scenes]
            values = uint8_metrics(digital.reshape(n_frames, 240, 320), flat_clean, device)
            digital_metrics[name] = values
            for index in range(n_frames):
                writer.writerow([name, f"{scene_list[index // 100]:03d}", index % 100,
                                 *[f"{values[k][index]:.6f}" for k in METRICS]])
    print("digital metrics done", time.strftime("%H:%M:%S"), f"{time.perf_counter()-started:.0f}s", flush=True)

    # ---- hybrid arms ------------------------------------------------------
    jobs = []
    if args.main_only:
        for L in (5, 10, 20):
            jobs.append(("digital_3Mbps_90dB", L))
    else:
        for L in (5, 10, 20):
            jobs.append(("digital_3Mbps_90dB", L))
        for name in ("digital_1Mbps_90dB", "digital_2Mbps_90dB", "digital_4Mbps_90dB"):
            jobs.append((name, 10))
    rows_path = RUN / "metrics" / "_hybrid_nonref_rows.csv.gz"
    row_handle = gzip.open(rows_path, "wt", encoding="utf-8", newline="")
    writer = csv.writer(row_handle)
    writer.writerow(["ref_condition", "L", "scene", "frame", "arm", "psnr", "ssim", "mse", "mae"])
    for ref_name, gop in jobs:
        t0 = time.perf_counter()
        warped_m = BASE / "warped_measured" / ref_name
        dataset_m = MultiChannelDataset(
            split="test", conditions=[ANALOG_CONDITION], gop=gop, crop_size=0, train=False,
            cache_root=str(BASE / "base/cache"), restored_root=str(BASE / "base/restored"),
            warped_root=str(warped_m), neighbor_offsets=(-3, -2, -1, 1, 2, 3), prealigned=True,
            preload=False, sfp_meta_gop=10, scene_list=scene_list,
        )
        dataset_i = MultiChannelDataset(
            split="test", conditions=[ANALOG_CONDITION], gop=gop, crop_size=0, train=False,
            cache_root=str(BASE / "base/cache"), restored_root=str(BASE / "base/restored"),
            warped_root=str(BASE / "warped_ideal"), neighbor_offsets=(-3, -2, -1, 1, 2, 3),
            prealigned=True, preload=False, sfp_meta_gop=10, scene_list=scene_list,
        )
        if args.max_scenes is not None:
            keep = set(scene_list)
            dataset_m.records = [r for r in dataset_m.records if r[0] in keep]
            dataset_i.records = [r for r in dataset_i.records if r[0] in keep]
        loader_m = DataLoader(dataset_m, batch_size=args.batch_size, shuffle=False, num_workers=0,
                              collate_fn=multi_channel_collate)
        loader_i = DataLoader(dataset_i, batch_size=args.batch_size, shuffle=False, num_workers=0,
                              collate_fn=multi_channel_collate)
        with torch.no_grad():
            for bm, bi in zip(loader_m, loader_i):
                if list(bm["frame"]) != list(bi["frame"]) or bm["scene"] != bi["scene"]:
                    raise SystemExit("measured/ideal dataset order divergence")
                noisy_t = bm["noisy"].float().div_(255.0).to(device)
                clean_t = bm["clean"].float().div_(255.0).to(device)
                meta = bm["meta"].to(device)
                prior = bm["prior"].float().div_(255.0).to(device)
                nm = bm["neighbors"].float().div_(255.0).to(device)
                km = bm["keys"].float().div_(255.0).to(device)
                ni = bi["neighbors"].float().div_(255.0).to(device)
                ki = bi["keys"].float().div_(255.0).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    pm = praf_model(noisy_t, nm, km, meta, prior=prior)["restored"].float().clamp(0, 1)
                    pi = praf_model(noisy_t, ni, ki, meta, prior=prior)["restored"].float().clamp(0, 1)
                mm = tensor_metrics(pm, clean_t)
                mi = tensor_metrics(pi, clean_t)
                for index, frame in enumerate(bm["frame"]):
                    for arm, values in (("hybrid_measured", mm), ("hybrid_ideal", mi)):
                        writer.writerow([ref_name, gop, bm["scene"][index], int(frame), arm,
                                         *[f"{values[k][index]:.6f}" for k in METRICS]])
        print(f"{ref_name} L{gop} done {time.perf_counter()-t0:.0f}s "
              f"(total {time.perf_counter()-started:.0f}s)", flush=True)
    row_handle.close()
    print("hybrid arms done", time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main()
