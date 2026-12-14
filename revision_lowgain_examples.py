r"""P0-A1: qualitative low-*gain* sample selected by PRAF - matched SFP.

The original F-AT5 "low" panel selected the 5th percentile of the *absolute*
PRAF PSNR at 0 dB, which is a low-quality frame, not a low-gain frame.  This
script selects the 0 dB frame at the 5th percentile of the per-frame gain
(PRAF - SFP, same scene/frame) from the A1 L=10 dump, renders the same
scene/frame across the five attenuation conditions (rows) and Raw/SFP/PRAF/GT
(columns), and writes a separate figure + manifest.

The alignment for the rendered frames is computed on the fly from the A1
teacher-only prior (Farneback scale 0.5, same recipe as the shipped cache), so
the deleted reference cache is not required.

Usage::

    python revision_lowgain_examples.py
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analog_models import build_analog_model
from build_multi_channel_warped_cache import farneback, warp_image
from multi_channel_data import multi_channel_collate
from multi_channel_spec import ATT_CONDITIONS, build_metadata, condition, key_indices

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
DUMP = Path("runs/attenuation_300ksps_20261213/metrics/a1_test_l10.csv.gz")
SFP = "runs/attenuation_300ksps_20261213/a1_sfp_24k/best.pt"
PRAF = "runs/attenuation_300ksps_20261213/a1_praf_ssim/best_ema.pt"
GOP = 10
OFFSETS = (-3, -2, -1, 1, 2, 3)


def pick() -> tuple[str, int]:
    rows = {}
    with gzip.open(DUMP, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["condition_id"] != "att_r300_a000":
                continue
            rows.setdefault((row["scene"], int(row["frame"])), {})[row["method"]] = float(row["psnr"])
    gain = [(methods["praf"] - methods["sfp"], key) for key, methods in rows.items()
            if "praf" in methods and "sfp" in methods]
    gain.sort()
    _, (scene, frame) = gain[int(0.05 * len(gain))]
    return scene, frame


def build_inputs(cid: str, scene: str, frame: int, device):
    noisy = np.load(Path("data/multi_channel_cache") /
                    f"noisy_{condition(cid).cache_stem}.npy", mmap_mode="r")
    clean = np.load("data/multi_channel_cache/clean.npy", mmap_mode="r")
    prior = np.load(Path("data/multi_channel_restored") /
                    f"restored_{condition(cid).cache_stem}.npy", mmap_mode="r")
    scene_i = int(scene)
    target = np.asarray(prior[scene_i, frame], dtype=np.float32)
    prev_key, next_key, _ = key_indices(frame, GOP)
    key_slots = {prev_key: 0, next_key: 1}
    neighbours = np.empty((len(OFFSETS), 240, 320), dtype=np.float32)
    keys = np.empty((2, 240, 320), dtype=np.float32)
    for index, offset in enumerate(OFFSETS):
        position = int(min(max(frame + offset, 0), 99))
        if position in key_slots:
            reference = np.asarray(clean[scene_i, position], dtype=np.float32)
            flow = farneback(target, reference, 0.5)
            neighbours[index] = warp_image(reference, flow)
        else:
            reference = np.asarray(prior[scene_i, position], dtype=np.float32)
            flow = farneback(target, reference, 0.5)
            neighbours[index] = warp_image(reference, flow)
    for index, key_frame in enumerate((prev_key, next_key)):
        reference = np.asarray(clean[scene_i, key_frame], dtype=np.float32)
        flow = farneback(target, reference, 0.5)
        keys[index] = warp_image(reference, flow)
    noisy_frame = np.asarray(noisy[scene_i, frame])
    clean_frame = np.asarray(clean[scene_i, frame])
    prior_frame = np.asarray(prior[scene_i, frame])
    return noisy_frame, clean_frame, prior_frame, neighbours, keys


@torch.no_grad()
def render(cid: str, scene: str, frame: int, sfp, praf, device):
    noisy, clean, prior, neighbours, keys = build_inputs(cid, scene, frame, device)
    def tensor(array, channels=False):
        value = torch.from_numpy(np.array(array, copy=True)).float().div_(255.0)
        if channels:
            return value.unsqueeze(0).unsqueeze(1).to(device)
        return value.unsqueeze(0).unsqueeze(0).to(device)
    noisy_t = tensor(noisy)
    clean_t = tensor(clean)
    prior_t = tensor(prior)
    neighbours_t = tensor(neighbours, channels=True)
    keys_t = tensor(keys, channels=True)
    meta = torch.tensor([build_metadata(cid, frame, GOP)], dtype=torch.float32, device=device)
    sfp_meta = torch.tensor([build_metadata(cid, frame, 10)], dtype=torch.float32, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.float16,
                        enabled=device.type == "cuda"):
        sfp_out = sfp(noisy_t, meta=sfp_meta)["restored"].float().clamp(0, 1)
        praf_out = praf(noisy_t, neighbours_t, keys_t, meta, prior=prior_t)["restored"].float().clamp(0, 1)

    def psnr(prediction):
        mse = (prediction - clean_t).pow(2).mean().clamp_min(1e-10)
        return float(10.0 * torch.log10(1.0 / mse))

    return {"raw": noisy_t[0], "sfp": sfp_out[0], "praf": praf_out[0], "gt": clean_t[0],
            "psnr": {"raw": psnr(noisy_t), "sfp": psnr(sfp_out), "praf": psnr(praf_out)}}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scene, frame = pick()
    print("low-gain identity:", scene, frame, flush=True)
    sfp_checkpoint = torch.load(SFP, map_location=device, weights_only=False)
    praf_checkpoint = torch.load(PRAF, map_location=device, weights_only=False)
    sfp = build_analog_model("nafnet", base=32).to(device)
    sfp.load_state_dict(sfp_checkpoint["model"])
    sfp.eval()
    praf = build_analog_model("burstk", base=64, num_neighbors=6, num_keys=2).to(device)
    praf.load_state_dict(praf_checkpoint["model"])
    praf.eval()
    figure, axes = plt.subplots(len(ATT_CONDITIONS), 4, figsize=(7.2, 8.4))
    manifest = {"rule": "5th percentile of per-frame gain PRAF-SFP at 0 dB (L=10), same scene/frame "
                        "across the five attenuation conditions",
                "scene": scene, "frame": frame, "rows": []}
    for row_index, cid in enumerate(ATT_CONDITIONS):
        sample = render(cid, scene, frame, sfp, praf, device)
        attenuation = condition(cid).attenuation_db
        manifest["rows"].append({"condition_id": cid, "attenuation_db": attenuation,
                                 "psnr": sample["psnr"]})
        for column_index, (key, title) in enumerate((
                ("raw", "Raw"), ("sfp", "SFP"), ("praf", "PRAF (proposed)"), ("gt", "GT"))):
            axis = axes[row_index][column_index]
            axis.imshow(sample[key].detach().cpu().numpy()[0], cmap="gray", vmin=0.0, vmax=1.0)
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index == 0:
                axis.set_title(title, fontsize=7)
            if column_index == 0:
                label = "A=0 dB" if attenuation == 0 else f"A={attenuation} dB"
                axis.set_ylabel(f"{label}\n{scene}/{frame}", fontsize=6)
            if key in ("raw", "sfp", "praf"):
                axis.set_xlabel(f"{sample['psnr'][key]:.2f} dB", fontsize=6)
    figure.suptitle(f"qualitative low-gain case: scene {scene}, frame {frame} "
                    f"(0 dB gain at the 5th percentile of PRAF-SFP)", fontsize=7)
    figure.tight_layout()
    out_dir = REV / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        figure.savefig(out_dir / f"F-AT5_qualitative_low_gain.{extension}",
                       dpi=300 if extension == "png" else None, bbox_inches="tight",
                       pad_inches=0.05)
    plt.close(figure)
    (out_dir / "F-AT5_low_gain_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2)[:1500])


if __name__ == "__main__":
    main()
