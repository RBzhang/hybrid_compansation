r"""Qualitative panels for the attenuation report (§5.2).

The frame identities are chosen by a **pre-registered rule**, not by picking the
best result: from the 0 dB per-frame dump at L=10 take the frame at the median
PRAF PSNR and the frame at the 5th percentile (a failure case), then show the
*same* scene/frame for all five attenuation conditions so the shared GT is
visible across rows.

Layout: rows = attenuation conditions, columns = Raw / SFP / PRAF / GT.
Vendor PNG + PDF, and a manifest with the exact identities and their metrics.

Usage::

    python make_multi_channel_examples.py `
      --praf runs/attenuation_300ksps_20261213/a1_praf_ssim/best_ema.pt `
      --sfp runs/attenuation_300ksps_20261213/a1_sfp_24k/best.pt `
      --out-dir runs/attenuation_300ksps_20261213/figures
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analog_models import build_analog_model
from multi_channel_data import MultiChannelDataset, multi_channel_collate
from multi_channel_spec import ATT_CONDITIONS, condition


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", default="runs/attenuation_300ksps_20261213/metrics/a1_test_l10.csv.gz")
    parser.add_argument("--gop", type=int, default=10)
    parser.add_argument("--praf", default="runs/attenuation_300ksps_20261213/a1_praf_ssim/best_ema.pt")
    parser.add_argument("--sfp", default="runs/attenuation_300ksps_20261213/a1_sfp_24k/best.pt")
    parser.add_argument("--praf-base", type=int, default=64)
    parser.add_argument("--sfp-base", type=int, default=32)
    parser.add_argument("--out-dir", default="runs/attenuation_300ksps_20261213/figures")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def pick_identities(dump: Path, gop: int) -> dict[str, tuple[str, int, float]]:
    """Median and p5 PRAF identities at 0 dB (pre-registered selection rule)."""
    rows = []
    with gzip.open(dump, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] != "praf" or int(row["gop"]) != gop:
                continue
            if row["condition_id"] != "att_r300_a000":
                continue
            rows.append(row)
    psnr = np.array([float(row["psnr"]) for row in rows])
    median_index = int(np.argsort(psnr)[len(psnr) // 2])
    low_index = int(np.argsort(psnr)[int(0.05 * len(psnr))])
    return {
        "median": (rows[median_index]["scene"], int(rows[median_index]["frame"]),
                   float(psnr[median_index])),
        "low": (rows[low_index]["scene"], int(rows[low_index]["frame"]), float(psnr[low_index])),
    }


@torch.no_grad()
def render_sample(condition_id: str, scene: str, frame: int, gop: int, device,
                  sfp_model, praf_model, sfp_base: int, praf_base: int) -> dict:
    dataset = MultiChannelDataset(
        split="test", conditions=[condition_id], gop=gop, crop_size=0, train=False,
        restored_root="data/multi_channel_restored",
        warped_root="data/multi_channel_warped",
        neighbor_offsets=(-3, -2, -1, 1, 2, 3),
        prealigned=True, preload=False,
    )
    index = next(
        i for i, record in enumerate(dataset.records)
        if dataset.conditions[record[1]] == condition_id and f"{record[0]:03d}" == scene
        and record[2] == frame
    )
    batch = multi_channel_collate([dataset[index]])
    noisy = batch["noisy"].to(device).float().div_(255.0)
    clean = batch["clean"].to(device).float().div_(255.0)
    meta = batch["meta"].to(device)
    sfp_meta = batch.get("sfp_meta", batch["meta"]).to(device)
    prior = batch["prior"].to(device).float().div_(255.0)
    neighbors = batch["neighbors"].to(device).float().div_(255.0)
    keys = batch["keys"].to(device).float().div_(255.0)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        sfp = sfp_model(noisy, meta=sfp_meta)["restored"].float().clamp(0, 1)
        praf = praf_model(noisy, neighbors, keys, meta, prior=prior)["restored"].float().clamp(0, 1)

    def psnr(prediction):
        mse = (prediction - clean).pow(2).mean().clamp_min(1e-10)
        return float(10.0 * torch.log10(1.0 / mse))

    return {
        "raw": noisy[0], "sfp": sfp[0], "praf": praf[0], "gt": clean[0],
        "psnr": {"raw": psnr(noisy), "sfp": psnr(sfp), "praf": psnr(praf)},
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    identities = pick_identities(Path(args.dump), args.gop)
    print("identities:", identities, flush=True)

    sfp_checkpoint = torch.load(args.sfp, map_location=device, weights_only=False)
    praf_checkpoint = torch.load(args.praf, map_location=device, weights_only=False)
    sfp_model = build_analog_model("nafnet", base=args.sfp_base).to(device)
    sfp_model.load_state_dict(sfp_checkpoint["model"])
    sfp_model.eval()
    praf_model = build_analog_model(
        "burstk", base=args.praf_base, num_neighbors=6, num_keys=2
    ).to(device)
    praf_model.load_state_dict(praf_checkpoint["model"])
    praf_model.eval()

    manifest = {"rule": "median and 5th-percentile PRAF PSNR at 0 dB (L=10), same scene/frame "
                        "shown for all five conditions", "gop": args.gop, "cases": {}}
    for case, (scene, frame, _) in identities.items():
        figure, axes = plt.subplots(len(ATT_CONDITIONS), 4, figsize=(7.2, 8.4))
        case_manifest = []
        for row_index, condition_id in enumerate(ATT_CONDITIONS):
            sample = render_sample(condition_id, scene, frame, args.gop, device,
                                   sfp_model, praf_model, args.sfp_base, args.praf_base)
            attenuation = condition(condition_id).attenuation_db
            case_manifest.append({
                "condition_id": condition_id, "attenuation_db": attenuation,
                "scene": scene, "frame": frame, "psnr": sample["psnr"],
            })
            for column_index, (key, title) in enumerate((
                ("raw", "Raw"), ("sfp", "SFP"), ("praf", "PRAF (proposed)"), ("gt", "GT"),
            )):
                axis = axes[row_index][column_index]
                image = sample[key].detach().cpu().numpy()[0]
                axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
                axis.set_xticks([])
                axis.set_yticks([])
                if row_index == 0:
                    axis.set_title(title, fontsize=7)
                if column_index == 0:
                    label = "A=0 dB" if attenuation == 0 else f"A={attenuation} dB"
                    axis.set_ylabel(f"{label}\n{scene}/{frame}", fontsize=6)
                if key in ("raw", "sfp", "praf"):
                    axis.set_xlabel(f"{sample['psnr'][key]:.2f} dB", fontsize=6)
        figure.suptitle(
            f"qualitative: scene {scene}, frame {frame} (0 dB PRAF {case} PSNR case)",
            fontsize=7,
        )
        figure.tight_layout()
        for extension in ("pdf", "png"):
            figure.savefig(out_dir / f"F-AT5_qualitative_{case}.{extension}",
                           dpi=300 if extension == "png" else None, bbox_inches="tight",
                           pad_inches=0.05)
        plt.close(figure)
        manifest["cases"][case] = case_manifest
        print(f"wrote F-AT5_qualitative_{case}.png", flush=True)

    (out_dir / "F-AT5_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    captions = {
        "F-AT5a": (
            "Qualitative panel at the pre-registered median PRAF case (0 dB, L=10): the same "
            "scene/frame shown for all five attenuation conditions, columns Raw / SFP / PRAF / GT. "
            "Numbers are per-frame PSNR."
        ),
        "F-AT5b": (
            "Qualitative panel at the pre-registered low-gain (5th percentile) PRAF case, same "
            "layout and selection rule."
        ),
    }
    (out_dir / "F-AT5_captions.json").write_text(
        json.dumps(captions, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({case: [{entry["condition_id"]: round(entry["psnr"]["praf"], 2)}
                             for entry in rows] for case, rows in manifest["cases"].items()},
                     indent=2))


if __name__ == "__main__":
    main()
