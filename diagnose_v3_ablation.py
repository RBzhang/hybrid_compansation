r"""Ablation for window v3: how much of the gain comes from the references?

Runs the trained v3 weights on the wireless test split under four input variants:

  full        trained setting (pre-aligned references + single-frame prior)
  refs_off    all six references replaced by the noisy target (useless references)
  prior_off   the single-frame restoration replaced by the noisy target
  both_off    neither references nor prior (≈ the single-frame branch)

If ``full`` beats ``refs_off``/``both_off`` by a wide margin, the improvement is
attributable to the reference frames rather than to the prior or to a larger
decoder.

Run:

    & $py .\diagnose_v3_ablation.py `
        --data-root 'data/metaiot_received_dataset' --condition wireless `
        --cache 'data/array_cache_severe' `
        --restored-cache 'data/array_cache_restored_wireless' `
        --warped-cache 'data/array_cache_warped_wireless' `
        --checkpoint 'runs/window_v3_wireless_10k/best.pt' `
        --out 'runs/diagnostics/v3_ablation_wireless.json'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from losses import ms_ssim_std_per_sample, ssim_per_sample
from warped_data import WarpedWindowDataset
from window_data import window_collate
from window_models_v3 import build_window_model_v3

MODES = ("full", "refs_off", "prior_off", "both_off")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--restored-cache", required=True)
    parser.add_argument("--warped-cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--neighbors", default="-2,-1,1,2")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    offsets = [int(part) for part in args.neighbors.split(",") if part.strip()]
    dataset = WarpedWindowDataset(
        data_root=args.data_root,
        split=args.split,
        condition=args.condition,
        cache=args.cache,
        warped_cache=args.warped_cache,
        restored_cache=args.restored_cache,
        neighbor_offsets=offsets,
        crop_size=0,
        train=False,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
        pin_memory=torch.cuda.is_available(), collate_fn=window_collate,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_window_model_v3(base=args.base, num_neighbors=len(offsets), num_keys=2).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    results: dict[str, dict] = {}
    for mode in MODES:
        psnr_values: list[np.ndarray] = []
        ssim_values: list[np.ndarray] = []
        ms_values: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                noisy = batch["noisy"].to(device).float().div_(255.0)
                clean = batch["clean"].to(device).float().div_(255.0)
                neighbors = batch["neighbors"].to(device).float().div_(255.0)
                keys = batch["keys"].to(device).float().div_(255.0)
                prior = batch["restored"].to(device).float().div_(255.0)
                meta = batch["meta"].to(device)
                if mode in ("refs_off", "both_off"):
                    neighbors = noisy.unsqueeze(1).repeat(1, neighbors.shape[1], 1, 1, 1)
                    keys = noisy.unsqueeze(1).repeat(1, keys.shape[1], 1, 1, 1)
                if mode in ("prior_off", "both_off"):
                    prior = noisy
                output = model(noisy, neighbors, keys, meta, restored=prior)
                restored = output["restored"].float()
                error = restored - clean
                mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                psnr_values.append((10.0 * torch.log10(1.0 / mse)).cpu().numpy())
                ssim_values.append(ssim_per_sample(restored, clean).cpu().numpy())
                ms_values.append(ms_ssim_std_per_sample(restored, clean).cpu().numpy())
        psnr = np.concatenate(psnr_values)
        ssim = np.concatenate(ssim_values)
        ms_ssim = np.concatenate(ms_values)
        results[mode] = {
            "count": int(psnr.size),
            "psnr": float(psnr.mean()),
            "ssim": float(ssim.mean()),
            "ms_ssim_std": float(ms_ssim.mean()),
            "tier_c": float(np.mean((psnr >= 25.0) & (ssim >= 0.90))),
            "tier_b": float(np.mean((psnr >= 30.0) & (ssim >= 0.95))),
        }
        print(
            f"{mode:<11} psnr={results[mode]['psnr']:.3f} ssim={results[mode]['ssim']:.4f} "
            f"tierC={results[mode]['tier_c']:.1%} tierB={results[mode]['tier_b']:.1%}"
        )

    payload = {
        "condition": args.condition,
        "checkpoint": str(args.checkpoint),
        "modes": results,
        "note": "refs_off replaces all references with the noisy target; prior_off replaces the "
                "single-frame restoration with the noisy target",
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"json -> {args.out}")


if __name__ == "__main__":
    main()
