r"""Robustness of window v3 when part of the reference set is wrong.

The dropout-augmented model tolerates a *wholly* useless reference set (see
``diagnose_v3_ablation.py``). This script checks the more realistic partial
failures:

  clean            trained setting
  key-wrong        the next Key reference is replaced by another sample's Key
  neighbour-wrong  the t+1 reference is replaced by another sample's t+1
  key-shifted      the next Key is replaced by the previous Key
  key-spatial-shift the next Key is shifted by (4, 4) px in the image plane
  neighbour-shift  t+1 is replaced by t+2 (one-frame temporal misalignment)
  half-wrong       t-2, t+2 and the previous Key are replaced by other samples' refs

Run:

    & $py .\evaluate_v3_robustness.py --condition wireless `
        --checkpoint 'runs/window_v3_wireless_ssim_30k/best.pt' `
        --out 'runs/diagnostics/v3_robustness_wireless.json'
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

MODES = ("clean", "key-wrong", "neighbour-wrong", "key-shifted", "neighbour-shift",
         "key-spatial-shift", "half-wrong", "sequence-wrong")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--condition", default="wireless")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--restored-cache", required=True)
    parser.add_argument("--warped-cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--neighbors", default="-2,-1,1,2")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def corrupt(batch: dict, mode: str, generator: torch.Generator) -> dict:
    """Return a modified copy of the reference tensors for ``mode``."""
    neighbors = batch["neighbors"]
    keys = batch["keys"]
    size = neighbors.shape[0]
    permutation = torch.randperm(size, generator=generator)

    def other(tensor: torch.Tensor, index: int) -> torch.Tensor:
        return tensor[permutation, index]

    if mode == "clean":
        return batch
    if mode == "key-wrong":
        keys = keys.clone()
        keys[:, 1] = other(keys, 1)
    elif mode == "neighbour-wrong":
        neighbors = neighbors.clone()
        neighbors[:, 2] = other(neighbors, 2)  # t+1 for offsets (-2,-1,1,2)
    elif mode == "key-shifted":
        keys = keys.clone()
        keys[:, 1] = keys[:, 0]
    elif mode == "key-spatial-shift":
        # the right Key is spatially misaligned by 4 px in both axes: this is the
        # "one wrong Key" case that does not come from a different sample
        keys = keys.clone()
        keys[:, 1] = torch.roll(keys[:, 1], shifts=(4, 4), dims=(2, 3))
    elif mode == "neighbour-shift":
        neighbors = neighbors.clone()
        neighbors[:, 2] = neighbors[:, 3]  # t+1 <- t+2
    elif mode == "half-wrong":
        neighbors = neighbors.clone()
        keys = keys.clone()
        neighbors[:, 0] = other(neighbors, 0)
        neighbors[:, 3] = other(neighbors, 3)
        keys[:, 0] = other(keys, 0)
    elif mode == "sequence-wrong":
        # every reference comes from another sample (a different frame/sequence):
        # this simulates a whole-sequence mismatch / Key mix-up
        neighbors = neighbors.clone()
        keys = keys.clone()
        for index in range(neighbors.shape[1]):
            neighbors[:, index] = other(neighbors, index)
        for index in range(keys.shape[1]):
            keys[:, index] = other(keys, index)
    else:
        raise ValueError(mode)
    return {**batch, "neighbors": neighbors, "keys": keys}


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
        prealigned=True,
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
        generator = torch.Generator().manual_seed(args.seed)
        psnr_values: list[np.ndarray] = []
        ssim_values: list[np.ndarray] = []
        ms_values: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
                noisy = batch["noisy"].float().div_(255.0)
                clean = batch["clean"].float().div_(255.0)
                neighbors = batch["neighbors"].float().div_(255.0)
                keys = batch["keys"].float().div_(255.0)
                meta = batch["meta"]
                prior = batch["restored"].float().div_(255.0)
                batch = corrupt(
                    {"noisy": noisy, "clean": clean, "neighbors": neighbors, "keys": keys,
                     "meta": meta, "restored": prior},
                    mode, generator,
                )
                output = model(batch["noisy"], batch["neighbors"], batch["keys"], batch["meta"], restored=batch["restored"])
                restored = output["restored"].float()
                error = restored - clean
                mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                psnr_values.append((10.0 * torch.log10(1.0 / mse)).cpu().numpy())
                ssim_values.append(ssim_per_sample(restored, clean).cpu().numpy())
                ms_values.append(ms_ssim_std_per_sample(restored, clean).cpu().numpy())
        psnr = np.concatenate(psnr_values)
        ssim = np.concatenate(ssim_values)
        ms = np.concatenate(ms_values)
        results[mode] = {
            "n": int(psnr.size),
            "psnr": float(psnr.mean()),
            "ssim": float(ssim.mean()),
            "ms_ssim_std": float(ms.mean()),
            "tier_c": float(np.mean((psnr >= 25) & (ssim >= 0.90))),
            "tier_b": float(np.mean((psnr >= 30) & (ssim >= 0.95))),
        }
        print(
            f"{mode:<16} psnr={results[mode]['psnr']:.3f} ssim={results[mode]['ssim']:.4f} "
            f"tierC={results[mode]['tier_c']:.1%}"
        )

    payload = {
        "condition": args.condition,
        "checkpoint": str(args.checkpoint),
        "modes": results,
        "note": "wrong references are taken from other samples in the batch (a different frame/sequence)",
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"json -> {args.out}")


if __name__ == "__main__":
    main()
