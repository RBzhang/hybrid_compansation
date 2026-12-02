r"""Temporal-consistency metrics for a window-v3 checkpoint.

LPIPS needs ImageNet/VGG weights that are not available offline on this machine,
so this script reports two reference-free temporal metrics instead:

  warp_error   mean |warp(X_t -> t+1) - X_{t+1}| over consecutive frames, with the
               flow estimated by Farneback on the clean pair (same flow for both sequences)
               (lower is better; the clean sequence is the reference floor)
  flicker      mean | (X_{t+1}-X_t) - (C_{t+1}-C_t) |, i.e. how much the frame
               difference deviates from the clean one (lower is better)

Both are reported for the restored sequence and, as a floor, for the clean
sequence; the ratio is the headline number.

    & $py .\evaluate_temporal_consistency.py --condition 0dB `
        --cache data/array_cache_0dB `
        --restored-cache data/array_cache_restored_nafnet_0dB `
        --warped-cache data/array_cache_warped_nafnet_0dB `
        --checkpoint runs/window_v3_nafnet_0dB_ssim_heavy_v1/best.pt `
        --out runs/diagnostics/temporal_0dB.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from warped_data import WarpedWindowDataset
from window_data import window_collate
from window_models_v3 import build_window_model_v3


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
    parser.add_argument("--border", type=int, default=8)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def compute_flow(prev: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(prev, nxt, None, 0.5, 3, 21, 3, 5, 1.2, 0)


def warp_with(prev: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = prev.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]
    return cv2.remap(prev, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def valid_mask(shape: tuple[int, int], border: int) -> np.ndarray:
    h, w = shape
    mask = np.ones((h, w), dtype=bool)
    mask[:border] = mask[-border:] = False
    mask[:, :border] = mask[:, -border:] = False
    return mask


def main() -> None:
    args = parse_args()
    offsets = [int(part) for part in args.neighbors.split(",") if part.strip()]
    dataset = WarpedWindowDataset(
        data_root=args.data_root, split=args.split, condition=args.condition,
        cache=args.cache, warped_cache=args.warped_cache,
        restored_cache=args.restored_cache, neighbor_offsets=offsets,
        crop_size=0, train=False, prealigned=True,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=window_collate)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_window_model_v3(base=args.base, num_neighbors=len(offsets), num_keys=2).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False)["model"])
    model.eval()

    frames: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            noisy = batch["noisy"].float().div_(255.0)
            neighbors = batch["neighbors"].float().div_(255.0)
            keys = batch["keys"].float().div_(255.0)
            prior = batch["restored"].float().div_(255.0)
            output = model(noisy, neighbors, keys, batch["meta"], restored=prior)["restored"].float()
            restored = (output * 255.0).round().clamp(0, 255).byte().cpu().numpy()
            clean = batch["clean"].cpu().numpy().astype(np.uint8)
            for index in range(restored.shape[0]):
                sequence = int(batch["sequence_id"][index])
                frame = int(batch["frame"][index])
                frames[sequence][frame] = (restored[index, 0], clean[index, 0])

    warp_restored, warp_clean = [], []
    flicker = []
    pairs = 0
    for sequence, by_frame in frames.items():
        ordered = sorted(by_frame)
        for current, following in zip(ordered, ordered[1:]):
            if following != current + 1:
                continue
            r0, c0 = by_frame[current]
            r1, c1 = by_frame[following]
            # estimate the motion on the *clean* pair so that the floor is not
            # dominated by flow failures on degraded frames, then apply the same
            # flow to the restored pair
            flow = compute_flow(c0, c1)
            mask = valid_mask(c0.shape, args.border)
            w_r = warp_with(r0.astype(np.float32), flow)
            w_c = warp_with(c0.astype(np.float32), flow)
            warp_restored.append(float(np.abs(w_r - r1)[mask].mean()))
            warp_clean.append(float(np.abs(w_c - c1)[mask].mean()))
            flicker.append(float(np.abs((r1.astype(np.float32) - r0) -
                                        (c1.astype(np.float32) - c0))[mask].mean()))
            pairs += 1

    wr = float(np.mean(warp_restored))
    wc = float(np.mean(warp_clean))
    fl = float(np.mean(flicker))
    result = {
        "condition": args.condition,
        "checkpoint": args.checkpoint,
        "pairs": pairs,
        "warp_error_restored": wr,
        "warp_error_clean": wc,
        "warp_error_ratio": wr / max(wc, 1e-6),
        "flicker_restored_vs_clean": fl,
        "note": "Farneback flow on each sequence itself; LPIPS unavailable offline",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{args.condition:<9} pairs={pairs:>4} warp_restored={wr:.3f} warp_clean={wc:.3f} "
          f"ratio={result['warp_error_ratio']:.2f} flicker={fl:.3f}")


if __name__ == "__main__":
    main()
