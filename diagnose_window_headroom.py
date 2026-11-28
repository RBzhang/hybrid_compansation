r"""Diagnose how much the multi-frame window model can still gain from references.

The doc-level question is "is the reference branch alive and how much headroom is
left?". This script answers it for a trained ``window`` v2 model by replacing its
reference inputs with controlled substitutes and re-running the *same* weights:

  normal         restored neighbours + clean GOP keys (the published setting)
  perfect_adj    clean t±1/t±2 neighbours + clean keys (perfect, but still 1-2 frames away)
  self           clean *target* used as every reference (information-leak ceiling)
  keys_off       neighbours as usual, keys replaced by the noisy target
  neighbours_off keys as usual, neighbours replaced by the noisy target

``perfect_adj`` isolates the alignment path: references are perfect, only their
temporal distance remains. ``self`` isolates the fusion path: distance is zero and
the only remaining error is what the fusion/decoder throws away.

Run:

    & $py .\diagnose_window_headroom.py `
        --data-root 'data/metaiot_received_dataset' --condition wireless `
        --cache 'data/array_cache_severe' `
        --restored-cache 'data/array_cache_restored_wireless' `
        --checkpoint 'runs/window_wireless_v2_20k/best.pt' `
        --out 'runs/diagnostics/window_headroom_wireless.json'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from losses import ms_ssim_std_per_sample, ssim_per_sample
from window_data import WindowDataset, window_collate
from window_models_v2 import build_window_model_v2

MODES = ("normal", "perfect_adj", "self", "keys_off", "neighbours_off", "prewarped", "prewarped_clean")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--restored-cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--neighbor-offsets", default="-2,-1,1,2")
    parser.add_argument("--crop-size", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def take(array: np.ndarray, sequence: int, frame: int) -> np.ndarray:
    frame = int(min(max(frame, 0), array.shape[1] - 1))
    return array[int(sequence), frame]


def stack_frames(array: np.ndarray, positions: list[tuple[int, int]]) -> torch.Tensor:
    values = [take(array, sequence, frame) for sequence, frame in positions]
    return torch.from_numpy(np.stack(values)).float().div_(255.0).unsqueeze(1)


def farneback(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(source, reference, None, 0.5, 3, 21, 5, 7, 1.5, 0)


def warp_image(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    height, width = image.shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return cv2.remap(
        image,
        grid_x + flow[..., 0],
        grid_y + flow[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def main() -> None:
    args = parse_args()
    offsets = tuple(int(value) for value in args.neighbor_offsets.split(",") if value.strip())
    dataset = WindowDataset(
        data_root=args.data_root,
        split=args.split,
        condition=args.condition,
        cache=args.cache,
        neighbor_offsets=offsets,
        use_clean_keys=True,
        crop_size=args.crop_size,
        train=False,
        preload=True,
        neighbor_source="restored",
        restored_cache=args.restored_cache,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=window_collate,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_window_model_v2(base=args.base, num_neighbors=len(offsets), num_keys=2).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    record_index = {
        (int(record["sequence_id"]), int(record["frame"])): record for record in dataset.records
    }
    clean_array = np.asarray(dataset.clean)
    noisy_array = np.asarray(dataset.noisy)
    restored_array = np.asarray(dataset.neighbors)

    results: dict[str, dict] = {}
    for mode in [value for value in args.modes.split(",") if value.strip()]:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        psnr_values: list[np.ndarray] = []
        ssim_values: list[np.ndarray] = []
        ms_values: list[np.ndarray] = []
        weights: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                positions = list(zip(batch["sequence_id"], batch["frame"]))
                noisy = batch["noisy"].to(device).float().div_(255.0)
                clean = batch["clean"].to(device).float().div_(255.0)
                meta = batch["meta"].to(device)

                def clean_keys() -> torch.Tensor:
                    return torch.stack(
                        [
                            stack_frames(
                                clean_array,
                                [
                                    (int(sequence), int(record_index[(int(sequence), int(frame))]["prev_key_index"]))
                                    for sequence, frame in positions
                                ],
                            ),
                            stack_frames(
                                clean_array,
                                [
                                    (int(sequence), int(record_index[(int(sequence), int(frame))]["next_key_index"]))
                                    for sequence, frame in positions
                                ],
                            ),
                        ],
                        dim=1,
                    ).to(device)

                def noisy_as_references(count: int) -> torch.Tensor:
                    base = noisy.unsqueeze(1).repeat(1, count, 1, 1, 1)
                    return base

                def prewarped_frames(neighbour_array: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
                    """Warp references with Farneback flow estimated from the *restored* target."""
                    restored_target = [take(restored_array, s, f) for s, f in positions]
                    neighbours = []
                    for offset in offsets:
                        warped = []
                        for (s, f), target in zip(positions, restored_target):
                            reference = take(neighbour_array, s, f + offset)
                            warped.append(warp_image(reference, farneback(target, reference)))
                        neighbours.append(
                            torch.from_numpy(np.stack(warped)).float().div_(255.0).unsqueeze(1)
                        )
                    keys = []
                    for key_name in ("prev_key_index", "next_key_index"):
                        warped = []
                        for (s, f), target in zip(positions, restored_target):
                            key_index = int(record_index[(s, f)][key_name])
                            reference = take(clean_array, s, key_index)
                            warped.append(warp_image(reference, farneback(target, reference)))
                        keys.append(torch.from_numpy(np.stack(warped)).float().div_(255.0).unsqueeze(1))
                    return torch.stack(neighbours, dim=1), torch.stack(keys, dim=1)

                if mode == "normal":
                    neighbours = torch.stack(
                        [stack_frames(restored_array, [(s, f + offset) for s, f in positions]) for offset in offsets],
                        dim=1,
                    ).to(device)
                    keys = clean_keys()
                elif mode == "perfect_adj":
                    neighbours = torch.stack(
                        [stack_frames(clean_array, [(s, f + offset) for s, f in positions]) for offset in offsets],
                        dim=1,
                    ).to(device)
                    keys = clean_keys()
                elif mode == "self":
                    neighbours = clean.unsqueeze(1).repeat(1, len(offsets), 1, 1, 1)
                    keys = clean.unsqueeze(1).repeat(1, 2, 1, 1, 1)
                elif mode == "keys_off":
                    neighbours = torch.stack(
                        [stack_frames(restored_array, [(s, f + offset) for s, f in positions]) for offset in offsets],
                        dim=1,
                    ).to(device)
                    keys = noisy_as_references(2)
                elif mode == "neighbours_off":
                    neighbours = noisy_as_references(len(offsets))
                    keys = clean_keys()
                elif mode == "prewarped":
                    neighbours, keys = prewarped_frames(restored_array)
                    neighbours = neighbours.to(device)
                    keys = keys.to(device)
                elif mode == "prewarped_clean":
                    neighbours, keys = prewarped_frames(clean_array)
                    neighbours = neighbours.to(device)
                    keys = keys.to(device)
                else:  # pragma: no cover
                    raise ValueError(mode)

                output = model(noisy, neighbours, keys, meta)
                restored = output["restored"]
                error = restored - clean
                mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                psnr_values.append((10.0 * torch.log10(1.0 / mse)).cpu().numpy())
                ssim_values.append(ssim_per_sample(restored, clean).cpu().numpy())
                ms_values.append(ms_ssim_std_per_sample(restored, clean).cpu().numpy())
                if "reference_weights" in output:
                    weights.append(output["reference_weights"].cpu().numpy())

        psnr = np.concatenate(psnr_values)
        ssim = np.concatenate(ssim_values)
        ms_ssim = np.concatenate(ms_values)
        results[mode] = {
            "count": int(len(psnr)),
            "psnr": float(psnr.mean()),
            "psnr_p5": float(np.percentile(psnr, 5)),
            "ssim": float(ssim.mean()),
            "ms_ssim_std": float(ms_ssim.mean()),
            "tier_c": float(np.mean((psnr >= 25.0) & (ssim >= 0.90))),
            "tier_b": float(np.mean((psnr >= 30.0) & (ssim >= 0.95))),
        }
        if weights:
            results[mode]["mean_reference_weights"] = np.concatenate(weights).mean(axis=0).tolist()
        print(
            f"{mode:<16} psnr={results[mode]['psnr']:.3f} ssim={results[mode]['ssim']:.4f} "
            f"tierC={results[mode]['tier_c']:.1%} tierB={results[mode]['tier_b']:.1%}"
            + (
                "  w=" + ",".join(f"{value:.3f}" for value in results[mode]["mean_reference_weights"])
                if weights
                else ""
            )
        )

    payload = {
        "condition": args.condition,
        "checkpoint": str(args.checkpoint),
        "restored_cache": str(args.restored_cache),
        "neighbor_offsets": list(offsets),
        "modes": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"json -> {args.out}")


if __name__ == "__main__":
    main()
