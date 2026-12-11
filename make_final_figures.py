r"""Qualitative panels for the final single model.

Picks three frames per condition from the per-frame dumps (median gain, high
gain, low/negative gain versus NAFNet), runs the final checkpoint on exactly
those frames, and writes a 2x4 panel: input / single-frame prior / final / clean
with a zoomed crop.

    & $py .\make_final_figures.py --condition 0dB `
        --cache data/array_cache_0dB `
        --restored-cache data/array_cache_restored_nafnet_0dB `
        --warped-cache data/array_cache_warped_nafnet_0dB `
        --checkpoint runs/window_v3_mixed_distill_nofilm_heavy_275k/best.pt `
        --samples runs/window_v3_mixed_distill_nofilm_heavy_275k/test_0dB.samples.jsonl `
        --baseline runs/nafnet_0dB_v1/test_best.samples.jsonl `
        --out-dir docs/figures/final
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from warped_data import WarpedWindowDataset
from window_data import window_collate
from window_models_v3 import build_window_model_v3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--metadata-dir", default=None,
                        help="optional versioned metadata directory (e.g. metadata_wired8)")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--restored-cache", required=True)
    parser.add_argument("--warped-cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--neighbors", default="-2,-1,1,2")
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--out-dir", default="docs/figures/final")
    return parser.parse_args()


def load_rows(path: str) -> dict[tuple[int, int], dict]:
    rows = {}
    for line in Path(path).open("r", encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            rows[(int(row["sequence_id"]), int(row["frame"]))] = row
    return rows


def label(image: np.ndarray, text: str) -> np.ndarray:
    canvas = cv2.copyMakeBorder(image, 18, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(canvas, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def zoom(image: np.ndarray, center: tuple[int, int], size: int = 64, scale: int = 5) -> np.ndarray:
    height, width = image.shape
    y, x = center
    y0 = min(max(y - size // 2, 0), height - size)
    x0 = min(max(x - size // 2, 0), width - size)
    crop = image[y0:y0 + size, x0:x0 + size]
    return cv2.resize(crop, (size * scale, size * scale), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    args = parse_args()
    offsets = [int(part) for part in args.neighbors.split(",") if part.strip()]
    dataset = WarpedWindowDataset(
        data_root=args.data_root, split=args.split, condition=args.condition,
        cache=args.cache, warped_cache=args.warped_cache,
        restored_cache=args.restored_cache, metadata_dir=args.metadata_dir,
        neighbor_offsets=offsets,
        crop_size=0, train=False, prealigned=True,
    )
    index = {(int(record["sequence_id"]), int(record["frame"])): i
             for i, record in enumerate(dataset)}
    samples = load_rows(args.samples)
    baseline = load_rows(args.baseline)
    deltas = []
    for key in set(samples) & set(baseline):
        deltas.append((samples[key]["psnr"] - baseline[key]["psnr"], key))
    deltas.sort()
    picks = [
        ("median", deltas[len(deltas) // 2]),
        ("high", deltas[int(len(deltas) * 0.95)]),
        ("low", deltas[int(len(deltas) * 0.02)]),
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_window_model_v3(base=args.base, num_neighbors=len(offsets), num_keys=2).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False)["model"])
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    with torch.no_grad():
        for name, (delta, key) in picks:
            item = dataset[index[key]]
            batch = window_collate([item])
            noisy = batch["noisy"].to(device).float().div_(255.0)
            neighbors = batch["neighbors"].to(device).float().div_(255.0)
            keys = batch["keys"].to(device).float().div_(255.0)
            prior = batch["restored"].to(device).float().div_(255.0)
            meta = batch["meta"].to(device)
            output = model(noisy, neighbors, keys, meta, restored=prior)["restored"].float()
            to_u8 = lambda tensor: (tensor[0, 0].clamp(0, 1) * 255).round().byte().cpu().numpy()
            panels = [
                ("input", to_u8(noisy)),
                ("single-frame", to_u8(prior)),
                ("final", to_u8(output)),
                ("clean", to_u8(batch["clean"].to(device).float().div_(255.0))),
            ]
            error = ((output - batch["clean"].to(device).float().div_(255.0)) ** 2)[0, 0]
            flat = int(torch.argmax(error).item())
            height, width = error.shape
            center = (flat // width, flat % width)
            top = np.concatenate([label(image, text) for text, image in panels], axis=1)
            bottom = np.concatenate([label(zoom(image, center), f"{text} zoom") for text, image in panels], axis=1)
            canvas = np.concatenate([top, bottom], axis=0)
            filename = out_dir / f"{args.condition.replace('-', 'neg')}_{name}.png"
            cv2.imwrite(str(filename), canvas)
            manifest.append({
                "condition": args.condition, "pick": name, "sequence_id": key[0], "frame": key[1],
                "dpsnr_vs_nafnet": float(delta),
                "psnr_final": float(samples[key]["psnr"]),
                "psnr_nafnet": float(baseline[key]["psnr"]),
                "file": str(filename),
            })
            print(f"{filename}  seq={key[0]} frame={key[1]} dpsnr={delta:+.2f}")
    docs = out_dir / f"{args.condition.replace('-', 'neg')}_manifest.json"
    docs.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
