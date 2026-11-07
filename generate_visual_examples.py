from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import MetaIoTFrameDataset, add_batch_key_diffs, collate_records
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--n0-checkpoint", required=True)
    parser.add_argument("--warp-checkpoint", required=True)
    parser.add_argument("--condition", default="-70dB")
    parser.add_argument("--split", default="test")
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--array-cache-root", default=None)
    parser.add_argument("--num-examples", type=int, default=3)
    parser.add_argument("--out-dir", default="docs/figures")
    parser.add_argument("--seed", type=int, default=20261107)
    return parser.parse_args()


def model_output(
    model: torch.nn.Module,
    model_name: str,
    batch: dict,
    device: torch.device,
) -> torch.Tensor:
    noisy = batch["noisy"].to(device, non_blocking=True)
    prev_key = batch["prev_key"].to(device, non_blocking=True)
    next_key = batch["next_key"].to(device, non_blocking=True)
    meta = batch["meta"].to(device, non_blocking=True)
    if model_name == "warp":
        diff_batch = {
            "noisy": noisy,
            "prev_key": prev_key,
            "next_key": next_key,
            "meta": meta,
        }
        add_batch_key_diffs(diff_batch)
        meta = diff_batch["meta"]
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
        enabled=device.type == "cuda",
    ):
        output = model(noisy, prev_key, next_key, meta)["restored"]
    return output.float().cpu()


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = (pred - target).pow(2).mean().clamp_min(1e-10)
    return float(10.0 * torch.log10(1.0 / mse))


def choose_detail_box(clean: np.ndarray, size: int = 48) -> tuple[int, int, int, int]:
    image = clean.astype(np.float32)
    gx = np.abs(np.diff(image, axis=1, prepend=image[:, :1]))
    gy = np.abs(np.diff(image, axis=0, prepend=image[:1, :]))
    score = gx + gy
    radius = max(size // 2, 1)
    pooled = np.zeros_like(score)
    for y in range(radius, image.shape[0] - radius):
        for x in range(radius, image.shape[1] - radius):
            pooled[y, x] = score[y - radius : y + radius, x - radius : x + radius].mean()
    cy, cx = np.unravel_index(np.argmax(pooled), pooled.shape)
    y0 = max(0, min(int(cy - radius), image.shape[0] - size))
    x0 = max(0, min(int(cx - radius), image.shape[1] - size))
    return x0, y0, x0 + size, y0 + size


def draw_example(
    example: dict,
    output_path: Path,
    condition: str,
) -> None:
    panels = [
        ("Input No-Key", example["noisy"]),
        ("Clean target", example["clean"]),
        ("N0 No-Key restoration", example["n0"]),
        ("Warp + Clean-Key", example["warp"]),
    ]
    x0, y0, x1, y1 = example["box"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), constrained_layout=True)
    for column, (title, image) in enumerate(panels):
        axes[0, column].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[0, column].set_title(title, fontsize=10)
        axes[0, column].axis("off")
        axes[0, column].add_patch(
            plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="red", linewidth=1.4)
        )
        axes[1, column].imshow(image[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
        axes[1, column].axis("off")
        if column == 0:
            axes[1, column].set_title("detail crop", fontsize=10)
    sequence = example["sequence"]
    frame = example["frame"]
    fig.suptitle(
        f"{condition} | sequence {sequence} | frame {frame} | "
        f"N0 {example['n0_psnr']:.2f} dB → Warp {example['warp_psnr']:.2f} dB "
        f"(+{example['gain']:.2f} dB)",
        fontsize=12,
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    dataset = MetaIoTFrameDataset(
        args.data_root,
        split=args.split,
        crop_size=args.crop_size,
        train=False,
        conditions=[args.condition],
        compute_key_diffs=False,
        load_keys=True,
        cache_size=1024,
        array_cache_root=args.array_cache_root,
        key_source="clean",
        non_key_only=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_records,
    )
    n0 = build_model("b0", base=args.base).to(device).eval()
    warp = build_model("warp", base=args.base).to(device).eval()
    n0.load_state_dict(torch.load(args.n0_checkpoint, map_location=device, weights_only=False)["model"])
    warp.load_state_dict(torch.load(args.warp_checkpoint, map_location=device, weights_only=False)["model"])

    records: list[dict] = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            clean = batch["clean"][0].float()
            noisy = batch["noisy"][0].float()
            n0_pred = model_output(n0, "b0", batch, device)[0]
            warp_pred = model_output(warp, "warp", batch, device)[0]
            n0_psnr = psnr(n0_pred, clean)
            warp_psnr = psnr(warp_pred, clean)
            records.append(
                {
                    "index": index,
                    "sequence": batch["sequence"][0],
                    "frame": int(batch["frame"][0]),
                    "gain": warp_psnr - n0_psnr,
                    "n0_psnr": n0_psnr,
                    "warp_psnr": warp_psnr,
                }
            )

    if not records:
        raise RuntimeError("No test records found")
    sorted_records = sorted(records, key=lambda row: row["gain"])
    positions = np.linspace(0, len(sorted_records) - 1, args.num_examples).round().astype(int)
    selected = [sorted_records[int(position)] for position in positions]

    selected_by_index = {row["index"]: row for row in selected}
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_records,
    )
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index not in selected_by_index:
                continue
            clean = batch["clean"][0].float().numpy()
            noisy = batch["noisy"][0].float().numpy()
            n0_pred = model_output(n0, "b0", batch, device)[0].numpy()
            warp_pred = model_output(warp, "warp", batch, device)[0].numpy()
            selected_row = selected_by_index[index]
            example = {
                **selected_row,
                "clean": clean[0],
                "noisy": noisy[0],
                "n0": n0_pred[0],
                "warp": warp_pred[0],
                "box": choose_detail_box(clean[0]),
            }
            filename = f"example_{len(generated) + 1:02d}_{example['sequence']}_f{example['frame']:03d}.png"
            path = output_dir / filename
            draw_example(example, path, args.condition)
            generated.append(
                {
                    "file": str(path),
                    "sequence": example["sequence"],
                    "frame": example["frame"],
                    "n0_psnr": example["n0_psnr"],
                    "warp_psnr": example["warp_psnr"],
                    "gain": example["gain"],
                    "detail_box_xyxy": list(example["box"]),
                }
            )

    summary_path = output_dir / "examples.json"
    summary_path.write_text(
        json.dumps(
            {
                "condition": args.condition,
                "split": args.split,
                "n0_checkpoint": str(args.n0_checkpoint),
                "warp_checkpoint": str(args.warp_checkpoint),
                "selection": "lowest, median and highest per-frame Warp-minus-N0 PSNR gain",
                "examples": generated,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(generated, indent=2))


if __name__ == "__main__":
    main()
