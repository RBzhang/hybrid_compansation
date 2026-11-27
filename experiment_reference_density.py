r"""How much would denser / better references buy us?

The published protocol supplies the previous and next GOP Key (about 10 frames
away). At -70 dB the model still sits at 24.3 dB PSNR, i.e. below the "Tier C"
acceptance gate. This script keeps the network and the checkpoint fixed and only
changes the two reference frames, to separate two causes:

1. the network cannot use the information it is given (no gain from better refs);
2. the references themselves are too far away / too degraded (large gain from
   closer or cleaner refs).

Variants (same checkpoint, same test No-Key frames):

* ``gop_clean``   — published protocol: clean Key at the GOP boundaries
* ``adj1_clean``  — clean frames at t-1 and t+1 (1-frame gap)
* ``adj2_clean``  — clean frames at t-2 and t+2
* ``adj1_noisy``  — received frames at t-1 and t+1 (proxy for "restored
                    neighbours", which are much better than the raw received
                    frames, so this is a conservative lower bound for a
                    recurrent design)
* ``adj1_clean_prev_only`` — clean t-1 plus the current frame reused as the
                    "next" reference (unidirectional setting)

Example
-------
    & $py .\experiment_reference_density.py `
        --data-root data/metaiot_received_dataset `
        --condition=-70dB --cache data/array_cache_severe `
        --checkpoint runs/warp_neg70_cleankey_v2_20k/best.pt `
        --out runs/fidelity_2026_11_25/reference_density_neg70.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data import add_batch_key_diffs, collate_records, read_jsonl
from losses import ms_ssim_std_per_sample, ssim_per_sample
from models import build_model

VARIANTS = {
    "gop_clean": ("manifest", "clean"),
    # Diagnostic: hand the model the *target frame itself* as both references.
    # If the output does not improve, the reference branch is effectively unused.
    "self_clean": ("self", "clean"),
    "adj1_clean": (1, "clean"),
    "adj2_clean": (2, "clean"),
    "adj1_noisy": (1, "noisy"),
    "adj1_clean_prev_only": ("prev_only", "clean"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True, help="array cache root (clean.npy + noisy/<cond>.npy)")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", default="warp")
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--crop-size", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


class ReferenceVariantDataset(Dataset):
    """Test No-Key frames with configurable reference frames."""

    def __init__(
        self,
        data_root: str | Path,
        metadata_dir: Path,
        split: str,
        condition: str,
        cache: str | Path,
        variant: str,
        crop_size: int,
    ):
        self.crop_size = crop_size
        self.records = [
            record
            for record in read_jsonl(metadata_dir / f"{split}.jsonl")
            if record["condition"] == condition and not bool(record["is_key"])
        ]
        cache = Path(cache)
        self.clean = np.load(cache / "clean.npy", mmap_mode="r")
        self.noisy = np.load(cache / "noisy" / f"{condition}.npy", mmap_mode="r")
        self.variant = variant

    def __len__(self) -> int:
        return len(self.records)

    def _slice(self, array: np.ndarray, sequence: int, frame: int) -> torch.Tensor:
        frame = int(min(max(frame, 0), array.shape[1] - 1))
        return torch.from_numpy(np.asarray(array[sequence, frame]).copy()).float().div_(255.0).unsqueeze(0)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        sequence = int(record["sequence_id"])
        frame = int(record["frame"])
        noisy = self._slice(self.noisy, sequence, frame)
        clean = self._slice(self.clean, sequence, frame)
        offset, source = VARIANTS[self.variant]
        if offset == "self":
            prev_key = clean.clone()
            next_key = clean.clone()
        elif offset == "manifest":
            prev_key = self._slice(self.clean, sequence, int(record["prev_key_index"]))
            next_key = self._slice(self.clean, sequence, int(record["next_key_index"]))
        elif offset == "prev_only":
            prev_key = self._slice(self.clean, sequence, frame - 1)
            # Reuse the current observation so the tensor stays shape valid.
            next_key = noisy
        else:
            arrays = self.clean if source == "clean" else self.noisy
            prev_key = self._slice(arrays, sequence, frame - int(offset))
            next_key = self._slice(arrays, sequence, frame + int(offset))
        if self.crop_size > 0:
            pass  # full-frame evaluation only; kept for signature compatibility
        meta = torch.tensor(
            [
                0.0,
                float(record.get("prev_key_valid", 1)),
                float(record.get("next_key_valid", 1)),
                float(record.get("relative_time", 0.0)),
                float(record.get("gop", 10)) / 40.0,
                max(min(float(record.get("snr_db") or 0.0) / 70.0, 1.0), -1.0),
                float(record.get("condition_type", "snr") == "snr"),
                0.0,
                0.0,
                0.0,
            ],
            dtype=torch.float32,
        )
        return {
            "noisy": noisy,
            "clean": clean,
            "prev_key": prev_key,
            "next_key": next_key,
            "meta": meta,
            "sequence": str(record["sequence"]),
            "sequence_id": sequence,
            "frame": frame,
            "condition": condition_of(record),
            "is_key": False,
        }


def condition_of(record: dict) -> str:
    return str(record["condition"])


def evaluate_variant(args, device, model, variant: str) -> dict[str, object]:
    dataset = ReferenceVariantDataset(
        args.data_root,
        Path(args.metadata_dir) if args.metadata_dir else Path(args.data_root) / "metadata",
        args.split,
        args.condition,
        args.cache,
        variant,
        args.crop_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=collate_records,
    )
    psnr_list: list[float] = []
    ssim_list: list[float] = []
    ms_list: list[float] = []
    with torch.no_grad():
        for batch in loader:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            prev_key = batch["prev_key"].to(device, non_blocking=True)
            next_key = batch["next_key"].to(device, non_blocking=True)
            meta = batch["meta"].to(device, non_blocking=True)
            diff_batch = {"noisy": noisy, "prev_key": prev_key, "next_key": next_key, "meta": meta}
            add_batch_key_diffs(diff_batch)
            meta = diff_batch["meta"]
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.float32,
                enabled=device.type == "cuda",
            ):
                output = model(noisy, prev_key, next_key, meta)
            restored = output["restored"].float().clamp(0.0, 1.0)
            mse = (restored - clean).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
            psnr_list.extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
            ssim_list.extend(ssim_per_sample(restored, clean).cpu().tolist())
            ms_list.extend(ms_ssim_std_per_sample(restored, clean).cpu().tolist())
    psnr = np.asarray(psnr_list)
    ssim = np.asarray(ssim_list)
    ms_ssim = np.asarray(ms_list)
    return {
        "variant": variant,
        "count": int(psnr.size),
        "psnr_mean": float(psnr.mean()),
        "psnr_p5": float(np.percentile(psnr, 5)),
        "ssim_mean": float(ssim.mean()),
        "ms_ssim_std_mean": float(ms_ssim.mean()),
        "tier_c_pass_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
        "tier_b_pass_rate": float(((psnr >= 30) & (ssim >= 0.95)).mean()),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, base=args.base).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    report = {
        "protocol": {
            "condition": args.condition,
            "split": args.split,
            "checkpoint": args.checkpoint,
            "crop_size": args.crop_size,
            "note": "same checkpoint; only the two reference frames change",
        },
        "variants": [],
    }
    for variant in VARIANTS:
        result = evaluate_variant(args, device, model, variant)
        report["variants"].append(result)
        print(
            f"{variant:<24} PSNR={result['psnr_mean']:.3f} SSIM={result['ssim_mean']:.4f} "
            f"MS-SSIM={result['ms_ssim_std_mean']:.4f} tierC={result['tier_c_pass_rate']:.1%}",
            flush=True,
        )
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
