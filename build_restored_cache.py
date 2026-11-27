r"""Pre-generate "restored neighbour" frames (two-pass inference, pass 1).

For every frame of one condition we write a restored version into an array cache
with the same layout as ``clean.npy`` (``[sequence, frame, H, W]``, uint8):

* Key frames are copied from ``clean`` (the system's anchor frames are lossless
  references, so no restoration is needed).
* Non-Key frames are restored by the already-trained single-reference model
  (``warp`` v2 by default) using the GOP Clean-Keys as references.

The window prototype then reads neighbours from this cache instead of the raw
received frames, which is what makes the multi-frame averaging meaningful: at
-70 dB the raw neighbours are 14.9 dB while the restored ones are ~24 dB.

    & $py .\build_restored_cache.py --data-root data/metaiot_received_dataset `
        --condition=-70dB --cache data/array_cache_severe `
        --checkpoint runs/warp_neg70_cleankey_v2_20k/best.pt `
        --out data/array_cache_restored_neg70
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data import MetaIoTFrameDataset, add_batch_key_diffs, collate_records
from models import build_model
from window_models_v2 import build_window_model_v2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", default="warp")
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-frames", type=int, default=0)
    # Recursion: instead of a single-reference model, use the window model with
    # its own (previous-pass) neighbour cache to produce the next pass.
    parser.add_argument("--arch", default="single", choices=("single", "v2"))
    parser.add_argument("--neighbors", default="-2,-1,1,2")
    parser.add_argument("--restored-cache", default=None, help="previous-pass cache used as neighbours")
    parser.add_argument("--no-clean-keys", action="store_true")
    return parser.parse_args()


class AllFrames(Dataset):
    """Every frame of a condition (key frames included), for full-coverage inference."""

    def __init__(self, data_root: str, metadata_dir: Path, condition: str, cache: str):
        from data import read_jsonl

        records = []
        for split in ("train", "val", "test"):
            for record in read_jsonl(metadata_dir / f"{split}.jsonl"):
                if record["condition"] == condition:
                    records.append(record)
        self.records = records
        self.condition = condition
        self.clean = np.asarray(np.load(Path(cache) / "clean.npy", mmap_mode="r"))
        self.noisy = np.asarray(np.load(Path(cache) / "noisy" / f"{condition}.npy", mmap_mode="r"))

    def __len__(self) -> int:
        return len(self.records)

    def _frame(self, array: np.ndarray, sequence: int, frame: int) -> torch.Tensor:
        frame = int(min(max(frame, 0), array.shape[1] - 1))
        return torch.from_numpy(np.ascontiguousarray(array[sequence, frame])).float().div_(255.0).unsqueeze(0)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        sequence = int(record["sequence_id"])
        frame = int(record["frame"])
        noisy = self._frame(self.noisy, sequence, frame)
        return {
            "noisy": noisy,
            "clean": self._frame(self.clean, sequence, frame),
            "prev_key": self._frame(self.clean, sequence, int(record["prev_key_index"])),
            "next_key": self._frame(self.clean, sequence, int(record["next_key_index"])),
            "meta": torch.tensor(
                [
                    float(record.get("is_key", False)),
                    float(record.get("prev_key_valid", 1)),
                    float(record.get("next_key_valid", 1)),
                    float(record.get("relative_time", 0.0)),
                    float(record.get("gop", 10)) / 40.0,
                    max(min(float(record.get("snr_db") or 0.0) / 70.0, 1.0), -1.0),
                    float(record.get("condition_type", "snr") == "snr"),
                    0.0, 0.0, 0.0,
                ],
                dtype=torch.float32,
            ),
            "sequence": str(record["sequence"]),
            "sequence_id": sequence,
            "frame": frame,
            "condition": str(record["condition"]),
            "is_key": bool(record.get("is_key", False)),
        }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root)
    metadata_dir = Path(args.metadata_dir) if args.metadata_dir else data_root / "metadata"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean = np.load(Path(args.cache) / "clean.npy", mmap_mode="r")
    shape = clean.shape
    output = np.lib.format.open_memmap(
        out_dir / "restored.npy", mode="w+", dtype=np.uint8, shape=shape
    )
    output[:] = np.asarray(clean)  # default: Key frames and anything not visited stays clean

    dataset = AllFrames(str(data_root), metadata_dir, args.condition, args.cache)
    if args.max_frames:
        dataset.records = dataset.records[: args.max_frames]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        pin_memory=True, collate_fn=collate_records)
    offsets = [int(part) for part in args.neighbors.split(",") if part.strip()]
    use_window = args.arch == "v2"
    if use_window:
        model = build_window_model_v2(
            base=args.base,
            num_neighbors=len(offsets),
            num_keys=0 if args.no_clean_keys else 2,
        ).to(device)
        if args.restored_cache is None:
            raise ValueError("--restored-cache is required for --arch v2")
        neighbor_array = np.load(Path(args.restored_cache) / "restored.npy", mmap_mode="r")
    else:
        model = build_model(args.model, base=args.base).to(device)
        neighbor_array = None
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    processed = 0
    with torch.no_grad():
        for batch in loader:
            noisy = batch["noisy"].to(device)
            prev_key = batch["prev_key"].to(device)
            next_key = batch["next_key"].to(device)
            meta = batch["meta"].to(device)
            if use_window:
                frames_tensor = []
                for index in range(noisy.shape[0]):
                    sequence = int(batch["sequence_id"][index])
                    frame = int(batch["frame"][index])
                    window = [
                        np.asarray(neighbor_array[sequence, int(min(max(frame + offset, 0), neighbor_array.shape[1] - 1))])
                        for offset in offsets
                    ]
                    frames_tensor.append(torch.from_numpy(np.stack(window)[:, None, :, :]))
                neighbors = (
                    torch.stack(frames_tensor).to(device).float().div_(255.0)
                )
                keys = None
                if not args.no_clean_keys:
                    keys = torch.stack([prev_key, next_key], dim=1)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    output_pred = model(noisy, neighbors, keys, meta)
            else:
                diff_batch = {"noisy": noisy, "prev_key": prev_key, "next_key": next_key, "meta": meta}
                add_batch_key_diffs(diff_batch)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    output_pred = model(noisy, prev_key, next_key, diff_batch["meta"])
            restored = (output_pred["restored"].float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            for index, (sequence_id, frame) in enumerate(zip(batch["sequence_id"], batch["frame"])):
                # Key frames stay clean: they are the system's lossless anchors and
                # must not be replaced by a degraded restoration.
                if batch["is_key"][index]:
                    continue
                output[int(sequence_id), int(frame)] = restored[index, 0].cpu().numpy()
            processed += restored.shape[0]
            if processed % 3200 < args.batch_size:
                print(f"  {processed}/{len(dataset)} frames", flush=True)
    output.flush()
    summary = {
        "condition": args.condition,
        "checkpoint": args.checkpoint,
        "arch": args.arch,
        "neighbors": args.neighbors,
        "previous_cache": args.restored_cache,
        "frames_written": processed,
        "shape": list(shape),
        "note": "Key frames keep the clean image; non-Key frames are the single-reference model output",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
