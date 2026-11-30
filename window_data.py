"""Dataset for the multi-frame ("window") prototype.

Returns the degraded target frame, its clean counterpart, a window of received
neighbour frames (both sides) and the two GOP Clean-Keys, plus the same 10-dim
metadata vector used by the existing models.

Kept separate from :mod:`data` so the published single-reference pipeline stays
untouched and reproducible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from data import CONDITION_ORDER, _safe_float, read_jsonl


class WindowDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split: str,
        condition: str,
        cache: str | Path,
        metadata_dir: str | Path | None = None,
        neighbor_offsets: Iterable[int] = (-2, -1, 1, 2),
        use_clean_keys: bool = True,
        crop_size: int = 128,
        train: bool | None = None,
        preload: bool = True,
        neighbor_source: str = "noisy",
        restored_cache: str | Path | None = None,
    ):
        self.data_root = Path(data_root)
        self.condition = condition
        self.offsets = tuple(int(offset) for offset in neighbor_offsets)
        self.use_clean_keys = use_clean_keys
        self.crop_size = crop_size
        self.train = (split == "train") if train is None else train
        metadata_dir = Path(metadata_dir) if metadata_dir else self.data_root / "metadata"
        self.records = [
            record
            for record in read_jsonl(metadata_dir / f"{split}.jsonl")
            if record["condition"] == condition and not bool(record["is_key"])
        ]
        cache = Path(cache)
        if neighbor_source not in {"noisy", "restored"}:
            raise ValueError("neighbor_source must be 'noisy' or 'restored'")
        self.neighbor_source = neighbor_source
        self.clean = np.load(cache / "clean.npy", mmap_mode="r")
        self.noisy = np.load(cache / "noisy" / f"{condition}.npy", mmap_mode="r")
        if neighbor_source == "restored":
            if restored_cache is None:
                raise ValueError("restored_cache is required when neighbor_source='restored'")
            self.neighbors = np.load(Path(restored_cache) / "restored.npy", mmap_mode="r")
        else:
            self.neighbors = self.noisy
        if preload:
            self.clean = np.asarray(self.clean)
            self.noisy = np.asarray(self.noisy)
            self.neighbors = np.asarray(self.neighbors)

    def __len__(self) -> int:
        return len(self.records)

    def _frame(self, array: np.ndarray, sequence: int, frame: int) -> torch.Tensor:
        # uint8 is kept on the CPU side and converted to float on the GPU: the
        # per-sample float conversion was the data-pipeline bottleneck.
        frame = int(min(max(frame, 0), array.shape[1] - 1))
        return torch.from_numpy(np.ascontiguousarray(array[sequence, frame])).unsqueeze(0)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        sequence = int(record["sequence_id"])
        frame = int(record["frame"])
        noisy = self._frame(self.noisy, sequence, frame)
        clean = self._frame(self.clean, sequence, frame)
        neighbors = torch.stack([self._frame(self.neighbors, sequence, frame + offset) for offset in self.offsets])
        if self.use_clean_keys:
            keys = torch.stack(
                [
                    self._frame(self.clean, sequence, int(record["prev_key_index"])),
                    self._frame(self.clean, sequence, int(record["next_key_index"])),
                ]
            )
        else:
            keys = torch.zeros(0, 1, *noisy.shape[-2:], dtype=torch.uint8)
        meta = torch.tensor(
            [
                float(record.get("prev_key_valid", 1)),
                float(record.get("next_key_valid", 1)),
                _safe_float(record.get("relative_time"), 0.0),
                min(max(_safe_float(record.get("gop"), 10.0) / 40.0, 0.0), 1.0),
                max(min(_safe_float(record.get("snr_db"), 0.0) / 70.0, 1.0), -1.0),
                float(record.get("condition_type", "snr") == "snr"),
                CONDITION_TO_ID.get(self.condition, 0) / max(len(CONDITION_ORDER) - 1, 1),
                float(len(self.offsets)) / 8.0,
                0.0,
                0.0,
            ],
            dtype=torch.float32,
        )
        return {
            "noisy": noisy,
            "clean": clean,
            "neighbors": neighbors,
            "keys": keys,
            "meta": meta,
            "sequence_id": sequence,
            "frame": frame,
            "condition": self.condition,
        }


def condition_to_id(condition: str) -> int:
    return CONDITION_TO_ID.get(condition, 0)


CONDITION_TO_ID = {name: index for index, name in enumerate(CONDITION_ORDER)}


def window_collate(batch: list[dict]) -> dict:
    result = {
        "noisy": torch.stack([item["noisy"] for item in batch]),
        "clean": torch.stack([item["clean"] for item in batch]),
        "neighbors": torch.stack([item["neighbors"] for item in batch]),
        "meta": torch.stack([item["meta"] for item in batch]),
    }
    if all(item["keys"].shape[0] > 0 for item in batch):
        result["keys"] = torch.stack([item["keys"] for item in batch])
    else:
        result["keys"] = None
    if all("restored" in item for item in batch):
        result["restored"] = torch.stack([item["restored"] for item in batch])
    if all("clean_neighbors" in item for item in batch):
        result["clean_neighbors"] = torch.stack([item["clean_neighbors"] for item in batch])
        result["clean_keys"] = torch.stack([item["clean_keys"] for item in batch])
    for key in ("sequence_id", "frame", "condition"):
        result[key] = [item[key] for item in batch]
    return result


def shared_window_crop(batch: dict, crop_size: int, train: bool) -> dict:
    """Apply the same spatial crop/flip to every tensor of the batch."""
    import random

    if crop_size <= 0:
        return batch
    height, width = batch["noisy"].shape[-2:]
    if crop_size > height or crop_size > width:
        raise ValueError(f"crop_size={crop_size} invalid for {(height, width)}")
    top = random.randint(0, height - crop_size) if train else (height - crop_size) // 2
    left = random.randint(0, width - crop_size) if train else (width - crop_size) // 2
    flip = train and random.random() < 0.5

    def apply(tensor: torch.Tensor) -> torch.Tensor:
        if tensor is None:
            return None
        shape = tensor.shape
        flat = tensor.reshape(-1, 1, shape[-2], shape[-1])
        cropped = flat[..., top : top + crop_size, left : left + crop_size]
        if flip:
            cropped = torch.flip(cropped, dims=[3])
        return cropped.reshape(*shape[:-2], crop_size, crop_size)

    for key in ("noisy", "clean", "neighbors", "keys", "restored", "clean_neighbors", "clean_keys"):
        if key in batch and batch[key] is not None:
            batch[key] = apply(batch[key])
    return batch
