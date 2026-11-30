"""Dataset for window v3: pre-aligned references + single-frame restoration.

Reads the memmaps produced by ``build_warped_reference_cache.py`` (references
already warped onto the target frame) and the single-frame restored cache, so the
network no longer has to estimate large motion itself.

Every frame follows the corrected GOP rule for the two clean Key references.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from data import CONDITION_ORDER, _safe_float, read_jsonl


class WarpedWindowDataset(Dataset):
    CONDITION_TO_ID = {name: index for index, name in enumerate(CONDITION_ORDER)}

    def __init__(
        self,
        data_root: str | Path,
        split: str,
        condition: str,
        cache: str | Path,
        warped_cache: str | Path | None = None,
        restored_cache: str | Path | None = None,
        metadata_dir: str | Path | None = None,
        neighbor_offsets: Iterable[int] = (-2, -1, 1, 2),
        crop_size: int = 128,
        train: bool | None = None,
        preload: bool = False,
        prealigned: bool = True,
    ):
        self.data_root = Path(data_root)
        self.condition = condition
        self.offsets = tuple(int(offset) for offset in neighbor_offsets)
        self.crop_size = crop_size
        self.train = (split == "train") if train is None else train
        self.prealigned = prealigned
        metadata_dir = Path(metadata_dir) if metadata_dir else self.data_root / "metadata"
        self.records = [
            record
            for record in read_jsonl(metadata_dir / f"{split}.jsonl")
            if record["condition"] == condition and not bool(record["is_key"])
        ]
        cache = Path(cache)
        restored_cache = Path(restored_cache)
        self.clean = np.load(cache / "clean.npy", mmap_mode="r")
        self.noisy = np.load(cache / "noisy" / f"{condition}.npy", mmap_mode="r")
        self.restored = np.load(restored_cache / "restored.npy", mmap_mode="r")
        if prealigned:
            if warped_cache is None:
                raise ValueError("prealigned=True needs warped_cache")
            warped_cache = Path(warped_cache)
            self.neighbors = np.load(warped_cache / "warped_neighbors.npy", mmap_mode="r")
            self.keys = np.load(warped_cache / "warped_keys.npy", mmap_mode="r")
            if self.neighbors.shape[2] != len(self.offsets):
                raise ValueError(
                    f"warped cache has {self.neighbors.shape[2]} neighbours but {len(self.offsets)} offsets"
                )
        else:
            # joint training reads the *unaligned* restored neighbours and clean Keys
            self.neighbors = self.restored
            self.keys = self.clean
        if preload:
            for name in ("clean", "noisy", "restored"):
                setattr(self, name, np.asarray(getattr(self, name)))

    def __len__(self) -> int:
        return len(self.records)

    def _frame(self, array: np.ndarray, sequence: int, frame: int) -> torch.Tensor:
        frame = int(min(max(frame, 0), array.shape[1] - 1))
        return torch.from_numpy(np.ascontiguousarray(array[sequence, frame])).unsqueeze(0)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        sequence = int(record["sequence_id"])
        frame = int(record["frame"])
        noisy = self._frame(self.noisy, sequence, frame)
        clean = self._frame(self.clean, sequence, frame)
        restored = self._frame(self.restored, sequence, frame)
        if self.prealigned:
            neighbors = torch.stack(
                [
                    torch.from_numpy(np.ascontiguousarray(self.neighbors[sequence, frame, index])).unsqueeze(0)
                    for index in range(len(self.offsets))
                ]
            )
            keys = torch.stack(
                [
                    torch.from_numpy(np.ascontiguousarray(self.keys[sequence, frame, 0])).unsqueeze(0),
                    torch.from_numpy(np.ascontiguousarray(self.keys[sequence, frame, 1])).unsqueeze(0),
                ]
            )
            clean_neighbors = None
            clean_keys = None
        else:
            neighbors = torch.stack(
                [self._frame(self.restored, sequence, frame + offset) for offset in self.offsets]
            )
            keys = torch.stack(
                [
                    self._frame(self.clean, sequence, int(record["prev_key_index"])),
                    self._frame(self.clean, sequence, int(record["next_key_index"])),
                ]
            )
            clean_neighbors = torch.stack(
                [self._frame(self.clean, sequence, frame + offset) for offset in self.offsets]
            )
            clean_keys = keys.clone()
        meta = torch.tensor(
            [
                float(record.get("prev_key_valid", 1)),
                float(record.get("next_key_valid", 1)),
                _safe_float(record.get("relative_time"), 0.0),
                min(max(_safe_float(record.get("gop"), 10.0) / 40.0, 0.0), 1.0),
                max(min(_safe_float(record.get("snr_db"), 0.0) / 70.0, 1.0), -1.0),
                float(record.get("condition_type", "snr") == "snr"),
                self.CONDITION_TO_ID.get(self.condition, 0) / max(len(CONDITION_ORDER) - 1, 1),
                float(len(self.offsets)) / 8.0,
                0.0,
                0.0,
            ],
            dtype=torch.float32,
        )
        item = {
            "noisy": noisy,
            "clean": clean,
            "restored": restored,
            "neighbors": neighbors,
            "keys": keys,
            "meta": meta,
            "sequence_id": sequence,
            "frame": frame,
            "condition": self.condition,
        }
        if clean_neighbors is not None:
            item["clean_neighbors"] = clean_neighbors
            item["clean_keys"] = clean_keys
        return item
