"""Dataset for the Xiph capture (32 variable-length scenes, 5 pixel rates).

Protocol (mirrors the REDS ``analog_data`` protocol so results are comparable):

* the sender frame is the clean target; every ``gop``-th frame of a scene is a
  clean digital Key, the others are analog No-Key frames;
* references are the previous/next Key **inside the same scene** and optionally
  the analog neighbours ``t + offset``, also clamped to the scene;
* only No-Key frames enter training/validation/test.

The cache is flat (scene-major): ``scene_offsets[scene] + frame`` indexes
``clean.npy`` / ``noisy_<rate>.npy``.  Scene boundaries are never crossed, which
is the main difference from the fixed 270×100 REDS layout.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

CACHE_DEFAULT = "data/xiph_cache"
SCENE_HASH_MOD = 997
META_DIM = 12


def key_indices(length: int, frame: int, gop: int) -> tuple[int, int, int]:
    """Previous/next Key index and ``next_key_valid`` for one scene."""
    last_key = ((length - 1) // gop) * gop
    prev_key = (frame // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    next_valid = 1 if next_key > frame else 0
    return prev_key, next_key, next_valid


def load_split(cache_root: str | Path, split: str, fold: int | None = None) -> dict:
    """Load the fixed 18/7/7 split, or one fold of the 8-fold CV split."""
    root = Path(cache_root)
    if fold is not None:
        payload = json.loads((root / "xiph_folds.json").read_text(encoding="utf-8"))
        folds = {entry["fold"]: entry for entry in payload["folds"]}
        if fold not in folds:
            raise ValueError(f"fold {fold} not in {sorted(folds)}")
        entry = folds[fold]
        payload = {
            "scenes": json.loads((root / "splits.json").read_text(encoding="utf-8"))["scenes"],
            "split": {"train": entry["train"], "val": entry["val"], "test": entry["test"]},
            "fold": fold,
        }
        if split not in payload["split"]:
            raise ValueError(f"split must be one of {tuple(payload['split'])}")
        return payload
    payload = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    if split not in payload["split"]:
        raise ValueError(f"split must be one of {tuple(payload['split'])}")
    return payload


class XiphDataset(Dataset):
    def __init__(
        self,
        split: str = "train",
        rates: Iterable[int] = (100, 200, 300, 400, 500),
        gop: int = 5,
        crop_size: int = 128,
        train: bool | None = None,
        cache_root: str | Path = CACHE_DEFAULT,
        restored_root: str | Path | None = None,
        warped_root: str | Path | None = None,
        neighbor_offsets: Iterable[int] = (),
        preload: bool = True,
        include_keys: bool = False,
        fold: int | None = None,
    ):
        payload = load_split(cache_root, split, fold=fold)
        self.fold = fold
        self.scenes = [dict(scene) for scene in payload["scenes"]]
        self.split_payload = payload
        self.scene_name_to_index = {scene["name"]: index for index, scene in enumerate(self.scenes)}
        selected = [self.scene_name_to_index[name] for name in payload["split"][split]]
        self.selected_scenes = selected
        self.cache_root = Path(cache_root)
        self.restored_root = Path(restored_root) if restored_root else None
        self.warped_root = Path(warped_root) if warped_root else None
        self.rates = tuple(int(rate) for rate in rates)
        self.gop = int(gop)
        self.crop_size = int(crop_size)
        self.offsets = tuple(int(offset) for offset in neighbor_offsets)
        self.train = (split == "train") if train is None else bool(train)

        index = np.load(self.cache_root / "index.npz")
        self._scene_of = index["scene_id"]
        self._frame_of = index["frame"]

        # flat positions of the selected scenes, in scene/frame order
        positions = []
        records = []
        for scene_index in selected:
            scene = self.scenes[scene_index]
            start, length = scene["offset"], scene["length"]
            base = scene_index
            for frame in range(length):
                if include_keys or frame % self.gop != 0:
                    positions.append(start + frame)
                    records.append((base, frame))
        self.positions = np.asarray(positions, dtype=np.int64)
        self.records = records

        self._clean = self._load(self.cache_root / "clean.npy", preload)
        self._noisy = {
            rate: self._load(self.cache_root / f"noisy_{rate}.npy", preload) for rate in self.rates
        }
        self._restored = {}
        if self.restored_root is not None:
            for rate in self.rates:
                self._restored[rate] = self._load(self.restored_root / f"restored_{rate}.npy", False)
        self._warped_neighbors = {}
        self._warped_keys = {}
        if self.warped_root is not None:
            for rate in self.rates:
                path = self.warped_root / f"warped_neighbors_{rate}_{len(self.offsets)}ref.npy"
                if not path.exists():
                    raise FileNotFoundError(f"missing neighbour cache {path}")
                self._warped_neighbors[rate] = self._load(path, False)
                key_path = self.warped_root / f"warped_keys_{rate}_gop{gop}.npy"
                if not key_path.exists():
                    raise FileNotFoundError(f"missing Key cache {key_path}; run build_xiph_warped_cache.py")
                self._warped_keys[rate] = self._load(key_path, False)

    @staticmethod
    def _load(path: Path, preload: bool) -> np.ndarray:
        if not Path(path).exists():
            raise FileNotFoundError(f"array cache missing: {path}")
        array = np.load(path, mmap_mode="r")
        return np.asarray(array) if preload else array

    def __len__(self) -> int:
        return len(self.records)

    def _metadata(self, scene_index: int, rate: int, frame: int) -> torch.Tensor:
        length = self.scenes[scene_index]["length"]
        prev_key, next_key, next_valid = key_indices(length, frame, self.gop)
        rate_norm = rate / 500.0
        one_hot = [1.0 if rate == item else 0.0 for item in (100, 200, 300, 400, 500)]
        return torch.tensor(
            [
                1.0,
                float(next_valid),
                (frame - prev_key) / float(self.gop),
                (next_key - frame) / float(self.gop) if next_valid else 0.0,
                rate_norm,
                *one_hot,
                float(next_valid == 0),
                self.gop / 10.0,
            ],
            dtype=torch.float32,
        )

    def scene_split(self, scene_index: int) -> str:
        name = self.scenes[scene_index]["name"]
        for split_name, scenes in self.split_payload["split"].items():
            if name in scenes:
                return split_name
        raise KeyError(name)

    def __getitem__(self, index: int) -> dict:
        scene_index, frame, rate = self.records[index]
        scene = self.scenes[scene_index]
        length = scene["length"]
        base = scene["offset"]
        noisy = self._frame(self._noisy[rate], base + frame)

    def _frame(self, array: np.ndarray, position: int) -> torch.Tensor:
        return torch.from_numpy(np.array(array[position])).unsqueeze(0)


class XiphWindowDataset(XiphDataset):
    """Records carry ``(scene, frame, rate)``; optionally returns references."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = [
            (scene_index, frame, rate)
            for scene_index, frame in self.records
            for rate in self.rates
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        scene_index, frame, rate = self.records[index]
        scene = self.scenes[scene_index]
        length = scene["length"]
        base = scene["offset"]
        noisy = self._frame(self._noisy[rate], base + frame)
        clean = self._frame(self._clean, base + frame)

        if self.warped_root is not None:
            # copy: mmap slices are read-only and the Key-slot substitution below
            # writes into this tensor (and PyTorch tensors must be writable)
            neighbors = torch.from_numpy(np.array(self._warped_neighbors[rate][base + frame])).unsqueeze(1)
            keys = torch.from_numpy(np.array(self._warped_keys[rate][base + frame])).unsqueeze(1)
            # A neighbour slot that is a Key under the current GOP must use the
            # clean Key reference (the neighbour cache holds the teacher output).
            prev_key, next_key, _ = key_indices(length, frame, self.gop)
            key_slots = {prev_key: 0, next_key: 1}
            for slot_index, offset in enumerate(self.offsets):
                target = int(min(max(frame + offset, 0), length - 1))
                if target in key_slots:
                    neighbors[slot_index] = keys[key_slots[target]]
        else:
            neighbors = torch.zeros(0, 1, *noisy.shape[-2:], dtype=torch.uint8)
            keys = torch.zeros(0, 1, *noisy.shape[-2:], dtype=torch.uint8)

        if self._restored:
            prior = self._frame(self._restored[rate], base + frame)
        else:
            prior = noisy

        item = {
            "noisy": noisy,
            "clean": clean,
            "prior": prior,
            "neighbors": neighbors,
            "keys": keys,
            "meta": self._metadata(scene_index, rate, frame),
            "scene": scene["name"],
            "sequence_id": scene_index,
            "frame": frame,
            "rate": rate,
            "condition": f"{rate}KSPS",
        }
        return shared_xiph_crop(item, self.crop_size, self.train)


def shared_xiph_crop(item: dict, crop_size: int, train: bool) -> dict:
    if crop_size <= 0:
        return item
    height, width = item["noisy"].shape[-2:]
    if crop_size > height or crop_size > width:
        raise ValueError(f"crop_size={crop_size} invalid for {(height, width)}")
    top = random.randint(0, height - crop_size) if train else (height - crop_size) // 2
    left = random.randint(0, width - crop_size) if train else (width - crop_size) // 2
    flip = train and random.random() < 0.5

    def apply(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[0] == 0:
            return tensor
        shape = tensor.shape
        flat = tensor.reshape(-1, 1, shape[-2], shape[-1])
        cropped = flat[..., top : top + crop_size, left : left + crop_size]
        if flip:
            cropped = torch.flip(cropped, dims=[3])
        return cropped.reshape(*shape[:-2], crop_size, crop_size)

    for key in ("noisy", "clean", "prior", "neighbors", "keys"):
        if item.get(key) is not None:
            item[key] = apply(item[key])
    return item


def xiph_collate(batch: list[dict]) -> dict:
    result = {
        "noisy": torch.stack([item["noisy"] for item in batch]),
        "clean": torch.stack([item["clean"] for item in batch]),
        "prior": torch.stack([item["prior"] for item in batch]),
        "neighbors": torch.stack([item["neighbors"] for item in batch]),
        "meta": torch.stack([item["meta"] for item in batch]),
    }
    result["keys"] = (
        torch.stack([item["keys"] for item in batch])
        if all(item["keys"].shape[0] > 0 for item in batch)
        else None
    )
    for key in ("scene", "sequence_id", "frame", "rate", "condition"):
        result[key] = [item[key] for item in batch]
    return result
