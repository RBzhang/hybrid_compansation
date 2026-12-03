"""Dataset for the *measured* analog backscatter video (receivedImage).

Protocol
========
* 270 REDS-derived scenes, 100 frames each, 8-bit grayscale 320x240.
* Five pixel rates (100/200/300/400/500 kSPS) act as the degradation
  conditions.  Unlike the synthetic MetaIoT copy, the received frames come
  from a real analog link: a ~10 kHz low-pass memory (2-10 pixel FIR), a
  gray-dependent tone distortion, a serpentine scan whose causal direction
  flips on odd rows, and residual per-group calibration structure.
* Every ``gop``-th frame is a clean digital Keyframe (the ground truth);
  all other frames are analog received frames ("No-Key").
* A No-Key frame is restored from its analog observation plus references:
  the two adjacent analog neighbours and the previous/next clean Keys, both
  pre-aligned to the target coordinate system by the offline Farneback cache
  (see ``build_analog_warped_cache.py``).

This mirrors the KFM No-Key protocol of :mod:`data` (Key frames are reference
inputs, never supervised targets) but with the measured link and 320x240.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

RATES = (100, 200, 300, 400, 500)
RATE_TO_INDEX = {rate: index for index, rate in enumerate(RATES)}
FRAMES = 100
HEIGHT, WIDTH = 240, 320
GOP_DEFAULT = 5
NEIGHBOR_OFFSETS = (-1, 1)
META_DIM = 12

SCENES = tuple(f"{i:03d}" for i in range(270))
SPLITS = {
    "train": SCENES[:216],
    "val": SCENES[216:243],
    "test": SCENES[243:270],
}


def key_indices(frame: int, gop: int) -> tuple[int, int, int]:
    """Previous/next Key index and ``next_key_valid`` for ``frame``.

    The tail of a 100-frame scene has no future Key, so the next Key falls back
    to the last real Key and ``next_valid`` is 0 (same convention as the
    corrected MetaIoT manifest).
    """
    last_key = ((FRAMES - 1) // gop) * gop
    prev_key = (frame // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    next_valid = 1 if next_key > frame else 0
    return prev_key, next_key, next_valid


class AnalogWindowDataset(Dataset):
    def __init__(
        self,
        split: str,
        rates: Iterable[int] = RATES,
        gop: int = GOP_DEFAULT,
        crop_size: int = 128,
        train: bool | None = None,
        root: str | Path = r"C:\baidunetdiskdownload\receivedImage",
        cache_root: str | Path | None = None,
        restored_root: str | Path | None = None,
        warped_root: str | Path | None = None,
        use_clean_keys: bool = True,
        neighbor_offsets: Iterable[int] = NEIGHBOR_OFFSETS,
        prealigned: bool = True,
        use_masks: bool = False,
        key_variant: str = "",
        include_keys: bool = False,
        preload: bool = True,
        preload_restored: bool = False,
        shared_arrays: dict | None = None,
    ):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {tuple(SPLITS)}")
        if gop < 1 or gop > 50:
            raise ValueError("gop must be in [1, 50]")
        self.split = split
        self.rates = tuple(int(rate) for rate in rates)
        if any(rate not in RATES for rate in self.rates):
            raise ValueError(f"rates must be a subset of {RATES}")
        self.gop = int(gop)
        self.crop_size = int(crop_size)
        self.train = (split == "train") if train is None else bool(train)
        self.root = Path(root)
        self.use_clean_keys = bool(use_clean_keys)
        self.offsets = tuple(int(offset) for offset in neighbor_offsets)
        self.prealigned = bool(prealigned)
        self.use_masks = bool(use_masks)
        self.key_variant = str(key_variant)
        suffix = f"_{self.key_variant}" if self.key_variant else ""

        scenes = SPLITS[split]
        self.records = [
            (scene, rate, frame)
            for scene in scenes
            for rate in self.rates
            for frame in range(FRAMES)
            if include_keys or frame % self.gop != 0
        ]

        if cache_root is None:
            raise ValueError("cache_root is required")
        self.cache_root = Path(cache_root)
        self.restored_root = Path(restored_root) if restored_root else None
        self.warped_root = Path(warped_root) if warped_root else None
        if prealigned and self.restored_root is None:
            raise ValueError("prealigned=True needs restored_root")
        if prealigned and self.warped_root is None:
            raise ValueError("prealigned=True needs warped_root")

        self._warped_neighbors: dict[int, np.ndarray] = {}
        self._warped_keys: dict[int, np.ndarray] = {}
        self._neighbor_masks: dict[int, np.ndarray] = {}
        self._key_masks: dict[int, np.ndarray] = {}
        if prealigned:
            for rate in self.rates:
                neighbor_path = self.warped_root / f"warped_neighbors_{rate}_{len(self.offsets)}ref.npy"
                if not neighbor_path.exists() and len(self.offsets) == 2:
                    neighbor_path = self.warped_root / f"warped_neighbors_{rate}_2ref.npy"
                if not neighbor_path.exists():
                    raise FileNotFoundError(f"missing neighbour cache {neighbor_path}")
                self._warped_neighbors[rate] = self._load(neighbor_path, False)
                key_path = self.warped_root / f"warped_keys_{rate}_gop{gop}{suffix}.npy"
                if not key_path.exists():
                    if gop != 5 or self.key_variant:
                        raise FileNotFoundError(
                            f"missing GOP-specific Key cache {key_path}; build it with "
                            "build_analog_warped_cache.py --keys-only"
                        )
                    key_path = self.warped_root / f"warped_keys_{rate}.npy"
                self._warped_keys[rate] = self._load(key_path, False)
                if self.use_masks:
                    mask_path = self.warped_root / f"warped_neighbors_mask_{rate}_{len(self.offsets)}ref.npy"
                    key_mask_path = self.warped_root / f"warped_keys_mask_{rate}_gop{gop}{suffix}.npy"
                    if not mask_path.exists() or not key_mask_path.exists():
                        raise FileNotFoundError(f"missing occlusion mask caches for rate {rate}, gop {gop}")
                    self._neighbor_masks[rate] = self._load(mask_path, False)
                    self._key_masks[rate] = self._load(key_mask_path, False)

        if shared_arrays is not None:
            # The train and val datasets share the resident clean/noisy arrays so
            # the 12.5 GB cache is not duplicated in RAM.
            self._clean = shared_arrays["clean"]
            self._noisy = shared_arrays["noisy"]
            self._restored = shared_arrays.get("restored", {})
        else:
            self._clean = self._load(self.cache_root / "clean.npy", preload)
            self._noisy = {}
            for rate in self.rates:
                self._noisy[rate] = self._load(
                    self.cache_root / f"noisy_{rate}.npy", preload
                )
            self._restored = {}
            if self.restored_root is not None:
                for rate in self.rates:
                    self._restored[rate] = self._load(
                        self.restored_root / f"restored_{rate}.npy", preload_restored
                    )

    def arrays(self) -> dict:
        return {"clean": self._clean, "noisy": self._noisy, "restored": self._restored}

    @staticmethod
    def _load(path: Path, preload: bool) -> np.ndarray:
        if not path.exists():
            raise FileNotFoundError(f"array cache missing: {path}")
        array = np.load(path, mmap_mode="r")
        return np.asarray(array) if preload else array

    def __len__(self) -> int:
        return len(self.records)

    def _frame(self, array: np.ndarray, scene: int, frame: int) -> torch.Tensor:
        frame = int(min(max(frame, 0), FRAMES - 1))
        return torch.from_numpy(np.array(array[scene, frame])).unsqueeze(0)

    def _metadata(self, rate: int, frame: int, gop: int) -> torch.Tensor:
        prev_key, next_key, next_valid = key_indices(frame, gop)
        rate_norm = rate / float(max(RATES))
        one_hot = [1.0 if rate == item else 0.0 for item in RATES]
        return torch.tensor(
            [
                1.0,
                float(next_valid),
                (frame - prev_key) / float(gop),
                (next_key - frame) / float(gop) if next_valid else 0.0,
                rate_norm,
                *one_hot,
                float(next_valid == 0),
                gop / 10.0,
            ],
            dtype=torch.float32,
        )

    def __getitem__(self, index: int) -> dict:
        scene_name, rate, frame = self.records[index]
        scene = int(scene_name)
        noisy = self._frame(self._noisy[rate], scene, frame)
        clean = self._frame(self._clean, scene, frame)

        if self.prealigned:
            neighbors = self._warped_neighbors[rate][scene, frame]
            neighbors = torch.from_numpy(np.array(neighbors)).unsqueeze(1)
            keys = self._warped_keys[rate][scene, frame]
            keys = torch.from_numpy(np.array(keys)).unsqueeze(1)
            if neighbors.shape[0] != len(self.offsets):
                raise ValueError(
                    f"neighbour cache has {neighbors.shape[0]} refs but offsets={self.offsets}"
                )
            # A neighbour position that is a Key under the *current* GOP must use
            # the clean Key, not the teacher's restoration of the received Key.
            # The neighbour cache is teacher-only, so substitute the (already
            # warped) Key reference into those slots.
            prev_key, next_key, _ = key_indices(frame, self.gop)
            key_slots = {prev_key: 0, next_key: 1}
            for index, offset in enumerate(self.offsets):
                position = int(min(max(frame + offset, 0), FRAMES - 1))
                if position in key_slots:
                    neighbors[index] = keys[key_slots[position]]
            ref_masks = None
            if self.use_masks:
                neighbor_masks = self._neighbor_masks[rate][scene, frame]
                neighbor_masks = torch.from_numpy(np.array(neighbor_masks)).unsqueeze(1)
                key_masks = self._key_masks[rate][scene, frame]
                key_masks = torch.from_numpy(np.array(key_masks)).unsqueeze(1)
                for index, offset in enumerate(self.offsets):
                    position = int(min(max(frame + offset, 0), FRAMES - 1))
                    if position in key_slots:
                        neighbor_masks[index] = key_masks[key_slots[position]]
                ref_masks = torch.cat([neighbor_masks, key_masks], dim=0)
        elif self.offsets:
            restored = self._restored[rate]
            neighbors = torch.stack(
                [self._frame(restored, scene, frame + offset) for offset in self.offsets]
            )
            prev_key, next_key = key_indices(frame, self.gop)[:2]
            keys = torch.stack(
                [
                    self._frame(self._clean, scene, prev_key),
                    self._frame(self._clean, scene, next_key),
                ]
            )
        else:
            neighbors = torch.zeros(0, 1, *noisy.shape[-2:], dtype=torch.uint8)
            keys = torch.zeros(0, 1, *noisy.shape[-2:], dtype=torch.uint8)
            ref_masks = None

        if self._restored:
            prior = self._frame(self._restored[rate], scene, frame)
        else:
            prior = noisy

        if not self.use_clean_keys:
            keys = torch.zeros(0, 1, *noisy.shape[-2:], dtype=torch.uint8)

        item = {
            "noisy": noisy,
            "clean": clean,
            "prior": prior,
            "neighbors": neighbors,
            "keys": keys,
            "ref_masks": ref_masks,
            "meta": self._metadata(rate, frame, self.gop),
            "scene": scene_name,
            "sequence_id": scene,
            "frame": frame,
            "rate": rate,
            "condition": f"{rate}KSPS",
        }
        return shared_analog_crop(item, self.crop_size, self.train)


def shared_analog_crop(item: dict, crop_size: int, train: bool) -> dict:
    """Crop every tensor of one sample with the same spatial window."""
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
    if item.get("ref_masks") is not None:
        masks = item["ref_masks"]
        shape = masks.shape
        flat = masks.reshape(-1, 1, shape[-2], shape[-1])
        small = max(crop_size // 4, 1)
        cropped = flat[..., top // 4 : top // 4 + small, left // 4 : left // 4 + small]
        if flip:
            cropped = torch.flip(cropped, dims=[3])
        item["ref_masks"] = cropped.reshape(*shape[:-2], small, small)
    return item


def analog_collate(batch: list[dict]) -> dict:
    result = {
        "noisy": torch.stack([item["noisy"] for item in batch]),
        "clean": torch.stack([item["clean"] for item in batch]),
        "prior": torch.stack([item["prior"] for item in batch]),
        "neighbors": torch.stack([item["neighbors"] for item in batch]),
        "meta": torch.stack([item["meta"] for item in batch]),
    }
    if all(item["keys"].shape[0] > 0 for item in batch):
        result["keys"] = torch.stack([item["keys"] for item in batch])
    else:
        result["keys"] = None
    if all(item.get("ref_masks") is not None for item in batch):
        result["ref_masks"] = torch.stack([item["ref_masks"] for item in batch])
    else:
        result["ref_masks"] = None
    for key in ("scene", "sequence_id", "frame", "rate", "condition"):
        result[key] = [item[key] for item in batch]
    return result


def split_counts(gop: int = GOP_DEFAULT) -> dict:
    """Non-Key frame counts per split, per rate."""
    keys_per_scene = len(range(0, FRAMES, gop))
    return {
        split: len(scenes) * (FRAMES - keys_per_scene)
        for split, scenes in SPLITS.items()
    }








