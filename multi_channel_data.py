r"""Torch dataset for the multi-channel (5 rates + 5 attenuations) protocol.

The condition registry lives in :mod:`multi_channel_spec` (stdlib only, so
worker processes never import torch).  This module adds the ``Dataset``, the
condition-balanced sampler and the collate function, mirroring the sample dict
of :mod:`analog_data` so ``train_analog.py`` / the evaluators keep one interface.

The attenuation label is not a model input: every condition feeds the unchanged
12-D metadata vector with its **real** pixel rate (all new conditions are
300 kSPS), exactly as §3 of the 2026-12-13 task book requires.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset

from multi_channel_spec import (  # noqa: F401 - re-exported for callers
    ATT_CONDITIONS,
    build_metadata,
    ATT_ROOT,
    CONDITIONS,
    DEFAULT_RATES,
    FRAMES,
    GOP_DEFAULT,
    GT_ROOT,
    HEIGHT,
    META_DIM,
    NEIGHBOR_OFFSETS,
    ORIG_CONDITIONS,
    ORIG_ROOT,
    SCENES,
    SPLITS,
    WIDTH,
    class_weights,
    condition,
    gop_counts,
    key_indices,
)


def analog_noisy_overrides(conditions: Iterable[str],
                           analog_cache_root: str | Path = "data/analog_cache") -> dict[str, Path]:
    """Noisy-cache paths for the historical rate conditions.

    The five historical rates keep their shipped arrays in ``data/analog_cache``
    (``noisy_<rate>.npy``), so a ten-condition U1 run has to point those
    conditions there while the new attenuations use ``data/multi_channel_cache``.
    """
    root = Path(analog_cache_root)
    return {
        cid: root / f"noisy_{condition(cid).cache_stem}.npy"
        for cid in conditions
        if condition(cid).family == "orig"
    }


class MultiChannelDataset(Dataset):
    """Dataset over (scene, condition_id, frame) with the analog reference layout."""

    def __init__(
        self,
        split: str,
        conditions: Iterable[str] = ATT_CONDITIONS,
        gop: int = GOP_DEFAULT,
        crop_size: int = 128,
        train: bool | None = None,
        cache_root: str | Path = "data/multi_channel_cache",
        clean_path: str | Path | None = None,
        noisy_paths: Mapping[str, str | Path] | None = None,
        restored_root: str | Path | None = None,
        warped_root: str | Path | None = None,
        restored_paths: Mapping[str, str | Path] | None = None,
        warped_paths: Mapping[str, str | Path] | None = None,
        neighbor_offsets: Iterable[int] = NEIGHBOR_OFFSETS,
        prealigned: bool = True,
        include_keys: bool = False,
        preload: bool = True,
        preload_restored: bool = False,
        shared_arrays: dict | None = None,
        sfp_meta_gop: int | None = None,
        scene_list: Iterable[int] | None = None,
    ):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {tuple(SPLITS)}")
        if not 1 <= gop <= 50:
            raise ValueError("gop must be in [1, 50]")
        self.split = split
        self.conditions = tuple(conditions)
        if not self.conditions:
            raise ValueError("at least one condition is required")
        for cid in self.conditions:
            condition(cid)
        self.gop = int(gop)
        self.crop_size = int(crop_size)
        self.train = (split == "train") if train is None else bool(train)
        self.offsets = tuple(int(offset) for offset in neighbor_offsets)
        self.prealigned = bool(prealigned)
        # SFP metadata is frozen at the SFP checkpoint's training L (P0-A2); the
        # PRAF keeps the evaluation-L metadata.
        self.sfp_meta_gop = int(sfp_meta_gop) if sfp_meta_gop is not None else None
        # Test-scene cache mode: arrays hold only the listed scenes and are indexed
        # by position in this list (global scene ids stay in the records/output).
        self._scene_list = (
            tuple(int(scene) for scene in scene_list) if scene_list is not None else None
        )
        self._scene_index = (
            {scene: position for position, scene in enumerate(self._scene_list)}
            if self._scene_list is not None else None
        )
        self.cache_root = Path(cache_root)
        self.restored_root = Path(restored_root) if restored_root else None
        self.warped_root = Path(warped_root) if warped_root else None
        if prealigned and (self.restored_root is None or self.warped_root is None):
            raise ValueError("prealigned=True needs restored_root and warped_root")

        scenes = SPLITS[split]
        # condition-major order: validation aggregates per condition and a
        # stratified subset can stride across each condition block.
        self.records: list[tuple[int, int, int]] = []
        self.conditions_index = {cid: index for index, cid in enumerate(self.conditions)}
        for cid in self.conditions:
            index = self.conditions_index[cid]
            for scene in scenes:
                for frame in range(FRAMES):
                    if include_keys or frame % self.gop != 0:
                        self.records.append((int(scene), index, frame))

        if shared_arrays is not None:
            self._clean = shared_arrays["clean"]
            self._noisy = shared_arrays["noisy"]
            self._restored = shared_arrays.get("restored", {})
        else:
            clean = Path(clean_path) if clean_path else self.cache_root / "clean.npy"
            self._clean = self._load(clean, preload)
            self._noisy = {
                cid: self._load(self._noisy_path(cid, noisy_paths), preload)
                for cid in self.conditions
            }
            self._restored = {}
            if self.restored_root is not None:
                for cid in self.conditions:
                    self._restored[cid] = self._load(
                        self._restored_path(cid, restored_paths), preload_restored
                    )

        self._warped_neighbors: dict[str, np.ndarray] = {}
        self._warped_keys: dict[str, np.ndarray] = {}
        if prealigned:
            for cid in self.conditions:
                root = (
                    Path(warped_paths[cid])
                    if warped_paths and cid in warped_paths
                    else self.warped_root
                )
                assert root is not None
                stem = condition(cid).cache_stem
                neighbor_file = root / f"warped_neighbors_{stem}_{len(self.offsets)}ref.npy"
                key_file = root / f"warped_keys_{stem}_gop{self.gop}.npy"
                if not neighbor_file.exists():
                    raise FileNotFoundError(f"missing neighbour cache {neighbor_file}")
                if not key_file.exists():
                    raise FileNotFoundError(
                        f"missing GOP-specific Key cache {key_file}; build it with "
                        "build_multi_channel_warped_cache.py --keys-only"
                    )
                self._warped_neighbors[cid] = self._load(neighbor_file, False)
                self._warped_keys[cid] = self._load(key_file, False)

    # -- paths -----------------------------------------------------------
    def _noisy_path(self, cid: str, overrides: Mapping[str, str | Path] | None) -> Path:
        if overrides and cid in overrides:
            return Path(overrides[cid])
        return self.cache_root / f"noisy_{condition(cid).cache_stem}.npy"

    def _restored_path(self, cid: str, overrides: Mapping[str, str | Path] | None) -> Path:
        if overrides and cid in overrides:
            return Path(overrides[cid])
        assert self.restored_root is not None
        return self.restored_root / f"restored_{condition(cid).cache_stem}.npy"

    @staticmethod
    def _load(path: Path, preload: bool) -> np.ndarray:
        if not Path(path).exists():
            raise FileNotFoundError(f"array cache missing: {path}")
        array = np.load(path, mmap_mode="r")
        return np.asarray(array) if preload else array

    def arrays(self) -> dict:
        return {"clean": self._clean, "noisy": self._noisy, "restored": self._restored}

    def __len__(self) -> int:
        return len(self.records)

    def condition_counts(self) -> dict[str, int]:
        counts = {cid: 0 for cid in self.conditions}
        for _, index, _ in self.records:
            counts[self.conditions[index]] += 1
        return counts

    # -- sampling --------------------------------------------------------
    def _local(self, scene: int) -> int:
        return self._scene_index[scene] if self._scene_index is not None else scene

    def _frame(self, array: np.ndarray, scene: int, frame: int) -> torch.Tensor:
        frame = int(min(max(frame, 0), FRAMES - 1))
        return torch.from_numpy(np.array(array[self._local(scene), frame])).unsqueeze(0)

    def _metadata(self, cid: str, frame: int, gop: int | None = None) -> torch.Tensor:
        gop = self.gop if gop is None else int(gop)
        return torch.tensor(build_metadata(cid, frame, gop), dtype=torch.float32)

    def __getitem__(self, index: int) -> dict:
        scene, condition_index, frame = self.records[index]
        cid = self.conditions[condition_index]
        spec = condition(cid)
        noisy = self._frame(self._noisy[cid], scene, frame)
        clean = self._frame(self._clean, scene, frame)

        if self.prealigned:
            neighbors = self._warped_neighbors[cid][self._local(scene), frame]
            neighbors = torch.from_numpy(np.array(neighbors)).unsqueeze(1)
            keys = self._warped_keys[cid][self._local(scene), frame]
            keys = torch.from_numpy(np.array(keys)).unsqueeze(1)
            if neighbors.shape[0] != len(self.offsets):
                raise ValueError(
                    f"neighbour cache has {neighbors.shape[0]} refs but offsets={self.offsets}"
                )
            prev_key, next_key, _ = key_indices(frame, self.gop)
            key_slots = {prev_key: 0, next_key: 1}
            for slot, offset in enumerate(self.offsets):
                position = int(min(max(frame + offset, 0), FRAMES - 1))
                if position in key_slots:
                    neighbors[slot] = keys[key_slots[position]]
        else:
            neighbors = torch.zeros(0, 1, *noisy.shape[-2:], dtype=torch.uint8)
            keys = torch.zeros(0, 1, *noisy.shape[-2:], dtype=torch.uint8)

        prior = (
            self._frame(self._restored[cid], scene, frame)
            if cid in self._restored
            else noisy
        )

        item = {
            "noisy": noisy,
            "clean": clean,
            "prior": prior,
            "neighbors": neighbors,
            "keys": keys,
            "ref_masks": None,
            "meta": self._metadata(cid, frame, self.gop),
            "sfp_meta": self._metadata(
                cid, frame, self.sfp_meta_gop if self.sfp_meta_gop is not None else self.gop
            ),
            "scene": f"{scene:03d}",
            "sequence_id": scene,
            "frame": frame,
            "rate": spec.pixel_rate_ksps,
            "condition": cid,
            "condition_id": cid,
            "attenuation_db": -1 if spec.attenuation_db is None else spec.attenuation_db,
        }
        return shared_crop(item, self.crop_size, self.train)


def shared_crop(item: dict, crop_size: int, train: bool) -> dict:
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
    return item


def multi_channel_collate(batch: list[dict]) -> dict:
    result = {
        "noisy": torch.stack([item["noisy"] for item in batch]),
        "clean": torch.stack([item["clean"] for item in batch]),
        "prior": torch.stack([item["prior"] for item in batch]),
        "neighbors": torch.stack([item["neighbors"] for item in batch]),
        "meta": torch.stack([item["meta"] for item in batch]),
        "sfp_meta": torch.stack([item["sfp_meta"] for item in batch]),
        "keys": torch.stack([item["keys"] for item in batch])
        if all(item["keys"].shape[0] > 0 for item in batch)
        else None,
        "ref_masks": None,
    }
    for key in ("scene", "sequence_id", "frame", "rate", "condition", "condition_id", "attenuation_db"):
        result[key] = [item[key] for item in batch]
    return result


class BalancedConditionSampler(torch.utils.data.Sampler[int]):
    """Draw indices so each condition receives the requested share.

    The sampler keeps a shuffled deck per condition and draws a condition by
    weight for every slot; when a deck is exhausted it is reshuffled, so every
    epoch visits all records (crop/flip is the augmentation).  Deck order is a
    stable function of (seed, epoch, condition), never of ``hash()``.
    """

    def __init__(
        self,
        dataset: MultiChannelDataset,
        weights: Mapping[str, float] | None = None,
        num_samples: int | None = None,
        seed: int = 1234,
    ):
        self.dataset = dataset
        counts = dataset.condition_counts()
        weights = dict(weights or class_weights(dataset.conditions))
        missing = [cid for cid in weights if counts.get(cid, 0) == 0]
        if missing:
            raise ValueError(f"condition weights reference empty conditions: {missing}")
        total = float(sum(weights[cid] for cid in counts))
        self.weights = {cid: weights[cid] / total for cid in counts}
        self.num_samples = int(num_samples or len(dataset))
        self.seed = int(seed)
        self.epoch = 0
        self.indices_by_condition: dict[str, list[int]] = {cid: [] for cid in counts}
        for index, (_, condition_index, _) in enumerate(dataset.records):
            self.indices_by_condition[dataset.conditions[condition_index]].append(index)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def _deck(self, cid: str) -> list[int]:
        digest = hashlib.sha256(f"{self.seed}|{self.epoch}|{cid}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "little"))
        deck = list(self.indices_by_condition[cid])
        rng.shuffle(deck)
        return deck

    def __iter__(self):
        decks = {cid: self._deck(cid) for cid in self.indices_by_condition}
        cursor = {cid: 0 for cid in decks}
        order = list(self.weights.items())
        for _ in range(self.num_samples):
            draw = random.random()
            cumulative = 0.0
            chosen = order[-1][0]
            for cid, weight in order:
                cumulative += weight
                if draw <= cumulative:
                    chosen = cid
                    break
            deck = decks[chosen]
            index = deck[cursor[chosen] % len(deck)]
            cursor[chosen] += 1
            if cursor[chosen] % len(deck) == 0:
                decks[chosen] = self._deck(chosen)
            yield index
