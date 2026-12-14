r"""Torch-free condition registry for the 300 kSPS attenuation protocol.

Why this module exists: the audit, cache builders and provenance helpers run
inside ``ProcessPoolExecutor`` workers, and on Windows every spawned worker
re-imports the parent module.  Importing :mod:`multi_channel_data` there would
pull in torch (and its CUDA DLLs) in every worker, which exhausts the paging
file (``WinError 1455``).  Everything that a worker may need lives here with
stdlib imports only; the torch ``Dataset`` lives in :mod:`multi_channel_data`.

Protocol invariants (unchanged from the 2026-12 baseline):

* ``is_key = frame % gop == 0``; tail frames fall back to the last real Key and
  set ``next_valid=0``;
* only No-Key frames enter training / validation / test;
* the attenuation label ``A`` is **not** a model input in the first round and
  is never routed into the pixel-rate field.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

FRAMES = 100
HEIGHT, WIDTH = 240, 320
GOP_DEFAULT = 10
NEIGHBOR_OFFSETS = (-3, -2, -1, 1, 2, 3)
META_DIM = 12
DEFAULT_RATES = (100, 200, 300, 400, 500)
ATTENUATIONS = (0, 60, 70, 80, 90)

SCENES = tuple(f"{index:03d}" for index in range(270))
SPLITS: dict[str, tuple[str, ...]] = {
    "train": SCENES[:216],
    "val": SCENES[216:243],
    "test": SCENES[243:270],
}

DATA_ROOT = Path(os.environ.get("KFM_DATA_ROOT", r"C:\baidunetdiskdownload"))
GT_ROOT = DATA_ROOT / "receivedImage" / "GT_320x240"
ATT_ROOT = DATA_ROOT / "newsample"
ORIG_ROOT = DATA_ROOT / "receivedImage" / "receive_REDS"

ATT_CAPTURE_ID = "att300_20261213"
ORIG_CAPTURE_ID = "orig_receive_v2"


def key_indices(frame: int, gop: int, length: int = FRAMES) -> tuple[int, int, int]:
    """Previous/next Key index and ``next_valid`` for ``frame``."""
    last_key = ((length - 1) // gop) * gop
    prev_key = (frame // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    next_valid = 1 if next_key > frame else 0
    return prev_key, next_key, next_valid


@dataclass(frozen=True)
class Condition:
    condition_id: str
    capture_id: str
    family: str  # "orig" | "att"
    pixel_rate_ksps: int
    attenuation_db: int | None
    image_root: Path
    cache_stem: str = ""
    image_ext: str = ".bmp"
    json_ext: str = ".json"

    @property
    def label(self) -> str:
        if self.attenuation_db is None:
            return f"{self.pixel_rate_ksps} kSPS"
        return f"300 kSPS / {self.attenuation_db} dB"


def build_conditions() -> dict[str, Condition]:
    conditions: dict[str, Condition] = {}
    for rate in DEFAULT_RATES:
        cid = f"orig_r{rate}"
        conditions[cid] = Condition(
            condition_id=cid,
            capture_id=ORIG_CAPTURE_ID,
            family="orig",
            pixel_rate_ksps=rate,
            attenuation_db=None,
            image_root=ORIG_ROOT / f"{rate}KSPS",
            cache_stem=str(rate),
        )
    for attenuation in ATTENUATIONS:
        cid = f"att_r300_a{attenuation:03d}"
        conditions[cid] = Condition(
            condition_id=cid,
            capture_id=ATT_CAPTURE_ID,
            family="att",
            pixel_rate_ksps=300,
            attenuation_db=attenuation,
            image_root=ATT_ROOT / f"300KSPS_{attenuation}dB",
            cache_stem=cid,
        )
    return conditions


CONDITIONS = build_conditions()
ATT_CONDITIONS = tuple(cid for cid, spec in CONDITIONS.items() if spec.family == "att")
ORIG_CONDITIONS = tuple(cid for cid, spec in CONDITIONS.items() if spec.family == "orig")


def condition(cid: str) -> Condition:
    try:
        return CONDITIONS[cid]
    except KeyError:
        raise ValueError(f"unknown condition_id {cid!r}; choose from {tuple(CONDITIONS)}") from None


def build_metadata_for_rate(rate_ksps: int, frame: int, gop: int) -> list[float]:
    """The 12-D metadata vector of the multi-channel protocol (pure, torch-free).

    Semantics and order are unchanged from the original dataset ``_metadata``:
    constant, next-valid, distance to the previous Key, distance to the next Key
    (zero when the tail has no future Key), normalised rate, five rate
    one-hot entries, tail flag and ``gop/10``.

    ``gop`` here is the *reference schedule whose distances are being encoded*.
    For the PRAF it is the evaluation L; for the SFP it is the L fixed at the
    SFP's training time (see :func:`build_metadata` and ``sfp_meta``).
    """
    prev_key, next_key, next_valid = key_indices(frame, gop)
    rate_norm = rate_ksps / float(max(DEFAULT_RATES))
    one_hot = [1.0 if rate_ksps == item else 0.0 for item in DEFAULT_RATES]
    return [
        1.0,
        float(next_valid),
        (frame - prev_key) / float(gop),
        (next_key - frame) / float(gop) if next_valid else 0.0,
        rate_norm,
        *one_hot,
        float(next_valid == 0),
        gop / 10.0,
    ]


def build_metadata(condition_id: str, frame: int, gop: int) -> list[float]:
    """Metadata for a (condition, frame) under schedule ``gop``."""
    return build_metadata_for_rate(condition(condition_id).pixel_rate_ksps, frame, gop)


def gop_counts(gop: int) -> dict[str, int]:
    """Target counts per split for one condition (No-Key frames only)."""
    keys = len(range(0, FRAMES, gop))
    return {split: len(scenes) * (FRAMES - keys) for split, scenes in SPLITS.items()}


def class_weights(conditions: Iterable[str], family_balance: bool = False) -> dict[str, float]:
    """Sampling weights over conditions.

    ``family_balance=False`` -> every condition equal (A1 five-attenuation case).
    ``family_balance=True``  -> the two capture families get 50% each, split
    equally inside the family (U1 ten-condition case).
    """
    cids = list(conditions)
    if not cids:
        return {}
    if not family_balance:
        return {cid: 1.0 / len(cids) for cid in cids}
    families: dict[str, list[str]] = {}
    for cid in cids:
        families.setdefault(condition(cid).family, []).append(cid)
    weights: dict[str, float] = {}
    for members in families.values():
        share = 1.0 / len(families) / len(members)
        for cid in members:
            weights[cid] = share
    return weights
