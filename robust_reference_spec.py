r"""Shared, torch-free constants for the 2026-12-19 robust-reference round.

The online input rule is expressed once here and used by every builder,
dataset, evaluator and test:

* ``K`` (frame % L == 0): only the measured digital frame and its real
  demodulation JSON are observable;
* ``A`` (frame % L != 0): only the measured analog frame is observable;
* target GT, the other modality and ideal-reference flows are evaluation-only.

All large arrays live in a fresh namespace; no previous-round array is written.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
RAW_ROOT = Path(r"C:\baidunetdiskdownload")
RAW_DIGITAL = RAW_ROOT / "digital_REDS"
RAW_ANALOG = RAW_ROOT / "newsample"

# The 2026-12-19 P0-fix round is the active namespace. The archived first-round
# files are never overwritten: set KFM_ROBUST_ROUND=original only when
# deliberately reproducing that historical output tree.
ROUND = os.environ.get("KFM_ROBUST_ROUND", "p0fix")
DATA = ROOT / "data" / ("robust_reference_p0fix_20261219" if ROUND == "p0fix" else "robust_reference_20261219")
RUN = ROOT / "runs" / ("robust_reference_p0fix_20261219" if ROUND == "p0fix" else "robust_reference_20261219")
ORIGINAL_DATA = ROOT / "data" / "robust_reference_20261219"
ORIGINAL_RUN = ROOT / "runs" / "robust_reference_20261219"
PREV_DATA = ROOT / "data" / "real_digital_reference_20261218"
PREV_RUN = ROOT / "runs" / "real_digital_reference_20261218"

ANALOG_CONDITION = "att_r300_a090"
ANALOG_ROOT_CACHE = ROOT / "data" / "multi_channel_cache"
ANALOG_NOISY = ANALOG_ROOT_CACHE / "noisy_att_r300_a090.npy"
CLEAN = ANALOG_ROOT_CACHE / "clean.npy"
U1_PRIOR = ROOT / "data" / "multi_channel_restored_u1" / "restored_att_r300_a090.npy"
U1_PRIOR_SUMMARY = U1_PRIOR.parent / "summary.json"
SFP_CHECKPOINT = ROOT / "runs" / "attenuation_300ksps_20261213" / "u1_sfp_24k" / "best.pt"
PRAF_CHECKPOINT = ROOT / "runs" / "attenuation_300ksps_20261213" / "u1_praf_ssim" / "best_ema.pt"
EXPECTED_SFP_SHA = "7cab8f1f959d5f41a2d565ea97ac6f9d6368ac438ecaad2a4c55835c23bb0c9c"
EXPECTED_PRAF_SHA = "aa8e1c8227ee98fc6f06a0555522a8608c4347d8de3ed1fe56cb156350d13da8"

SCENES = {"train": tuple(range(0, 216)), "val": tuple(range(216, 243)),
          "test": tuple(range(243, 270))}
SCENE_NAME = {split: tuple(f"{scene:03d}" for scene in scenes) for split, scenes in SCENES.items()}
FRAMES = 100
HEIGHT, WIDTH = 240, 320
OFFSETS = (-3, -2, -1, 1, 2, 3)
ATTENUATION_DB = 90
PIXEL_RATE_KSPS = 300
SFP_META_GOP = 10
BOOTSTRAP_SEED = 20261213
BOOTSTRAP_DRAWS = 5000
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
MEDIAN_CANDIDATES = (3, 5, 7)
BLEND_WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class DigitalCondition:
    condition: str
    rate_mbps: int
    attenuation_db: int = 90

    @property
    def short(self) -> str:
        return f"{self.rate_mbps}M"

    @property
    def rate_hz(self) -> int:
        return self.rate_mbps * 1_000_000

    def raw_dir(self) -> Path:
        suffix = f"{self.rate_mbps}Mbps_{self.attenuation_db}dB"
        return RAW_DIGITAL / f"digital_{suffix}"


MAIN = DigitalCondition("digital_3Mbps_90dB", 3)
CONDITIONS = {
    "1M": DigitalCondition("digital_1Mbps_90dB", 1),
    "2M": DigitalCondition("digital_2Mbps_90dB", 2),
    "3M": MAIN,
    "4M": DigitalCondition("digital_4Mbps_90dB", 4),
}
# Six (digital condition, L) configurations. 3M at L5/10/20 are the scale
# sweep; 1M/2M/4M at L10 are different digital-reference design points.
TEST_CONFIGS = (("3M", 5), ("3M", 10), ("3M", 20), ("1M", 10), ("2M", 10), ("4M", 10))


def schedule(frame: int, gop: int) -> str:
    """The sole visible modality at an instant of the fixed schedule."""
    if frame % gop == 0:
        return "K"
    return "A"


def allowed_frames(gop: int, kind: str) -> tuple[int, ...]:
    if kind not in {"K", "A"}:
        raise ValueError(kind)
    return tuple(frame for frame in range(FRAMES) if schedule(frame, gop) == kind)


def key_indices(frame: int, gop: int) -> tuple[int, int, int]:
    """Previous/next legal K frame and whether a future key exists."""
    last_key = ((FRAMES - 1) // gop) * gop
    prev_key = (frame // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    return prev_key, next_key, int(next_key > frame)


def nearest_analog_for_key(key_frame: int, gop: int) -> tuple[int | None, int | None]:
    """Closest legal A frames around a K frame, never the K frame itself."""
    if schedule(key_frame, gop) != "K":
        raise ValueError(f"{key_frame} is not a K frame for L={gop}")
    left = key_frame - 1
    right = key_frame + 1
    if left < 0 or schedule(left, gop) != "A":
        left = None
    if right >= FRAMES or schedule(right, gop) != "A":
        right = None
    return left, right


def split_scene_array_indices(split: str) -> tuple[int, ...]:
    """Rows for a split when slicing the full 270-scene source arrays."""
    return SCENES[split]


def config_name(key: str, gop: int) -> str:
    return f"{key}_L{gop}"


def condition_of(key: str) -> DigitalCondition:
    return CONDITIONS[key]


# ---- fresh namespace paths -------------------------------------------------
def prior_path(split: str) -> Path:
    return DATA / "prior" / f"sfp_legal_A_{split}.npy"


def sfp_eval_path(split: str) -> Path:
    return DATA / "sfp_eval_fp32" / f"sfp_{split}.npy"


def digital_path(split: str, key: str) -> Path:
    return DATA / "digital" / split / f"{CONDITIONS[key].condition}.npy"


def median_ref_path(split: str, key: str) -> Path:
    return DATA / "reference_restored" / split / f"{key}_D1_median.npy"


def selected_digital_path(split: str, key: str) -> Path:
    return DATA / "digital_selected" / split / f"{key}_B4.npy"


def temporal_ref_path(split: str, gop: int) -> Path:
    return DATA / "reference_restored" / split / f"T_L{gop}.npy"


def temporal_average_path(split: str, gop: int) -> Path:
    return DATA / "reference_restored" / split / f"T_average_L{gop}.npy"


def temporal_legacy_path(split: str, gop: int) -> Path:
    return DATA / "reference_restored" / split / f"T_legacy_L{gop}.npy"


def restored_ref_path(split: str, key: str, gop: int) -> Path:
    return DATA / "reference_restored" / split / f"{key}_L{gop}_R.npy"


def neighbors_path(split: str) -> Path:
    return DATA / "warped" / split / f"neighbors_base_legalA.npy"


def keys_path(split: str, key: str, gop: int, variant: str) -> Path:
    """variant in {'D', 'D1', 'R'}."""
    return DATA / "warped" / split / f"{key}_L{gop}" / f"keys_{variant}.npy"


def praf_pred_path(split: str, key: str, gop: int, variant: str) -> Path:
    return DATA / "predictions" / split / f"{key}_L{gop}" / f"praf_{variant}.f32.npy"


def split_json(name: str) -> Path:
    return RUN / "audit" / name


def mkdirs() -> None:
    for path in (DATA, RUN, RUN / "audit", RUN / "configs", RUN / "figures", RUN / "metrics"):
        path.mkdir(parents=True, exist_ok=True)
