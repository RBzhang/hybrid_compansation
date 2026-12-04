"""Frozen specialist checkpoints used as distillation teachers.

The mixed-condition student is trained on single-condition batches
(``MixedBatchSampler``), so each batch can be distilled against the specialist of
that condition. Teachers are only used at training time; inference stays a single
checkpoint.
"""

from __future__ import annotations

DISTILL_TEACHERS = {
    "0dB": "runs/window_v3_nafnet_0dB_ssim_heavy_v1/best.pt",
    "-10dB": "runs/window_v3_nafnet_neg10_ssim_heavy_v1/best.pt",
    "-20dB": "runs/window_v3_nafnet_neg20_ssim_heavy_v1/best.pt",
    "-40dB": "runs/window_v3_neg40_mismatch_v1/best.pt",
    "-50dB": "runs/window_v3_neg50_ssim_heavy_v1/best.pt",
    "-60dB": "runs/window_v3_neg60_ssim_heavy_v1/best.pt",
    "-70dB": "runs/window_v3_neg70_mismatch_v1/best.pt",
    "wireless": "runs/window_v3_nafnet_wireless_ssim_20k/best.pt",
}
