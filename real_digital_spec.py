r"""Shared constants for the 2026-12-18 real-digital-reference round."""

from __future__ import annotations

from pathlib import Path

RAW_ROOT = Path(r"C:\baidunetdiskdownload\digital_REDS")
GT_ROOT = Path(r"C:\baidunetdiskdownload\receivedImage\GT_320x240")
RUN = Path("runs/real_digital_reference_20261218")
DATA = Path("data/real_digital_reference_20261218")
SCENES = list(range(243, 270))  # formal test scenes only

# (name, nominal rate Mbps, attenuation label dB)
CONDITIONS = [
    ("digital_1Mbps_90dB", 1.0, 90),
    ("digital_2Mbps_85dB", 2.0, 85),
    ("digital_2Mbps_90dB", 2.0, 90),
    ("digital_3Mbps_85dB", 3.0, 85),
    ("digital_3Mbps_90dB", 3.0, 90),
    ("digital_4Mbps_85", 4.0, 85),
    ("digital_4Mbps_90dB", 4.0, 90),
]
# main condition: analog 300 kSPS at A=90 dB and matched 3 Mbps digital at A=90 dB
ANALOG_CONDITION = "att_r300_a090"
ANALOG_STEM = "att_r300_a090"
MAIN_DIGITAL = "digital_3Mbps_90dB"
# reference design points evaluated as Hybrid (measured ref)
REF_DESIGNS = ["digital_1Mbps_90dB", "digital_2Mbps_90dB", "digital_3Mbps_90dB", "digital_4Mbps_90dB"]
# the rate mapping table of the task book (nominal payload rate difference)
RATE_MAPPING = {100: (0.8, 1), 200: (1.6, 2), 300: (2.4, 3), 400: (3.2, 4), 500: (4.0, 4)}


def cond(name: str):
    for item in CONDITIONS:
        if item[0] == name:
            return item
    raise KeyError(name)
