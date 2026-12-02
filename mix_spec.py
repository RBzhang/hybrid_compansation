"""Per-condition cache roots for the mixed-condition window-v3 prototype.

Used by ``train_window.py --condition all``: one model, eight conditions, the
condition id and SNR already arrive through the 10-dim ``meta`` vector, so no
architecture change is needed.
"""

from __future__ import annotations

DATA_ROOT = "data/metaiot_received_dataset"

MIX_SPECS = [
    dict(condition="0dB", cache="data/array_cache_0dB",
         restored="data/array_cache_restored_nafnet_0dB",
         warped="data/array_cache_warped_nafnet_0dB"),
    dict(condition="-10dB", cache="data/array_cache_mid",
         restored="data/array_cache_restored_nafnet_neg10",
         warped="data/array_cache_warped_nafnet_neg10"),
    dict(condition="-20dB", cache="data/array_cache_mid",
         restored="data/array_cache_restored_nafnet_neg20",
         warped="data/array_cache_warped_nafnet_neg20"),
    dict(condition="-40dB", cache="data/array_cache_mild",
         restored="data/array_cache_restored_neg40",
         warped="data/array_cache_warped_neg40"),
    dict(condition="-50dB", cache="data/array_cache_severe",
         restored="data/array_cache_restored_neg50",
         warped="data/array_cache_warped_neg50"),
    dict(condition="-60dB", cache="data/array_cache_neg60_transfer",
         restored="data/array_cache_restored_neg60",
         warped="data/array_cache_warped_neg60"),
    dict(condition="-70dB", cache="data/array_cache_severe",
         restored="data/array_cache_restored_neg70",
         warped="data/array_cache_warped_neg70"),
    dict(condition="wireless", cache="data/array_cache_severe",
         restored="data/array_cache_restored_nafnet_wireless",
         warped="data/array_cache_warped_nafnet_wireless"),
]
