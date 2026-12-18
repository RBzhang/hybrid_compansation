r"""Regenerate the all-frames analog SFP metrics without autocast.

During the full evaluation the all-frames SFP loop ran with autocast fp16 at
batch size 16 and produced numbers that disagree with the historical per-frame
dump.  Re-running the same model/inputs WITHOUT autocast reproduces the
historical SFP rows (mean 21.88285 -> 21.88275, max per-frame diff 0.0066 dB).
The hybrid PRAF arms (batch 4, autocast) were checked separately against the
historical dump and are unchanged.  This script overwrites only the analog_sfp
rows of metrics/allframes_analog_sfp.csv.gz.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np
import torch

from analog_models import build_analog_model
from multi_channel_spec import build_metadata
from real_digital_evaluate import METRICS, tensor_metrics
from real_digital_spec import ANALOG_CONDITION, DATA, RUN


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load("runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt",
                            map_location=device, weights_only=False)
    model = build_analog_model("nafnet", base=32).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    noisy = np.load(DATA / "base/cache/noisy_att_r300_a090.npy")
    clean = np.load(DATA / "base/cache/clean.npy")
    n = noisy.shape[0] * 100
    flat = noisy.reshape(n, 240, 320)
    fc = clean.reshape(n, 240, 320)
    values = {key: np.zeros(n) for key in METRICS}
    with torch.no_grad():
        for i0 in range(0, n, 16):
            chunk = flat[i0:i0 + 16]
            clean_chunk = fc[i0:i0 + 16]
            x = torch.from_numpy(np.array(chunk, dtype=np.float32)).div_(255.0).unsqueeze(1).to(device)
            fi = [i % 100 for i in range(i0, min(i0 + 16, n))]
            meta = torch.tensor([build_metadata(ANALOG_CONDITION, f, 10) for f in fi],
                                dtype=torch.float32, device=device)
            out = model(x, meta=meta)["restored"].float().clamp(0, 1)
            val = tensor_metrics(out, torch.from_numpy(np.array(clean_chunk, dtype=np.float32)).div_(255.0).unsqueeze(1).to(device))
            for key in METRICS:
                values[key][i0:i0 + len(fi)] = val[key]
    path = RUN / "metrics" / "allframes_analog_sfp.csv.gz"
    rows = list(csv.DictReader(gzip.open(path, "rt", encoding="utf-8", newline="")))
    for row in rows:
        index = int(row["scene"]) - 243
        index = index * 100 + int(row["frame"])
        if row["arm"] == "analog_sfp":
            for key in METRICS:
                row[key] = f"{values[key][index]:.6f}"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("rewrote analog_sfp rows; nonref mean", float(np.mean(values["psnr"][
        np.array([i for i in range(n) if i % 100 % 10 != 0])])))


if __name__ == "__main__":
    main()
