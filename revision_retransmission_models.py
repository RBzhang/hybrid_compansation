r"""P0-B2 extension: the T/C/W/W-all masks for U1 (L=5/10/20) and G1/G2 (L=10).

Reuses the same four protocols and the same 26 test retransmission identities as
``revision_retransmission_sensitivity.py`` (A1).  Outputs:
``metrics/retransmission_sensitivity_models.csv`` (append of A1 + new rows) and
``metrics/retransmission_sensitivity_models_paired.csv``.
"""

from __future__ import annotations

import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from revision_retransmission_sensitivity import ATT, DUMPS, masks, read_gz, b_test, write_exclude

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
M = REV / "metrics"
TMP = REV / "tmp_retrans_models"
OLD = Path("runs/attenuation_300ksps_20261213/metrics")
PY = sys.executable

JOBS = [
    ("u1", 5, M / "u1_per_frame_l5.csv.gz"),
    ("u1", 10, M / "u1_per_frame_l10.csv.gz"),
    ("u1", 20, M / "u1_per_frame_l20.csv.gz"),
    ("g1", 10, OLD / "g1_test_l10.csv.gz"),
    ("g2", 10, OLD / "g2_test_l10.csv.gz"),
]


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    b = b_test()
    rows_out = []
    paired_rows = []
    for model, gop, dump in JOBS:
        rows = [r for r in read_gz(dump) if r["condition_id"] in ATT]
        identities = sorted({(r["condition_id"], int(r["scene"]), int(r["frame"])) for r in rows})
        variant_masks = masks(identities, gop, b)
        all_variants = {"main": set(), **{name: set(v) for name, v in variant_masks.items()}}
        for name, excluded in all_variants.items():
            kept = [r for r in rows if (r["condition_id"], int(r["scene"]), int(r["frame"]))
                    not in excluded]
            for cid in ATT:
                entry = {"model": model, "L": gop, "variant": name, "condition_id": cid}
                means = {}
                for method in ("raw", "sfp", "praf"):
                    selected = [r for r in kept if r["condition_id"] == cid and r["method"] == method]
                    psnr = np.array([float(r["psnr"]) for r in selected])
                    ssim = np.array([float(r["ssim"]) for r in selected])
                    means[method] = (float(psnr.mean()), float(ssim.mean()),
                                     float(((psnr >= 25) & (ssim >= 0.90)).mean()),
                                     len(selected))
                entry["frames"] = means["praf"][3]
                entry["raw"] = means["raw"][0]
                entry["sfp"] = means["sfp"][0]
                entry["praf"] = means["praf"][0]
                entry["ssim"] = means["praf"][1]
                entry["q25"] = means["praf"][2]
                rows_out.append(entry)
            last_five = rows_out[-5:]
            rows_out.append({
                "model": model, "L": gop, "variant": name, "condition_id": "condition_equal",
                "frames": int(np.mean([r["frames"] for r in last_five])),
                "raw": float(np.mean([r["raw"] for r in last_five])),
                "sfp": float(np.mean([r["sfp"] for r in last_five])),
                "praf": float(np.mean([r["praf"] for r in last_five])),
                "ssim": float(np.mean([r["ssim"] for r in last_five])),
                "q25": float(np.mean([r["q25"] for r in last_five])),
            })
            exclude_path = TMP / f"exclude_{model}_l{gop}_{name}.csv"
            write_exclude(exclude_path, sorted(excluded))
            paired_path = TMP / f"paired_{model}_l{gop}_{name}.json"
            subprocess.run([
                PY, "paired_multi_channel.py", "--samples", str(dump),
                "--method-a", "praf", "--method-b", "sfp", "--gop", str(gop),
                "--conditions", ",".join(ATT), "--exclude-list", str(exclude_path),
                "--iterations", "5000", "--seed", "20261213", "--out", str(paired_path),
            ], check=True)
            result = json.loads(paired_path.read_text(encoding="utf-8"))
            paired_rows.append({
                "model": model, "L": gop, "variant": name,
                "excluded_identities": result["excluded_identities"],
                "d_psnr": result["condition_equal"]["d_psnr"],
                "ci95_lo": result["condition_equal"]["d_psnr_ci95"][0],
                "ci95_hi": result["condition_equal"]["d_psnr_ci95"][1],
            })
        print(model, gop, "done", flush=True)

    # A1 rows already exist; copy them with the model column for a single table
    a1 = list(csv.DictReader((M / "retransmission_sensitivity.csv").open(encoding="utf-8")))
    a1_paired = list(csv.DictReader((M / "retransmission_sensitivity_paired.csv").open(encoding="utf-8")))
    combined = [{"model": "a1", **row} for row in a1] + rows_out
    fields = ["model", "L", "variant", "condition_id", "frames", "raw", "sfp", "praf", "ssim", "q25"]
    with (M / "retransmission_sensitivity_models.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(combined)
    a1_paired_marked = [{"model": "a1", "L": row["L"], "variant": row["variant"],
                         "excluded_identities": row["excluded_identities"],
                         "d_psnr": row["d_psnr"], "ci95_lo": row["ci95_lo"],
                         "ci95_hi": row["ci95_hi"]} for row in a1_paired]
    combined_paired = a1_paired_marked + paired_rows
    with (M / "retransmission_sensitivity_models_paired.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(combined_paired[0].keys()))
        writer.writeheader()
        writer.writerows(combined_paired)
    print("wrote", len(combined), "rows,", len(combined_paired), "paired rows")


if __name__ == "__main__":
    main()
