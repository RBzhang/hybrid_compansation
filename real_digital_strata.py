r"""P0-B: stratification by measured-reference quality / row-sync diagnostics.

reference_quality_strata.csv : per digital condition (all 7), 2700 test frames,
    grouped by row-sync abnormal flag and by our SSIM quartile bins.
hybrid_strata.csv : per (ref, L) non-reference target frames, attributed the mean
    SSIM of the two adjacent legal reference frames; rows by that reference-quality
    quartile and by 'any adjacent reference is row-sync abnormal'.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from real_digital_spec import CONDITIONS, RUN, SCENES

MAIN_REF = "digital_3Mbps_90dB"
SYNC = {}


def read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    with gzip.open(RUN / "source_manifest.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["scene"]) in SCENES:
                SYNC[(row["condition"], row["scene"], int(row["frame"]))] = (
                    int(row["predicted_rows_n"]) > 0 or int(row["row_sync_ok_false_n"]) > 0)
    digital = read_gz(RUN / "metrics" / "digital_reference_per_frame.csv.gz")
    by_cond = defaultdict(dict)
    for r in digital:
        by_cond[r["ref_condition"]][(r["scene"], int(r["frame"]))] = (float(r["psnr"]), float(r["ssim"]))
    rows = []
    # per-condition quality strata
    for name, rate, att in CONDITIONS:
        data = by_cond[name]
        ssim = np.array([v[1] for v in data.values()])
        edges = np.quantile(ssim, [0, 0.25, 0.5, 0.75, 1.0])
        for flag in (0, 1):
            values = [v for k, v in data.items() if int(SYNC.get((name, k[0], k[1]), False)) == flag]
            if not values:
                continue
            rows.append({"ref_condition": name, "rate_mbps": rate, "attenuation_db": att,
                         "stratum_type": "row_sync_abnormal", "stratum": str(flag),
                         "frames": len(values), "psnr_mean": float(np.mean([v[0] for v in values])),
                         "ssim_mean": float(np.mean([v[1] for v in values]))})
        for index in range(4):
            low, high = edges[index], edges[index + 1]
            values = [v for k, v in data.items() if (low <= v[1] <= high if index < 3 else high >= v[1] >= low)]
            if not values:
                continue
            rows.append({"ref_condition": name, "rate_mbps": rate, "attenuation_db": att,
                         "stratum_type": "ssim_quartile", "stratum": f"Q{index + 1} [{low:.4f},{high:.4f}]",
                         "frames": len(values), "psnr_mean": float(np.mean([v[0] for v in values])),
                         "ssim_mean": float(np.mean([v[1] for v in values]))})
    with (RUN / "reference_quality_strata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)

    # hybrid strata on per-frame table (non-reference targets of the main ref)
    with gzip.open(RUN / "per_frame.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        frame_rows = list(csv.DictReader(handle))
    per = defaultdict(dict)
    for r in frame_rows:
        if r["ref_condition"] != MAIN_REF:
            continue
        key = (r["L"], r["scene"], int(r["frame"]))
        per[key][r["arm"]] = r
    out = []
    for gop in (5, 10, 20):
        data = {k: v for k, v in per.items() if int(k[0]) == gop and int(v["hybrid_measured"]["is_reference"]) == 0}
        # attribute each target the mean SSIM + sync flag of its two adjacent legal references
        attrib = {}
        for k, v in data.items():
            scene = k[1]; frame = int(k[2])
            prev = (frame // gop) * gop
            nxt = min(((frame // gop) + 1) * gop, 90)
            a = by_cond[MAIN_REF].get((scene, prev)); b = by_cond[MAIN_REF].get((scene, nxt))
            ssim_ref = float(np.mean([a[1], b[1]]) if a and b else (a or b)[1])
            sync_ref = any(SYNC.get((MAIN_REF, scene, f), False) for f in {prev, nxt})
            attrib[k] = (ssim_ref, sync_ref)
        ssims = np.array([v[0] for v in attrib.values()])
        edges = np.quantile(ssims, [0, 0.25, 0.5, 0.75, 1.0])

        def summarize(subset, stratum_type, stratum):
            if not subset:
                return
            hm = [float(data[k]["hybrid_measured"]["psnr"]) for k in subset]
            hi = [float(data[k]["hybrid_ideal"]["psnr"]) for k in subset]
            sf = [float(data[k]["analog_sfp"]["psnr"]) for k in subset]
            hs = [float(data[k]["hybrid_measured"]["ssim"]) for k in subset]
            out.append({"ref_condition": MAIN_REF, "L": gop, "stratum_type": stratum_type,
                        "stratum": stratum, "frames": len(subset),
                        "hybrid_measured_psnr_mean": float(np.mean(hm)),
                        "hybrid_measured_ssim_mean": float(np.mean(hs)),
                        "analog_sfp_psnr_mean": float(np.mean(sf)),
                        "delta_vs_sfp": float(np.mean(np.array(hm) - np.array(sf))),
                        "hybrid_ideal_psnr_mean": float(np.mean(hi))})

        for flag in (False, True):
            subset = [k for k, v in attrib.items() if v[1] == flag]
            summarize(subset, "adjacent_ref_sync_abnormal", str(int(flag)))
        for index in range(4):
            low, high = edges[index], edges[index + 1]
            subset = [k for k, v in attrib.items()
                      if (low <= v[0] < high if index < 3 else low <= v[0] <= high)]
            summarize(subset, "adjacent_ref_ssim_quartile", f"Q{index + 1} [{low:.4f},{high:.4f}]")
    with (RUN / "hybrid_strata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0].keys()))
        writer.writeheader(); writer.writerows(out)
    print("wrote strata:", len(rows), len(out))


if __name__ == "__main__":
    main()
