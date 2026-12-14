r"""P0-B2: 90 dB retransmission sensitivity (T / C / W / W-all), fixed weights.

The 275 retransmitted 90 dB frames (26 in the test split) are identified by their
target identity.  Four sensitivity masks are defined:

* ``T``     - exclude the 26 retransmitted 90 dB target frames only (the existing
              row in the A1 test);
* ``C``     - exclude the 26 (scene, frame) identities from every attenuation
              condition (same-target control);
* ``W``     - exclude a target if the target itself or any *actually used analogue
              neighbour slot* (after boundary clamping and the legal-Key
              substitution) comes from one of those 26 identities;
* ``W_all`` - like W, plus exclusion when a legal digital reference slot
              (previous/next Key of that L) is one of the 26 identities.

Masks are applied per L and per condition; all reported means are per condition
with the ten/ five-condition equal weighting, and the PRAF-SFP difference uses
the same scene-cluster bootstrap as the main tables.
"""

from __future__ import annotations

import csv
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
M = REV / "metrics"
TMP = REV / "tmp_retrans"
OLD_M = Path("runs/attenuation_300ksps_20261213/metrics")
PY = sys.executable
ATT = ["att_r300_a000", "att_r300_a060", "att_r300_a070", "att_r300_a080", "att_r300_a090"]
OFFSETS = (-3, -2, -1, 1, 2, 3)
RETRANS = Path("runs/attenuation_300ksps_20261213/audit/300KSPS_90dB_retransmission_sources.csv")
# L -> dump (A1, with the SFP rows fixed by the P0-A2 re-evaluation)
DUMPS = {
    5: M / "a1_sfpfix_l5.csv.gz",
    10: OLD_M / "a1_test_l10.csv.gz",
    20: M / "a1_sfpfix_l20.csv.gz",
}


def read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def b_test() -> set[tuple[int, int]]:
    identities = set()
    with RETRANS.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            scene, frame = row["target_bmp"].lstrip("/").split("/")
            scene_i, frame_i = int(scene), int(frame[:-4])
            if 243 <= scene_i <= 269:
                identities.add((scene_i, frame_i))
    return identities


def key_indices(frame: int, gop: int, length: int = 100) -> tuple[int, int, int]:
    last_key = ((length - 1) // gop) * gop
    prev_key = (frame // gop) * gop
    next_key = min(((frame // gop) + 1) * gop, last_key)
    return prev_key, next_key, 1 if next_key > frame else 0


def masks(identities: list[tuple[str, int, int]], gop: int, b: set[tuple[int, int]]) -> dict[str, list[tuple[str, int, int]]]:
    """Return the excluded identities for each variant, from the dump identities."""
    t, c, w, wall = [], [], [], []
    for cid, scene, frame in identities:
        target_retrans = (scene, frame) in b
        prev_key, next_key, _ = key_indices(frame, gop)
        analog_positions = []
        for offset in OFFSETS:
            position = int(min(max(frame + offset, 0), 99))
            if position in (prev_key, next_key):
                continue  # replaced by the legal digital Key in the loader
            analog_positions.append((scene, position))
        analog_hit = any(identity in b for identity in analog_positions)
        digital_hit = (scene, prev_key) in b or (scene, next_key) in b
        if target_retrans and cid == "att_r300_a090":
            t.append((cid, scene, frame))
        if target_retrans:
            c.append((cid, scene, frame))
        if target_retrans or analog_hit:
            w.append((cid, scene, frame))
        if target_retrans or analog_hit or digital_hit:
            wall.append((cid, scene, frame))
    return {"T": t, "C": c, "W": w, "W_all": wall}


def write_exclude(path: Path, rows: list[tuple[str, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition_id", "scene", "frame"])
        writer.writerows(rows)


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    M.mkdir(parents=True, exist_ok=True)
    b = b_test()
    details = {"kind": "retransmission_sensitivity", "B_test_identities": sorted(b),
               "B_test_frames": len(b), "B_test_scenes": sorted({s for s, _ in b}),
               "L": {}, "variants": ["main", "T", "C", "W", "W_all"],
               "notes": [
                   "T excludes only the retransmitted 90 dB target frames",
                   "C excludes the same (scene, frame) identity in every attenuation condition",
                   "W excludes targets whose actual analogue neighbour slot source hits B "
                   "(boundary clamp and legal-Key substitution applied, as in the loader)",
                   "W_all also excludes targets whose legal digital reference (prev/next Key) is in B",
                   "means are per condition; condition_equal averages the five attenuation conditions",
               ]}
    out_rows = []
    paired_rows = []
    for gop, dump in DUMPS.items():
        rows = read_gz(dump)
        rows = [row for row in rows if row["condition_id"] in ATT]
        identities = sorted({(row["condition_id"], int(row["scene"]), int(row["frame"]))
                             for row in rows})
        variant_masks = masks(identities, gop, b)
        details["L"][str(gop)] = {
            "dump": str(dump), "targets": len(identities),
            "excluded": {name: len(value) for name, value in variant_masks.items()},
            "excluded_by_condition": {
                name: {cid: sum(1 for item in value if item[0] == cid) for cid in ATT}
                for name, value in variant_masks.items()
            },
            "affected_scenes": {name: sorted({item[1] for item in value})
                                for name, value in variant_masks.items()},
        }
        all_variants = {"main": set(), **{name: set(value) for name, value in variant_masks.items()}}
        for name, excluded in all_variants.items():
            kept = [row for row in rows if (row["condition_id"], int(row["scene"]), int(row["frame"]))
                    not in excluded]
            for cid in ATT:
                entry = {"L": gop, "variant": name, "condition_id": cid}
                methods = {}
                for method in ("raw", "sfp", "praf"):
                    selected = [row for row in kept
                                if row["condition_id"] == cid and row["method"] == method]
                    psnr = np.array([float(row["psnr"]) for row in selected])
                    ssim = np.array([float(row["ssim"]) for row in selected])
                    mse = np.array([float(row["mse"]) for row in selected]) if selected else np.array([np.nan])
                    methods[method] = {
                        "frames": len(selected),
                        "psnr_mean": float(psnr.mean()) if len(selected) else float("nan"),
                        "ssim_mean": float(ssim.mean()) if len(selected) else float("nan"),
                        "mse_mean": float(mse.mean()) if len(selected) else float("nan"),
                        "q25_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()) if len(selected) else float("nan"),
                    }
                entry["raw"] = methods["raw"]["psnr_mean"]
                entry["sfp"] = methods["sfp"]["psnr_mean"]
                entry["praf"] = methods["praf"]["psnr_mean"]
                entry["frames"] = methods["praf"]["frames"]
                entry["ssim"] = methods["praf"]["ssim_mean"]
                entry["q25"] = methods["praf"]["q25_rate"]
                out_rows.append(entry)
            # condition-equal row
            out_rows.append({
                "L": gop, "variant": name, "condition_id": "condition_equal",
                "frames": int(np.mean([r["frames"] for r in out_rows[-5:]])),
                "raw": float(np.mean([r["raw"] for r in out_rows[-5:]])),
                "sfp": float(np.mean([r["sfp"] for r in out_rows[-5:]])),
                "praf": float(np.mean([r["praf"] for r in out_rows[-5:]])),
                "ssim": float(np.mean([r["ssim"] for r in out_rows[-5:]])),
                "q25": float(np.mean([r["q25"] for r in out_rows[-5:]])),
            })
            # paired PRAF-SFP via the shared scene-cluster bootstrap
            exclude_path = TMP / f"exclude_l{gop}_{name}.csv"
            write_exclude(exclude_path, sorted(excluded))
            paired_path = TMP / f"paired_l{gop}_{name}.json"
            subprocess.run([
                PY, "paired_multi_channel.py", "--samples", str(dump),
                "--method-a", "praf", "--method-b", "sfp", "--gop", str(gop),
                "--conditions", ",".join(ATT),
                "--exclude-list", str(exclude_path),
                "--iterations", "5000", "--seed", "20261213",
                "--out", str(paired_path),
            ], check=True)
            result = json.loads(paired_path.read_text(encoding="utf-8"))
            paired_rows.append({
                "L": gop, "variant": name,
                "excluded_identities": result["excluded_identities"],
                "d_psnr": result["condition_equal"]["d_psnr"],
                "ci95_lo": result["condition_equal"]["d_psnr_ci95"][0],
                "ci95_hi": result["condition_equal"]["d_psnr_ci95"][1],
                "d_ssim": result["condition_equal"]["d_ssim"],
                "per_condition_d_psnr": json.dumps({k[-3:]: round(v["d_psnr"], 4)
                                                    for k, v in result["per_condition"].items()}),
            })
    with (M / "retransmission_sensitivity.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["L", "variant", "condition_id", "frames",
                                                    "raw", "sfp", "praf", "ssim", "q25"])
        writer.writeheader()
        writer.writerows(out_rows)
    with (M / "retransmission_sensitivity_paired.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired_rows[0].keys()))
        writer.writeheader()
        writer.writerows(paired_rows)
    details["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (M / "retransmission_sensitivity.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("wrote retransmission sensitivity", len(out_rows), "rows")


if __name__ == "__main__":
    main()
