r"""P0-B1: U1 ten-condition reference density (fixed weights) + full video.

Frozen weights: U1 SFP raw 24k, U1 PRAF EMA 52k.  SFP metadata is fixed at its
training L=10 (P0-A2).  For L in {5, 10, 20} this evaluates all ten conditions on
the 27 test scenes from the rebuilt test-scene caches, then assembles:

* ``metrics/u1_per_frame_l{L}.csv.gz``      per-frame dump (raw / sfp / praf)
* ``metrics/u1_per_condition.csv``          per condition x L x method summary
* ``metrics/u1_full_video.csv``             full-video system rows (per L)
* ``metrics/u1_common_targets.csv``         common targets C (frame % 5 != 0), per L
* ``metrics/u1_density_paired_ci.csv``      paired scene-cluster bootstrap across L
* ``metrics/reference_only_l{L}.json``      hold-last / linear baselines

Usage::

    python revision_u1_density.py            # evaluate + assemble
    python revision_u1_density.py --assemble-only
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
M = REV / "metrics"
TMP = REV / "tmp_density"
PY = sys.executable
ALL10 = ("orig_r100,orig_r200,orig_r300,orig_r400,orig_r500,"
         "att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090")
CONDITIONS = ALL10.split(",")
SFP = "runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt"
PRAF = "runs/attenuation_300ksps_20261213/u1_praf_ssim/best_ema.pt"
TEST_CACHE = "data/multi_channel_u1_test"
SCENE_LIST = ",".join(str(scene) for scene in range(243, 270))
ALLFRAMES = Path("runs/attenuation_300ksps_20261213/metrics/u1_test_allframes.json")
ALLFRAMES_SAMPLES = Path("runs/attenuation_300ksps_20261213/metrics/u1_test_allframes.csv.gz")


def evaluate(gop: int) -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    dump = M / f"u1_per_frame_l{gop}.csv.gz"
    out = M / f"u1_l{gop}.json"
    if dump.exists() and out.exists():
        print(f"skip eval L={gop} (exists)", flush=True)
        return
    cmd = [
        PY, "evaluate_multi_channel.py", "--split", "test", "--gop", str(gop),
        "--conditions", ALL10, "--methods", "raw,sfp,praf",
        "--sfp-checkpoint", SFP, "--sfp-base", "32", "--sfp-meta-gop", "10",
        "--praf-checkpoint", PRAF, "--praf-arch", "burstk", "--praf-base", "64",
        "--neighbors=-3,-2,-1,1,2,3",
        "--cache-root", f"{TEST_CACHE}/cache",
        "--analog-cache-root", f"{TEST_CACHE}/cache",
        "--restored-root", f"{TEST_CACHE}/restored",
        "--warped-root", f"{TEST_CACHE}/warped",
        "--scene-list", SCENE_LIST,
        "--batch-size", "4",
        "--samples-out", str(dump), "--out", str(out),
    ]
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble-only", action="store_true")
    args = parser.parse_args()
    M.mkdir(parents=True, exist_ok=True)
    if not args.assemble_only:
        for gop in (5, 10, 20):
            evaluate(gop)
            ref = M / f"reference_only_l{gop}.json"
            if not ref.exists():
                subprocess.run([
                    PY, "reference_only_multi_channel.py", "--split", "test",
                    "--gop", str(gop), "--cache-root", "data/multi_channel_cache",
                    "--out", str(ref),
                ], check=True)
            full = M / f"u1_full_video_l{gop}.json"
            if not full.exists():
                subprocess.run([
                    PY, "build_multi_channel_systems.py",
                    "--all-frames", str(ALLFRAMES),
                    "--all-frames-samples", str(ALLFRAMES_SAMPLES),
                    "--praf-dump", str(M / f"u1_per_frame_l{gop}.csv.gz"),
                    "--gop", str(gop), "--conditions", ALL10,
                    "--out", str(full),
                    "--csv-out", str(M / f"u1_full_video_l{gop}.csv"),
                ], check=True)
    assemble()


def assemble() -> None:
    per_condition_rows = []
    common_rows = []
    combined_path = TMP / "u1_common_targets_paired.csv.gz"
    TMP.mkdir(parents=True, exist_ok=True)
    combined_rows = []
    for gop in (5, 10, 20):
        rows = read_gz(M / f"u1_per_frame_l{gop}.csv.gz")
        by = {}
        for row in rows:
            key = (row["condition_id"], row["scene"], int(row["frame"]), row["method"])
            by[key] = row
        for cid in CONDITIONS:
            for method in ("raw", "sfp", "praf"):
                selected = [row for row in rows if row["condition_id"] == cid and row["method"] == method]
                psnr = np.array([float(row["psnr"]) for row in selected])
                ssim = np.array([float(row["ssim"]) for row in selected])
                mse = np.array([float(row["mse"]) for row in selected])
                per_condition_rows.append({
                    "L": gop, "condition_id": cid, "method": method, "frames": len(selected),
                    "psnr_mean": psnr.mean(), "psnr_p5": np.percentile(psnr, 5),
                    "psnr_min": psnr.min(), "psnr_max": psnr.max(),
                    "ssim_mean": ssim.mean(), "mse_mean": mse.mean(),
                    "pooled_psnr": 10 * np.log10(1.0 / max(mse.mean(), 1e-12)),
                    "q25_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
                    "q30_rate": float(((psnr >= 30) & (ssim >= 0.95)).mean()),
                })
            common = [row for row in rows if row["condition_id"] == cid and int(row["frame"]) % 5 != 0]
            for method in ("raw", "sfp", "praf"):
                selected = [row for row in common if row["method"] == method]
                if not selected:
                    continue
                psnr = np.array([float(row["psnr"]) for row in selected])
                ssim = np.array([float(row["ssim"]) for row in selected])
                common_rows.append({
                    "L": gop, "condition_id": cid, "method": method, "frames": len(selected),
                    "psnr_mean": psnr.mean(), "ssim_mean": ssim.mean(),
                    "q25_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
                    "q30_rate": float(((psnr >= 30) & (ssim >= 0.95)).mean()),
                    "frames_note": "C = test scene x frame with frame % 5 != 0 (legal at L5/10/20)",
                })
            # combined dump for cross-L paired bootstrap (method names carry L)
            for method in ("raw", "sfp", "praf"):
                for row in rows:
                    if row["condition_id"] == cid and row["method"] == method:
                        combined_rows.append({
                            "condition_id": row["condition_id"], "scene": row["scene"],
                            "frame": row["frame"], "gop": gop,
                            "method": f"{method}_l{gop}", "psnr": row["psnr"],
                            "ssim": row["ssim"], "mse": row["mse"],
                            "rate": row.get("rate", ""),
                        })
    # dedupe combined rows to the common-target set C for cross-L pairing
    c_rows = [row for row in combined_rows if int(row["frame"]) % 5 != 0]
    with gzip.open(combined_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(c_rows[0].keys()))
        writer.writeheader()
        writer.writerows(c_rows)

    def write_csv(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # family rows (new five / old five / ten equal) on the common-target set
    family_rows = []
    for gop in (5, 10, 20):
        for method in ("raw", "sfp", "praf"):
            for family_name, prefix in (("new5", "att_"), ("old5", "orig_"),
                                        ("ten_equal", "")):
                selected = [row for row in common_rows if row["L"] == gop
                            and row["method"] == method
                            and (not prefix or row["condition_id"].startswith(prefix))]
                if not selected:
                    continue
                family_rows.append({
                    "L": gop, "condition_id": family_name, "method": method,
                    "frames": selected[0]["frames"] * len(selected),
                    "psnr_mean": float(np.mean([row["psnr_mean"] for row in selected])),
                    "ssim_mean": float(np.mean([row["ssim_mean"] for row in selected])),
                    "q25_rate": float(np.mean([row["q25_rate"] for row in selected])),
                    "q30_rate": float(np.mean([row["q30_rate"] for row in selected])),
                    "frames_note": "family equal of condition means on C",
                })
    common_rows.extend(family_rows)
    write_csv(M / "u1_per_condition.csv", per_condition_rows)
    write_csv(M / "u1_common_targets.csv", common_rows)

    # paired cross-L bootstrap (scene-cluster, same statistic as paired_multi_channel)
    paired_rows = []
    comparisons = [("l5_minus_l10", 5, 10), ("l10_minus_l20", 10, 20), ("l5_minus_l20", 5, 20)]
    for name, a, b in comparisons:
        for method in ("praf", "sfp", "raw"):
            out = TMP / f"paired_{name}_{method}.json"
            subprocess.run([
                PY, "paired_multi_channel.py", "--samples", str(combined_path),
                "--method-a", f"{method}_l{a}", "--method-b", f"{method}_l{b}",
                "--iterations", "5000", "--seed", "20261213", "--out", str(out),
            ], check=True)
            result = json.loads(out.read_text(encoding="utf-8"))
            ce = result["condition_equal"]
            paired_rows.append({
                "comparison": name, "method": method,
                "d_psnr": ce["d_psnr"], "ci95_lo": ce["d_psnr_ci95"][0],
                "ci95_hi": ce["d_psnr_ci95"][1],
                "d_ssim": ce.get("d_ssim"), "d_mse": ce.get("d_mse"),
                "scenes": result.get("scenes"), "iterations": result.get("iterations"),
                "seed": result.get("seed"),
            })
    write_csv(M / "u1_density_paired_ci.csv", paired_rows)

    # full video rows (per L, per condition, per system) from the systems builders
    def full_fields(values: dict) -> dict:
        frames = values.get("frames") or {}
        return {
            "mean_mse": values.get("mean_mse"),
            "mean_ssim": values.get("mean_ssim"),
            "pooled_psnr": values.get("pooled_psnr", values.get("pooled_psnr_of_mean_mse")),
            "psnr_mean": frames.get("psnr_mean", values.get("psnr_mean")),
            "q25_rate": values.get("q25_rate"),
            "q30_rate": values.get("q30_rate"),
            "is_lossless": (values.get("gt_exact") or {}).get("is_lossless"),
            "payload_kib": values.get("payload_kib"),
        }

    full_rows = []
    for gop in (5, 10, 20):
        path = M / f"u1_full_video_l{gop}.json"
        if not path.exists():
            continue
        source = json.loads(path.read_text(encoding="utf-8"))
        for system, values in source.get("condition_equal", {}).items():
            full_rows.append({"L": gop, "scope": "condition_equal", "system": system,
                              **full_fields(values)})
        for cid, entry in source.get("conditions", {}).items():
            for system, values in entry.get("systems", {}).items():
                full_rows.append({"L": gop, "scope": cid, "system": system,
                                  **full_fields(values)})
    if full_rows:
        write_csv(M / "u1_full_video.csv", full_rows)
    print("assembled:", sorted(p.name for p in M.glob("u1_*")))


if __name__ == "__main__":
    main()
