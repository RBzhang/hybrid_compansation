r"""§8 / P0-A1 supplement: G1/G2 vs A1 paired scene bootstrap + record checks.

For the held-out condition (G1: 70 dB, G2: 90 dB) and all five attenuation
conditions this joins the per-frame dumps by (condition, scene, frame) and
computes the 27-scene paired bootstrap (5000 draws, seed 20261213) of
PRAF(G)-PRAF(A1), the all-condition mean difference with joint CI, the SSIM
change and Q25/Q30 changes.  Also verifies that the held-out condition is absent
from the training/validation records of each run.

Output: ``revision_20261214/metrics/heldout_vs_a1_paired_ci.csv`` + ``.json``.
"""

from __future__ import annotations

import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
M = REV / "metrics"
OLD = Path("runs/attenuation_300ksps_20261213/metrics")
ROOT = Path("runs/attenuation_300ksps_20261213")
ATT = ["att_r300_a000", "att_r300_a060", "att_r300_a070", "att_r300_a080", "att_r300_a090"]


def read_dump(path: Path) -> dict[tuple[str, int, int], dict]:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] != "praf":
                continue
            out[(row["condition_id"], int(row["scene"]), int(row["frame"]))] = row
    return out


def stat(rows_a: dict, rows_b: dict, condition_ids: list[str]) -> dict:
    """paired difference a-b, scene-cluster bootstrap (joint across conditions)."""
    scenes = sorted({key[1] for key in rows_a})
    per_scene = {}
    for cid in condition_ids:
        per_scene[cid] = []
        for scene in scenes:
            a = [float(row["psnr"]) for key, row in rows_a.items()
                 if key[0] == cid and key[1] == scene]
            b = [float(row["psnr"]) for key, row in rows_b.items()
                 if key[0] == cid and key[1] == scene]
            per_scene[cid].append((np.mean(a), np.mean(b)))
    rng = np.random.default_rng(20261213)
    draws = []
    draws_per = {cid: [] for cid in condition_ids}
    for _ in range(5000):
        indices = rng.integers(0, len(scenes), len(scenes))
        diffs = []
        for cid in condition_ids:
            values = per_scene[cid]
            diff = float(np.mean([values[i][0] - values[i][1] for i in indices]))
            draws_per[cid].append(diff)
            diffs.append(diff)
        draws.append(float(np.mean(diffs)))
    point = float(np.mean([np.mean([a - b for a, b in per_scene[cid]])
                           for cid in condition_ids]))
    return {
        "point": point,
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "per_condition": {cid: [float(np.percentile(draws_per[cid], 2.5)),
                                float(np.percentile(draws_per[cid], 97.5))]
                          for cid in condition_ids},
    }


def q_rates(rows: dict, cid: str):
    psnr = np.array([float(row["psnr"]) for key, row in rows.items() if key[0] == cid])
    ssim = np.array([float(row["ssim"]) for key, row in rows.items() if key[0] == cid])
    return (float(((psnr >= 25) & (ssim >= 0.90)).mean()),
            float(((psnr >= 30) & (ssim >= 0.95)).mean()),
            float(ssim.mean()))


def main() -> None:
    out_rows = []
    summary = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "comparisons": {}}
    for name, dump_g, dump_a, held in (
        ("G1_vs_A1", OLD / "g1_test_l10.csv.gz", OLD / "a1_test_l10.csv.gz", "att_r300_a070"),
        ("G2_vs_A1", OLD / "g2_test_l10.csv.gz", OLD / "a1_test_l10.csv.gz", "att_r300_a090"),
    ):
        rows_g = read_dump(dump_g)
        rows_a = read_dump(dump_a)
        common = sorted(set(rows_g) & set(rows_a))
        result = stat({key: rows_g[key] for key in common},
                      {key: rows_a[key] for key in common}, ATT)
        entry = {"held_out_condition": held, "frames": len(common),
                 "all_condition_mean_diff": result["point"],
                 "all_condition_ci95": result["ci95"],
                 "held_out_diff": None, "held_out_ci95": None,
                 "per_condition_ci95": result["per_condition"]}
        point_held = float(np.mean([float(rows_g[key]["psnr"]) - float(rows_a[key]["psnr"])
                                    for key in common if key[0] == held]))
        entry["held_out_diff"] = point_held
        entry["held_out_ci95"] = result["per_condition"][held]
        entry["held_out_q25_q30_ssim"] = {
            "g": q_rates(rows_g, held), "a1": q_rates(rows_a, held)
        }
        entry["all_conditions_q25_q30_ssim"] = {
            "g": [float(np.mean([q_rates(rows_g, cid)[i] for cid in ATT])) for i in range(3)],
            "a1": [float(np.mean([q_rates(rows_a, cid)[i] for cid in ATT])) for i in range(3)],
        }
        summary["comparisons"][name] = entry
        for cid in ATT:
            out_rows.append({
                "comparison": name, "held_out_condition": held, "condition_id": cid,
                "frames": sum(1 for key in common if key[0] == cid),
                "d_psnr_mean": float(np.mean(
                    [float(rows_g[key]["psnr"]) - float(rows_a[key]["psnr"])
                     for key in common if key[0] == cid])),
                "d_psnr_ci95_lo": result["per_condition"][cid][0],
                "d_psnr_ci95_hi": result["per_condition"][cid][1],
                "q25_g": q_rates(rows_g, cid)[0], "q25_a1": q_rates(rows_a, cid)[0],
                "q30_g": q_rates(rows_g, cid)[1], "q30_a1": q_rates(rows_a, cid)[1],
                "ssim_g": q_rates(rows_g, cid)[2], "ssim_a1": q_rates(rows_a, cid)[2],
            })
        out_rows.append({
            "comparison": name, "held_out_condition": held, "condition_id": "condition_equal",
            "frames": len(common), "d_psnr_mean": result["point"],
            "d_psnr_ci95_lo": result["ci95"][0], "d_psnr_ci95_hi": result["ci95"][1],
            "q25_g": entry["all_conditions_q25_q30_ssim"]["g"][0],
            "q25_a1": entry["all_conditions_q25_q30_ssim"]["a1"][0],
            "q30_g": entry["all_conditions_q25_q30_ssim"]["g"][1],
            "q30_a1": entry["all_conditions_q25_q30_ssim"]["a1"][1],
            "ssim_g": entry["all_conditions_q25_q30_ssim"]["g"][2],
            "ssim_a1": entry["all_conditions_q25_q30_ssim"]["a1"][2],
        })
    # record check: held-out condition never in training/validation/resume records
    checks = {}
    for run in ("g1_sfp", "g1_sfp_24k", "g1_praf", "g1_praf_ssim",
                "g2_sfp", "g2_sfp_24k", "g2_praf", "g2_praf_ssim"):
        cfg = json.loads((ROOT / run / "config.json").read_text(encoding="utf-8"))
        held = "att_r300_a070" if run.startswith("g1") else "att_r300_a090"
        val_conditions = set()
        val_frames = {}
        metrics_path = ROOT / run / "metrics.jsonl"
        if metrics_path.exists():
            for line in metrics_path.read_text(encoding="utf-8").splitlines():
                if '"val"' not in line or '"per_condition_psnr"' not in line:
                    continue
                entry = json.loads(line)
                val = entry.get("val") or {}
                val_conditions = set((val.get("per_condition_psnr") or {}).keys())
                val_frames = val.get("per_condition_frames") or {}
        provenance = {}
        provenance_path = ROOT / run / "run_provenance.json"
        if provenance_path.exists():
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        checks[run] = {
            "conditions": cfg.get("conditions"),
            "held_out": held,
            "held_out_in_training_conditions": held in str(cfg.get("conditions", "")),
            "val_subset_per_condition": cfg.get("val_subset_per_condition"),
            "val_conditions_seen": sorted(val_conditions),
            "held_out_in_val_records": held in val_conditions,
            "val_frames": val_frames,
            "resume_from": (provenance.get("resume_from") or {}).get("path"),
        }
    summary["record_checks"] = checks
    summary["note"] = ("paired scene bootstrap (27 scenes, 5000 draws, seed 20261213); the G1/G2 "
                       "validation subsets are 200/200 per condition vs A1 400/300 and runs are "
                       "single-seed, so differences are descriptive, not a strict single-variable test")
    with (M / "heldout_vs_a1_paired_ci.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    (M / "heldout_vs_a1_paired_ci.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: {"held_out_diff": round(v["held_out_diff"], 4),
                          "held_out_ci95": [round(x, 4) for x in v["held_out_ci95"]],
                          "all_mean": round(v["all_condition_mean_diff"], 4),
                          "all_ci": [round(x, 4) for x in v["all_condition_ci95"]]}
                      for k, v in summary["comparisons"].items()}, indent=2))


if __name__ == "__main__":
    main()
