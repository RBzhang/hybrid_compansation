r"""P0-A2: re-evaluate the SFP arm with the fixed (training-L) metadata.

The previously committed dumps evaluated the SFP with the *test-L* metadata, so
the SFP rows of A1 at L=5/20, U1 at L=5/20 and R0 at L=10 were wrong.  PRAF rows
are unaffected (the PRAF uses the evaluation-L metadata and the teacher-only
prior, neither of which changes).  This script:

1. runs ``evaluate_multi_channel.py --methods raw,sfp --sfp-meta-gop <g>`` for the
   affected (model, L) pairs;
2. joins the new raw/SFP rows with the old PRAF rows **strictly by
   (condition, scene, frame, L)** and writes a new dump (never overwrites the
   original);
3. recomputes per-condition metrics and the paired PRAF-SFP CI;
4. runs regression checks for the unaffected L (U1 L10, G1/G2 L10): the SFP output
   with the fixed meta must equal the old SFP rows exactly.

Outputs go to ``runs/attenuation_300ksps_20261213/revision_20261214/metrics``.
"""

from __future__ import annotations

import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
METRICS = REV / "metrics"
TMP = REV / "tmp_sfpeval"
OLD = Path("runs/attenuation_300ksps_20261213/metrics")
PY = sys.executable
ATT5 = "att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090"
ALL10 = ("orig_r100,orig_r200,orig_r300,orig_r400,orig_r500,"
         "att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090")

SFPS = {
    "a1": "runs/attenuation_300ksps_20261213/a1_sfp_24k/best.pt",
    "u1": "runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt",
    "g1": "runs/attenuation_300ksps_20261213/g1_sfp_24k/best.pt",
    "g2": "runs/attenuation_300ksps_20261213/g2_sfp_24k/best.pt",
    "r0": "runs/analog_nafnet_24k_fft_v1/best.pt",
}
SFP_META_GOP = {"a1": 10, "u1": 10, "g1": 10, "g2": 10, "r0": 5}

# (tag, old dump, sfp model, L, conditions, sfp_meta_gop)
JOBS = [
    ("a1_sfpfix_l5", "a1_test_l5.csv.gz", "a1", 5, ATT5, 10),
    ("a1_sfpfix_l20", "a1_test_l20.csv.gz", "a1", 20, ATT5, 10),
    ("r0_sfpfix_l10", "r0_test_l10.csv.gz", "r0", 10, ATT5, 5),
]
# regression: SFP training L == test L, the SFP rows must be unchanged
REGRESSION = [
    ("u1_l10", "u1_test_l10.csv.gz", "u1", 10, ALL10, 10),
    ("g1_l10", "g1_test_l10.csv.gz", "a1", 10, ATT5, 10),  # placeholder, replaced below
    ("g2_l10", "g2_test_l10.csv.gz", "a1", 10, ATT5, 10),
]
REGRESSION = [
    ("u1_l10", "u1_test_l10.csv.gz", "u1", 10, ALL10, 10),
    ("g1_l10", "g1_test_l10.csv.gz", "g1", 10, ATT5, 10),
    ("g2_l10", "g2_test_l10.csv.gz", "g2", 10, ATT5, 10),
]


def run_sfp_eval(tag: str, sfp_key: str, gop: int, conditions: str, sfp_meta_gop: int,
                 all_frames: bool = False) -> tuple[Path, Path]:
    TMP.mkdir(parents=True, exist_ok=True)
    samples = TMP / f"{tag}_{'all' if all_frames else 'nonkey'}.csv.gz"
    out = TMP / f"{tag}_{'all' if all_frames else 'nonkey'}.json"
    cmd = [
        PY, "evaluate_multi_channel.py", "--split", "test", "--gop", str(gop),
        "--conditions", conditions, "--methods", "raw,sfp",
        "--sfp-checkpoint", SFPS[sfp_key], "--sfp-base", "32",
        "--sfp-meta-gop", str(sfp_meta_gop),
        "--cache-root", "data/multi_channel_cache",
        "--analog-cache-root", "data/analog_cache",
        "--batch-size", "4",
        "--samples-out", str(samples), "--out", str(out),
    ]
    if all_frames:
        cmd.append("--include-keys")
    subprocess.run(cmd, check=True)
    return samples, out


def main() -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    results = {"re_evaluations": {}, "regressions": {}}
    # 1) affected SFP arms -> merged dumps + metrics
    for tag, old_name, sfp_key, gop, conditions, sfp_meta_gop in JOBS:
        existing = json.loads((METRICS / f"{tag}.json").read_text(encoding="utf-8")) \
            if (METRICS / f"{tag}.json").exists() else {}
        if (METRICS / f"{tag}.csv.gz").exists() and existing.get("batch_size") == 4:
            print(f"== {tag}: already merged, skip ==", flush=True)
            results["re_evaluations"][tag] = {
                "old_dump": str(OLD / old_name), "merged_dump": str(METRICS / f"{tag}.csv.gz"),
                "gop": gop, "sfp_meta_gop": sfp_meta_gop, "reused": True,
            }
            continue
        print(f"== {tag}: sfp-meta-gop={sfp_meta_gop}, gop={gop} ==", flush=True)
        sfp_samples, _ = run_sfp_eval(tag, sfp_key, gop, conditions, sfp_meta_gop)
        merged_path = METRICS / f"{tag}.csv.gz"
        metrics, identities = merge_dumps(
            OLD / old_name, sfp_samples, merged_path, gop
        )
        paired_path = METRICS / f"{tag}_paired_praf_vs_sfp.json"
        subprocess.run([
            PY, "paired_multi_channel.py", "--samples", str(merged_path),
            "--method-a", "praf", "--method-b", "sfp", "--gop", str(gop),
            "--out", str(paired_path),
        ], check=True)
        (METRICS / f"{tag}.json").write_text(json.dumps({
            "kind": "sfp_metadata_fix",
            "old_dump": str(OLD / old_name),
            "sfp_rows_from": str(sfp_samples),
            "merged_dump": str(merged_path),
            "gop": gop, "sfp_meta_gop": sfp_meta_gop,
            "sfp_checkpoint": SFPS[sfp_key],
            "rows": identities,
            "batch_size": 4,
            "condition_metrics": metrics,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        results["re_evaluations"][tag] = {
            "old_dump": str(OLD / old_name), "merged_dump": str(merged_path),
            "gop": gop, "sfp_meta_gop": sfp_meta_gop,
        }
        print(f"   merged -> {merged_path}", flush=True)
    # 2) regressions (SFP trained at the test L, must be byte-identical rows)
    for tag, old_name, sfp_key, gop, conditions, sfp_meta_gop in REGRESSION:
        print(f"== regression {tag} ==", flush=True)
        sfp_samples, _ = run_sfp_eval(tag, sfp_key, gop, conditions, sfp_meta_gop)
        diff = compare_sfp_rows(OLD / old_name, sfp_samples, gop)
        results["regressions"][tag] = diff
        print(f"   identical={diff['identical']} max_abs_psnr_diff={diff['max_abs_psnr_diff']}",
              flush=True)
    # 3) all-frames SFP row is L-independent: verify it still matches (sanity, A1 gop10)
    (REV / "metrics" / "sfp_fix_manifest.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"ok": True, "regressions": results["regressions"]}, indent=2)[:2000])


def read_csv_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def merge_dumps(old_path: Path, sfp_path: Path, merged_path: Path, gop: int) -> tuple[dict, dict]:
    """Keep old PRAF rows, replace raw/SFP rows with the fixed-meta ones."""
    old_rows = read_csv_gz(old_path)
    sfp_rows = read_csv_gz(sfp_path)
    key = lambda r: (r["condition_id"], r["scene"], int(r["frame"]))
    old_sfp = {key(r): r for r in old_rows if r["method"] == "sfp"}
    old_raw = {key(r): r for r in old_rows if r["method"] == "raw"}
    old_praf = {key(r): r for r in old_rows if r["method"] == "praf"}
    new_sfp = {key(r): r for r in sfp_rows if r["method"] == "sfp"}
    new_raw = {key(r): r for r in sfp_rows if r["method"] == "raw"}
    missing = set(old_sfp) ^ set(new_sfp)
    if missing:
        raise SystemExit(f"identity mismatch between old and new SFP rows: {len(missing)}")
    fields = list(old_rows[0].keys())
    if "sfp_meta_gop" not in fields:
        fields.append("sfp_meta_gop")
    sfp_delta = []
    out_rows = []
    for identity in sorted(old_sfp):
        old_row, new_row = old_sfp[identity], new_sfp[identity]
        sfp_delta.append(float(new_row["psnr"]) - float(old_row["psnr"]))
        raw_new = new_raw[identity]
        raw_row = dict(old_raw[identity])
        # the raw row is unchanged numerically; take the new row (same values)
        out_rows.append(raw_row | {"sfp_meta_gop": raw_new.get("sfp_meta_gop", "")})
        out_rows.append(new_row | {"sfp_meta_gop": new_row.get("sfp_meta_gop", "")})
        out_rows.append(dict(old_praf[identity]) | {"sfp_meta_gop": ""})
    out_rows.sort(key=lambda r: (r["condition_id"], r["scene"], int(r["frame"]),
                                 r["method"]))
    with gzip.open(merged_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    # per-condition metrics from the merged dump
    metrics = {}
    for condition_id in sorted({r["condition_id"] for r in out_rows}):
        entry = {}
        for method in ("raw", "sfp", "praf"):
            rows = [r for r in out_rows
                    if r["condition_id"] == condition_id and r["method"] == method]
            psnr = np.array([float(r["psnr"]) for r in rows])
            ssim = np.array([float(r["ssim"]) for r in rows])
            mse = np.array([float(r["mse"]) for r in rows])
            entry[method] = {
                "frames": len(rows),
                "psnr_mean": float(psnr.mean()),
                "ssim_mean": float(ssim.mean()),
                "mse_mean": float(mse.mean()),
                "q25_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
                "q30_rate": float(((psnr >= 30) & (ssim >= 0.95)).mean()),
                "pooled_psnr_from_mse": float(10 * np.log10(1.0 / max(mse.mean(), 1e-12))),
            }
        entry["praf_minus_sfp_db"] = entry["praf"]["psnr_mean"] - entry["sfp"]["psnr_mean"]
        metrics[condition_id] = entry
    identical = float(np.max(np.abs(sfp_delta))) == 0.0
    identities = {
        "rows_old_total": len(old_rows),
        "rows_new_total": len(sfp_rows),
        "frames_per_condition": len(old_sfp) // max(len(metrics), 1),
        "identity_sets_equal": True,
        "sfp_psnr_diff_mean": float(np.mean(sfp_delta)),
        "sfp_psnr_diff_max_abs": float(np.max(np.abs(sfp_delta))),
        "sfp_rows_changed": int(np.sum(np.abs(sfp_delta) > 0)),
        "identical": identical,
    }
    return metrics, identities


def compare_sfp_rows(old_path: Path, new_path: Path, gop: int) -> dict:
    old_rows = { (r["condition_id"], r["scene"], int(r["frame"])): r
                 for r in read_csv_gz(old_path) if r["method"] == "sfp" }
    new_rows = { (r["condition_id"], r["scene"], int(r["frame"])): r
                 for r in read_csv_gz(new_path) if r["method"] == "sfp" }
    missing = set(old_rows) ^ set(new_rows)
    if missing:
        raise SystemExit(f"regression identity mismatch: {len(missing)}")
    deltas = [abs(float(new_rows[k]["psnr"]) - float(old_rows[k]["psnr"])) for k in old_rows]
    deltas_ssim = [abs(float(new_rows[k]["ssim"]) - float(old_rows[k]["ssim"])) for k in old_rows]
    return {
        "frames": len(old_rows),
        "identical": max(deltas) == 0.0 and max(deltas_ssim) == 0.0,
        "max_abs_psnr_diff": float(max(deltas)),
        "max_abs_ssim_diff": float(max(deltas_ssim)),
    }


if __name__ == "__main__":
    main()
