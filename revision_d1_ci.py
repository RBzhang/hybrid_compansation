r"""§8 supplement: D1 specialist SFP scene-cluster CI.

The D1 summary kept only the per-condition mean; this runs the SFP forward for
each specialist checkpoint (0/80/90 dB) on its condition's 2,430 test targets,
joins with the shared A1 SFP rows (same source frames) and computes the paired
27-scene bootstrap of specialist - shared (5000 draws, seed 20261213).

Output: ``revision_20261214/metrics/d1_specialist_paired_ci.csv`` + ``.json``.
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
M = REV / "metrics"
TMP = REV / "tmp_d1"
PY = sys.executable
OLD = Path("runs/attenuation_300ksps_20261213/metrics")
SPECIALISTS = {
    "a000": ("att_r300_a000", "runs/attenuation_300ksps_20261213/d1_sfp_a000/best.pt"),
    "a080": ("att_r300_a080", "runs/attenuation_300ksps_20261213/d1_sfp_a080/best.pt"),
    "a090": ("att_r300_a090", "runs/attenuation_300ksps_20261213/d1_sfp_a090/best.pt"),
}


def read(path: Path, method: str) -> dict[tuple, dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return {(row["condition_id"], row["scene"], int(row["frame"])): row
                for row in csv.DictReader(handle) if row["method"] == method}


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    shared = read(OLD / "a1_test_l10.csv.gz", "sfp")
    rows_out = []
    detail = {}
    for tag, (cid, checkpoint) in SPECIALISTS.items():
        dump = TMP / f"d1_{tag}.csv.gz"
        out = TMP / f"d1_{tag}.json"
        if not dump.exists():
            subprocess.run([
                PY, "evaluate_multi_channel.py", "--split", "test", "--gop", "10",
                "--conditions", cid, "--methods", "sfp",
                "--sfp-checkpoint", checkpoint, "--sfp-base", "32", "--sfp-meta-gop", "10",
                "--cache-root", "data/multi_channel_cache", "--batch-size", "4",
                "--samples-out", str(dump), "--out", str(out),
            ], check=True)
        spec = read(dump, "sfp")
        identities = sorted(spec)
        per_scene = {}
        for key in identities:
            scene = int(key[1])
            per_scene.setdefault(scene, []).append(
                (float(spec[key]["psnr"]), float(shared[key]["psnr"]),
                 float(spec[key]["ssim"]), float(shared[key]["ssim"]))
            )
        scenes = sorted(per_scene)
        scene_diffs = {scene: np.mean([a - b for a, b, _, _ in per_scene[scene]])
                       for scene in scenes}
        rng = np.random.default_rng(20261213)
        draws = []
        for _ in range(5000):
            indices = rng.integers(0, len(scenes), len(scenes))
            draws.append(float(np.mean([scene_diffs[scenes[i]] for i in indices])))
        point = float(np.mean(list(scene_diffs.values())))
        frames = len(identities)
        mean_spec = float(np.mean([a for key in identities for a in [float(spec[key]["psnr"])]]))
        mean_shared = float(np.mean([float(shared[key]["psnr"]) for key in identities]))
        detail[tag] = {
            "condition_id": cid, "frames": frames,
            "specialist_psnr_mean": mean_spec, "shared_psnr_mean": mean_shared,
            "diff_psnr_mean": point,
            "diff_ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "scenes": len(scenes), "pairing": "same (condition, scene, frame), shared A1 SFP rows",
        }
        rows_out.append({"tag": tag, "condition_id": cid, "frames": frames,
                         "specialist_psnr": mean_spec, "shared_psnr": mean_shared,
                         "diff_psnr": point,
                         "diff_ci95_lo": detail[tag]["diff_ci95"][0],
                         "diff_ci95_hi": detail[tag]["diff_ci95"][1]})
        print(tag, detail[tag], flush=True)
    with (M / "d1_specialist_paired_ci.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    (M / "d1_specialist_paired_ci.json").write_text(
        json.dumps({"note": "specialists are 12k-step single-condition SFPs without FFT; "
                            "shared A1 SFP is 24k steps over five conditions with FFT; "
                            "not an identical recipe", "comparisons": detail},
                   indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
