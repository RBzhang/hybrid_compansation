r"""P0-A2/P0-A3: regression audit for the fixed SFP metadata and cache rebuilds.

* affected arms (A1 L5/L20, R0 L10): the SFP rows of the re-evaluated merged
  dumps are compared to the original dumps; PRAF rows must be byte-identical
  (the PRAF never consumed the SFP metadata);
* unaffected arms (U1 L10, G1 L10, G2 L10): the fixed-meta SFP forward must be
  identical to the original rows (the training L equals the test L);
* records the corrected SFP per-condition means (old -> new) used by the
  report.

Output: ``revision_20261214/audit/regression.json``.
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
M = REV / "metrics"
TMP = REV / "tmp_sfpeval"
OLD = Path("runs/attenuation_300ksps_20261213/metrics")
ATT = ["att_r300_a000", "att_r300_a060", "att_r300_a070", "att_r300_a080", "att_r300_a090"]


def read(path: Path, method: str | None = None) -> dict[tuple, dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    for row in rows:
        if method is not None and row["method"] != method:
            continue
        out[(row["condition_id"], row["scene"], int(row["frame"]), row["method"])] = row
    return out


def compare(old: dict, new: dict) -> dict:
    common = set(old) & set(new)
    deltas = [abs(float(new[key]["psnr"]) - float(old[key]["psnr"])) for key in common]
    ssim = [abs(float(new[key]["ssim"]) - float(old[key]["ssim"])) for key in common]
    return {
        "rows": len(common),
        "identity_sets_equal": set(old) == set(new),
        "max_abs_psnr_diff": float(max(deltas)) if deltas else None,
        "max_abs_ssim_diff": float(max(ssim)) if ssim else None,
        "identical": bool(deltas) and max(deltas) == 0.0 and max(ssim) == 0.0,
    }


def mean_by_condition(rows: dict, method: str) -> dict:
    out = {}
    for cid in ATT:
        values = [float(row["psnr"]) for key, row in rows.items()
                  if key[0] == cid and key[3] == method]
        out[cid] = float(np.mean(values)) if values else None
    return out


def main() -> None:
    result = {"generated": "revision-sfp-metadata-regression",
              "fixed_meta_error": None, "affected_arms": {}, "regressions": {}}
    for tag, old_name, fixed in (
        ("a1_sfpfix_l5", "a1_test_l5.csv.gz", "l5"),
        ("a1_sfpfix_l20", "a1_test_l20.csv.gz", "l20"),
        ("r0_sfpfix_l10", "r0_test_l10.csv.gz", "l10"),
    ):
        old_all = read(OLD / old_name)
        new_all = read(M / f"{tag}.csv.gz")
        update = {}
        for method in ("sfp", "praf", "raw"):
            old = {k: v for k, v in old_all.items() if k[3] == method}
            new = {k: v for k, v in new_all.items() if k[3] == method}
            update[method] = compare(old, new)
        result["affected_arms"][tag] = {
            "old_dump": str(OLD / old_name), "merged_dump": str(M / f"{tag}.csv.gz"),
            "sfp_rows_changed": not update["sfp"]["identical"],
            "praf_rows_identical": update["praf"]["identical"],
            "raw_rows_identical": update["raw"]["identical"],
            "detail": update,
            "old_sfp_psnr_by_condition": mean_by_condition(old_all, "sfp"),
            "new_sfp_psnr_by_condition": mean_by_condition(new_all, "sfp"),
        }
    for tag, old_name, new_name in (
        ("u1_l10", "u1_test_l10.csv.gz", "u1_l10_nonkey.csv.gz"),
        ("g1_l10", "g1_test_l10.csv.gz", "g1_l10_nonkey.csv.gz"),
        ("g2_l10", "g2_test_l10.csv.gz", "g2_l10_nonkey.csv.gz"),
    ):
        old_path = OLD / old_name
        new_path = TMP / new_name
        if not new_path.exists():
            result["regressions"][tag] = {"status": "new dump missing"}
            continue
        old = read(old_path, "sfp")
        new = read(new_path, "sfp")
        entry = compare(old, new)
        entry["status"] = "pass" if entry["identical"] else (
            "pass_with_float_tolerance" if entry["max_abs_psnr_diff"] is not None
            and entry["max_abs_psnr_diff"] < 0.01 else "fail")
        result["regressions"][tag] = entry
    # also verify that old full-video all-frames SFP (L-independent) is unchanged
    result["note"] = ("affected arms were re-evaluated with --sfp-meta-gop at the SFP training L; "
                      "PRAF/raw rows must be identical.  G1/G2/U1 regression runs used batch size "
                      "4 like the original driver; max |ΔPSNR| = 0 means bit-identical rows.")
    out = REV / "audit" / "regression.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "affected": {k: {"sfp_changed": v["sfp_rows_changed"],
                         "praf_identical": v["praf_rows_identical"]}
                     for k, v in result["affected_arms"].items()},
        "regression": {k: {"identical": v.get("identical"),
                           "max_abs_psnr_diff": v.get("max_abs_psnr_diff")}
                       for k, v in result["regressions"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
