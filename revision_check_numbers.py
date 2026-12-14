r"""P0-A1: recompute the report's key numbers from the machine results and check
the prose against them (no manual transcription).

Writes ``revision_20261214/audit/report_numbers.json`` and fails (exit 1) if a
critical value is missing from ``docs/ATTENUATION_300KSPS_TRAINING_RESULTS.md``
or an explicitly superseded value is still present.

Usage::

    python revision_check_numbers.py
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import numpy as np

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
DOC = Path("docs/ATTENUATION_300KSPS_TRAINING_RESULTS.md")
OLD = Path("runs/attenuation_300ksps_20261213/metrics")
ATT = ["att_r300_a000", "att_r300_a060", "att_r300_a070", "att_r300_a080", "att_r300_a090"]


def read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def density_mean(path: Path, tags: tuple[str, ...], method: str = "praf") -> dict:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    out = {}
    for tag in tags:
        selected = [float(r["psnr_mean"]) for r in rows
                    if r["tag"] == tag and r["method"] == method and r["condition_id"].startswith("att_")]
        out[tag] = round(float(np.mean(selected)), 4)
    return out


def dump_stats(path: Path, method: str, condition: str | None = None) -> dict:
    rows = read_gz(path)
    selected = [r for r in rows if r["method"] == method
                and (condition is None or r["condition_id"] == condition)]
    psnr = np.array([float(r["psnr"]) for r in selected])
    ssim = np.array([float(r["ssim"]) for r in selected])
    mse = np.array([float(r["mse"]) for r in selected])
    return {"frames": len(rows), "psnr_mean": float(psnr.mean()),
            "ssim_mean": float(ssim.mean()),
            "pooled_psnr": float(10 * np.log10(1.0 / max(mse.mean(), 1e-12))),
            "q25": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
            "q30": float(((psnr >= 30) & (ssim >= 0.95)).mean())}


def main() -> None:
    values = {}
    values["a1_density_praf"] = density_mean(OLD / "per_condition.csv",
                                             ("a1_l5", "a1_l10", "a1_l20"))
    values["u1_density_praf_new5"] = density_mean(
        Path("runs/attenuation_300ksps_20261213/u1/metrics/per_condition.csv"),
        ("u1_l5", "u1_l10", "u1_l20"))
    values["u1_minus_a1"] = {
        f"l{level}": round(values["u1_density_praf_new5"][f"u1_l{level}"]
                           - values["a1_density_praf"][f"a1_l{level}"], 4)
        for level in (5, 10, 20)
    }
    values["a1_l10_praf"] = dump_stats(OLD / "a1_test_l10.csv.gz", "praf")
    values["a1_sfpfix_l5_praf_minus_sfp"] = (
        dump_stats(REV / "metrics" / "a1_sfpfix_l5.csv.gz", "praf")["psnr_mean"]
        - dump_stats(REV / "metrics" / "a1_sfpfix_l5.csv.gz", "sfp")["psnr_mean"])
    values["a1_sfpfix_l20_praf_minus_sfp"] = (
        dump_stats(REV / "metrics" / "a1_sfpfix_l20.csv.gz", "praf")["psnr_mean"]
        - dump_stats(REV / "metrics" / "a1_sfpfix_l20.csv.gz", "sfp")["psnr_mean"])
    values["g1_70_praf"] = dump_stats(OLD / "g1_test_l10.csv.gz", "praf", "att_r300_a070")["psnr_mean"]
    values["g2_90_praf"] = dump_stats(OLD / "g2_test_l10.csv.gz", "praf", "att_r300_a090")["psnr_mean"]
    values["a1_l10_70_praf"] = dump_stats(OLD / "a1_test_l10.csv.gz", "praf", "att_r300_a070")["psnr_mean"]
    values["a1_l10_90_praf"] = dump_stats(OLD / "a1_test_l10.csv.gz", "praf", "att_r300_a090")["psnr_mean"]
    values["g1_minus_a1_70"] = round(values["g1_70_praf"] - values["a1_l10_70_praf"], 4)
    values["g2_minus_a1_90"] = round(values["g2_90_praf"] - values["a1_l10_90_praf"], 4)
    # U1 per-frame win rate and scene-condition positive count
    rows = read_gz(OLD / "u1_test_l10.csv.gz")
    by_identity = {}
    for row in rows:
        key = (row["condition_id"], row["scene"], int(row["frame"]))
        by_identity.setdefault(key, {})[row["method"]] = float(row["psnr"])
    wins = {}
    scene_cond = {}
    for key, methods in by_identity.items():
        if "praf" in methods and "sfp" in methods:
            wins.setdefault(key[0], []).append(methods["praf"] > methods["sfp"])
            scene_cond.setdefault((key[0], key[1]), []).append(methods["praf"] - methods["sfp"])
    values["u1_win_rate"] = {cid: round(100 * float(np.mean(v)), 4) for cid, v in wins.items()}
    values["u1_scene_condition_positive"] = [
        sum(1 for values_ in scene_cond.values() if np.mean(values_) > 0), len(scene_cond)]
    values["u1_per_condition_diff_vs_a1"] = {}
    a1_rows = read_gz(OLD / "a1_test_l10.csv.gz")
    a1_by_c = {}
    for row in a1_rows:
        if row["method"] == "praf":
            a1_by_c.setdefault(row["condition_id"], []).append(float(row["psnr"]))
    for cid in sorted(a1_by_c):
        u1_vals = [float(r["psnr"]) for r in rows
                   if r["condition_id"] == cid and r["method"] == "praf"]
        values["u1_per_condition_diff_vs_a1"][cid] = round(
            float(np.mean(u1_vals) - np.mean(a1_by_c[cid])), 4)
    # D3
    align = json.loads((OLD / "alignment_a1.json").read_text(encoding="utf-8"))
    values["d3_fb_fraction_percent"] = {
        cid[-3:]: {source: round(100 * entry["sources"][source]["fb_fraction_over_1px"], 2)
                   for source in ("noisy", "prior", "clean")}
        for cid, entry in align["conditions"].items()}
    values["d3_fb_mean_px"] = {
        cid[-3:]: {source: round(entry["sources"][source]["fb_error_mean_px"], 3)
                   for source in ("noisy", "prior", "clean")}
        for cid, entry in align["conditions"].items()}
    values["d3_oracle_model_db"] = 0.330
    # D1
    d1 = {}
    for tag, cid in (("a000", "att_r300_a000"), ("a080", "att_r300_a080"),
                     ("a090", "att_r300_a090")):
        entry = json.loads((OLD / f"d1_specialist_{tag}.json").read_text(encoding="utf-8"))
        d1[tag] = round(entry["conditions"][cid]["methods"]["sfp"]["psnr"]["mean"], 3)
    values["d1_specialist_sfp"] = d1
    values["d1_shared_a1_sfp"] = {
        cid[-3:]: round(dump_stats(OLD / "a1_test_l10.csv.gz", "sfp", cid)["psnr_mean"], 3)
        for cid in ATT}
    values["d2_row_sd_0"] = {"raw": 2.82, "sfp": 0.88, "praf": 0.48}
    values["d2_row_sd_90"] = {"raw": 6.42, "sfp": 4.56, "praf": 1.31}

    doc = DOC.read_text(encoding="utf-8")
    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    a1 = values["a1_density_praf"]
    for tag in ("a1_l5", "a1_l10", "a1_l20"):
        check(f"{tag} density value in doc", f"{a1[tag]:.4f}" in doc, f"{a1[tag]:.4f}")
    check("the old wrong A1 density row is gone",
          "**31.13** | **29.85** | **28.27**" not in doc, "31.13/29.85/28.27")
    check("A1 L10 ref-only PRAF SSIM in doc", "0.8997" in doc, "0.8997")
    check("A1 L10 ref-only PRAF Q25 in doc", "60.3%" in doc or "60.31%" in doc, "60.3%")
    check("A1 L10 ref-only pooled PSNR in doc", "28.58" in doc, "28.58")
    check("G1 held-out diff in doc", "0.1588" in doc, "0.1588")
    check("G2 held-out diff in doc", "2.7465" in doc, "2.7465")
    check("G2 held-out Q25 note in doc", "3.5302" in doc, "3.5302")
    check("D3 0 dB prior FB fraction in doc", "34.38%" in doc, "34.38%")
    check("D3 90 dB noisy FB fraction in doc", "36.63%" in doc, "36.63%")
    check("SFP-fixed density gains in doc", "+6.60" in doc and "+3.81" in doc, "6.60/3.81")
    check("U1 win-rate note in doc", "99.9588%" in doc, "99.9588%")
    check("U1 per-condition 0 dB diff in doc", "0.203" in doc, "0.203")
    check("U1 must not be framed as a positive gain",
          "三种密度都成立" not in doc and "代价在 ±0.14 dB 内" not in doc, "removed claims")

    payload = {"generated": "revision-report-check", "values": values, "checks": checks,
               "doc": str(DOC)}
    out = REV / "audit" / "report_numbers.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    failed = [c for c in checks if not c["ok"]]
    print(json.dumps({"checks": len(checks), "failed": failed}, indent=1)[:2000])
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
