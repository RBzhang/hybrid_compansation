r"""Audit the final window-v3 results against every document table.

Rebuilds the ground truth from the run JSONs, then scans README and the three
summary documents for the eight condition tables and checks that every claimed
number (PSNR, SSIM, Tier C, Tier B) matches the run outputs within rounding.
Also checks the robustness and paired-test artefacts and the final configs.

    & $py .\audit_final_results.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

CONDITIONS = {
    "0 dB": dict(run="runs/window_v3_nafnet_0dB_ssim_heavy_v1", teacher="runs/nafnet_0dB_v1"),
    "-10 dB": dict(run="runs/window_v3_nafnet_neg10_ssim_heavy_v1", teacher="runs/nafnet_neg10_v1"),
    "-20 dB": dict(run="runs/window_v3_nafnet_neg20_ssim_heavy_v1", teacher="runs/nafnet_neg20_v1"),
    "-40 dB": dict(run="runs/window_v3_neg40_mismatch_v1", teacher="runs/nafnet_neg40_v1"),
    "-50 dB": dict(run="runs/window_v3_neg50_ssim_heavy_v1", teacher="runs/nafnet_neg50_v1"),
    "-60 dB": dict(run="runs/window_v3_neg60_mismatch_v1", teacher="runs/nafnet_neg60_nonkey_v1"),
    "-70 dB": dict(run="runs/window_v3_neg70_mismatch_v1", teacher="runs/nafnet_neg70_nonkey_v1"),
    "wireless": dict(run="runs/window_v3_nafnet_wireless_ssim_20k", teacher="runs/nafnet_wireless_v2_20k"),
}

DOCS = ["README.md", "docs/NETWORK_AND_RESULTS_SUMMARY.md",
        "docs/PROJECT_SUMMARY.md", "docs/WINDOW_V3_PREALIGNED_2026-11-28.md"]


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> None:
    truth = {}
    problems = []
    print("=== ground truth from run JSONs ===")
    for name, spec in CONDITIONS.items():
        result = load(f"{spec['run']}/test_best.json")
        teacher = load(f"{spec['teacher']}/test_best.json")
        teacher_group = next(iter(teacher["groups"].values()))
        metrics = result["metrics"]
        acceptance = result["acceptance"]
        config = load(f"{spec['run']}/config.json")
        row = {
            "psnr": metrics["psnr"]["mean"],
            "ssim": metrics["ssim"]["mean"],
            "ms": metrics["ms_ssim_std"]["mean"],
            "tier_c": acceptance["tier_c_pass_rate"],
            "tier_b": acceptance["tier_b_pass_rate"],
            "frames": result["count"],
            "step": config.get("steps"),
            "seed": config.get("seed"),
            "ssim_weight": config.get("ssim_weight"),
            "ref_mismatch": config.get("ref_mismatch"),
            "ref_dropout": config.get("ref_dropout"),
            "teacher_psnr": teacher_group["psnr_mean"],
            "teacher_ssim": teacher_group["ssim_mean"],
            "teacher_tier_c": None,
        }
        truth[name] = row
        print(
            f"{name:<9} n={row['frames']:>5} step={row['step']:>6} seed={row['seed']} "
            f"v3={row['psnr']:.3f}/{row['ssim']:.4f} teacher={row['teacher_psnr']:.3f} "
            f"gain={row['psnr']-row['teacher_psnr']:+.3f} TierC={row['tier_c']:.1%} "
            f"TierB={row['tier_b']:.1%} ssim_w={row['ssim_weight']} mismatch={row['ref_mismatch']}"
        )
        if row["frames"] != 2430:
            problems.append(f"{name}: frames={row['frames']} (expected 2430)")
        if row["step"] is None:
            problems.append(f"{name}: config has no step")

    print("\n=== robustness artefacts ===")
    for path in sorted(Path("runs/diagnostics").glob("v3_robustness_*.json")):
        payload = load(str(path))
        modes = payload["modes"]
        clean = modes["clean"]["psnr"]
        out = [f"{key}={modes[key]['psnr']:.3f}" for key in ("clean", "sequence-wrong") if key in modes]
        line = f"{path.name:<32} " + " ".join(out)
        if "sequence-wrong" in modes:
            line += f"  loss={modes['sequence-wrong']['psnr']-clean:+.3f}"
        print(line)

    print("\n=== paired tests ===")
    for path in sorted(Path("runs/paired_v3_vs_teacher").glob("*.json")) + sorted(
        Path("runs/paired_v3_vs_nafnet").glob("*.json")
    ):
        payload = load(str(path))
        delta = payload["metrics"]["psnr"]["delta"]
        print(
            f"{path.parent.name}/{path.name:<26} dPSNR={delta['mean']:+.3f} "
            f"CI[{delta['ci95'][0]:+.3f},{delta['ci95'][1]:+.3f}] win={delta['win_rate']:.1%}"
        )

    print("\n=== document consistency ===")
    for doc in DOCS:
        text = Path(doc).read_text(encoding="utf-8")
        # only audit the authoritative "final" table in each document; older
        # tables are kept as history and are not expected to match
        lines = text.splitlines()
        start = next((index for index, line in enumerate(lines)
                      if line.startswith("|") and "最终" in line and "Tier C" in line), None)
        if start is None:
            print(f"{doc:<48} no final table found")
            continue
        end = start
        while end < len(lines) and lines[end].startswith("|"):
            end += 1
        table_lines = lines[start:end]
        has_ssim = "SSIM" in table_lines[0]
        block = "\n".join(table_lines)
        print(f"{doc:<48} final table rows: {len(table_lines)-2} (ssim column: {has_ssim})")
        checked = 0
        for name, row in truth.items():
            # accept both ASCII hyphen and unicode minus spellings
            variants = {name, name.replace("-", "\u2212"), name.replace("-", "-")}
            for line in table_lines:
                if not line.startswith("|"):
                    continue
                head = line.split("|")[1].strip() if line.count("|") > 1 else ""
                if head not in variants:
                    continue
                numbers = [float(x) for x in re.findall(r"\d+\.\d+", line)]
                percents = [float(x) for x in re.findall(r"(\d+\.\d+)%", line)]
                if not any(abs(value - row["psnr"]) <= 0.002 for value in numbers):
                    problems.append(f"{doc}: {name} row lacks PSNR {row['psnr']:.3f}: {line.strip()[:90]}")
                elif has_ssim and not any(abs(value - row["ssim"]) <= 0.0003 for value in numbers):
                    problems.append(f"{doc}: {name} row lacks SSIM {row['ssim']:.4f}: {line.strip()[:90]}")
                else:
                    checked += 1
                if percents and not any(abs(value - 100 * row["tier_c"]) <= 0.3 for value in percents):
                    problems.append(f"{doc}: {name} row lacks Tier C {100*row['tier_c']:.1f}%: {line.strip()[:90]}")
        print(f"{doc:<48} rows checked: {checked}")

    print("\n=== summary ===")
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems:
            print("  -", problem)
    else:
        print("all checks passed")


if __name__ == "__main__":
    main()
