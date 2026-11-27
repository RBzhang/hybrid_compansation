"""Aggregate the window-prototype evaluations against the single-reference baselines.

Reads every ``runs/window_*/test_*.json`` plus the published re-evaluation table
and prints (and writes) a comparison per condition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CONDITION_ORDER = ["0dB", "-10dB", "-20dB", "-40dB", "-50dB", "-60dB", "-70dB", "wireless"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-root", default="runs")
    parser.add_argument("--baseline", default="runs/reaudit_2026_11_25/summary_full_frame.json")
    parser.add_argument("--out", default="runs/window_2026_11_25/summary.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    base_by_condition: dict[str, dict[str, dict]] = {}
    for condition, payload in baseline["conditions"].items():
        base_by_condition[condition] = {model["run"]: model for model in payload["models"]}

    window_runs: dict[str, dict] = {}
    for path in sorted(Path(args.window_root).glob("window_*/test_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        condition = data["condition"]
        stage = "best" if path.stem.endswith("_best") else "last"
        window_runs.setdefault(condition, {})[stage] = {
            "path": str(path),
            "psnr": data["metrics"]["psnr"]["mean"],
            "psnr_p5": data["metrics"]["psnr"]["p5"],
            "ssim": data["metrics"]["ssim"]["mean"],
            "ms_ssim_std": data["metrics"]["ms_ssim_std"]["mean"],
            "rmse_255": data["metrics"]["rmse_255"]["mean"],
            "mae_255": data["metrics"]["mae_255"]["mean"],
            "hff": data["metrics"]["hf_ratio"]["mean"],
            "tier_c": data["acceptance"]["tier_c_pass_rate"],
            "tier_b": data["acceptance"]["tier_b_pass_rate"],
            "worse_than_input": data["acceptance"]["worse_than_input_rate"],
        }

    rows = []
    for condition in CONDITION_ORDER:
        if condition not in window_runs:
            continue
        baseline_models = base_by_condition.get(condition, {})
        n0 = next((m for m in baseline_models.values() if m["model"] == "b0"), None)
        warp = baseline_models.get(
            {"0dB": "n1_0dB_cleankey_v1"}.get(condition, f"warp_{condition.replace('-', 'neg').replace('dB', '')}_cleankey_v1")
        )
        if condition == "-60dB":
            warp = baseline_models.get("warp_neg60_cleankey_v2_20k", warp)
        if condition == "-70dB":
            warp = baseline_models.get("warp_neg70_cleankey_v2_20k", warp)
        for stage, values in window_runs[condition].items():
            rows.append(
                {
                    "condition": condition,
                    "stage": stage,
                    "window": values,
                    "n0_psnr": n0["psnr"] if n0 else None,
                    "warp_psnr": warp["psnr"] if warp else None,
                    "warp_ssim": warp["ssim"] if warp else None,
                    "delta_vs_warp": (values["psnr"] - warp["psnr"]) if warp else None,
                    "ssim_vs_warp": (values["ssim"] - warp["ssim"]) if warp else None,
                }
            )
    result = {"rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{'condition':<9}{'ckpt':<6}{'PSNR':>8}{'SSIM':>8}{'MS-SSIM':>9}{'tierC':>7}{'vsN0':>8}{'vsWarp':>9}{'dSSIM':>8}")
    for row in rows:
        w = row["window"]
        vs_n0 = f"{w['psnr']-row['n0_psnr']:+.3f}" if row["n0_psnr"] else "-"
        vs_warp = f"{row['delta_vs_warp']:+.3f}" if row["delta_vs_warp"] is not None else "-"
        dssim = f"{row['ssim_vs_warp']:+.4f}" if row["ssim_vs_warp"] is not None else "-"
        print(
            f"{row['condition']:<9}{row['stage']:<6}{w['psnr']:>8.3f}{w['ssim']:>8.4f}{w['ms_ssim_std']:>9.4f}"
            f"{w['tier_c']:>7.1%}{vs_n0:>8}{vs_warp:>9}{dssim:>8}"
        )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
