"""Aggregate the per-run JSON files written by ``run_eval_matrix.ps1``.

Produces one comparison table per crop setting, including the delta against the
degraded input and the Key gain of each reference model over its matching N0
baseline.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CONDITION_ORDER = ["0dB", "-10dB", "-20dB", "-40dB", "-50dB", "-60dB", "-70dB", "wireless"]

# run directory -> short display name
DISPLAY = {
    "n0_0dB_nonkey_v2": "N0",
    "n1_0dB_cleankey_v1": "N1 (Clean-Key)",
    "n0_neg50_nonkey_v1": "N0",
    "warp_neg50_cleankey_v1": "Warp v1",
    "n0_neg60_nonkey_v1": "N0",
    "nafnet_neg60_nonkey_v1": "NAFNet",
    "warp_neg60_cleankey_v1": "Warp v1 (10k)",
    "warp_neg60_cleankey_v2_20k": "Warp v2 (20k)",
    "n0_neg70_nonkey_v1": "N0",
    "nafnet_neg70_nonkey_v1": "NAFNet",
    "warp_neg70_cleankey_v1": "Warp v1 (10k)",
    "warp_neg70_cleankey_v2_20k": "Warp v2 (20k)",
    "n0_wireless_nonkey_v1": "N0",
    "warp_wireless_cleankey_v1": "Warp v1",
}

SEED_RUN = re.compile(r"^warp_gop10_(?P<cond>[a-zA-Z0-9-]+)_seed(?P<seed>\d+)_(?P<stage>v\d+(?:_\d+k)?)$")


def display_name(run: str) -> str:
    if run in DISPLAY:
        return DISPLAY[run]
    match = SEED_RUN.match(run)
    if match:
        stage = match.group("stage").replace("_20k", " (20k)")
        return f"Warp seed{match.group('seed')} {stage}"
    return run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", required=True, help="directory containing one JSON per run")
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.eval_root)
    result: dict[str, object] = {
        "eval_root": str(root),
        "label": args.label or root.name,
        "conditions": {},
    }
    for path in sorted(root.glob("*.json")):
        if path.name.endswith(".samples.json") or path.suffix != ".json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "groups" not in data:
            continue
        groups = {name: values for name, values in data["groups"].items() if name.endswith("/non_key")}
        if len(groups) != 1:
            continue
        condition, group = next(iter(groups.items()))
        condition = condition.split("/")[0]
        run = path.stem.split("_", 1)[1] if "_" in path.stem else path.stem
        for existing_run in DISPLAY:
            if path.stem.endswith(existing_run):
                run = existing_run
                break
        entry = {
            "run": run,
            "display": display_name(run),
            "model": data["model"],
            "count": group["count"],
            "crop_size": data.get("crop_size"),
            "psnr": group["psnr_mean"],
            "ssim": group["ssim_mean"],
            "ms_ssim": group["ms_ssim_mean"],
            "ms_ssim_std": group.get("ms_ssim_std_mean"),
            "mae": group["mae_mean"],
            "input_psnr": group["input_psnr_mean"],
            "input_ssim": group["input_ssim_mean"],
            "input_ms_ssim": group["input_ms_ssim_mean"],
            "input_ms_ssim_std": group.get("input_ms_ssim_std_mean"),
        }
        entry["delta_psnr"] = entry["psnr"] - entry["input_psnr"]
        entry["delta_ssim"] = entry["ssim"] - entry["input_ssim"]
        entry["delta_ms_ssim_std"] = (
            entry["ms_ssim_std"] - entry["input_ms_ssim_std"]
            if entry["ms_ssim_std"] is not None and entry["input_ms_ssim_std"] is not None
            else None
        )
        per_condition = result["conditions"].setdefault(condition, {"models": [], "crop_size": data.get("crop_size")})
        per_condition["models"].append(entry)

    for condition, payload in result["conditions"].items():
        models = payload["models"]
        models.sort(key=lambda item: item["psnr"])
        n0 = next((item for item in models if item["model"] == "b0"), None)
        nafnet = next((item for item in models if item["model"] == "nafnet"), None)
        for entry in models:
            entry["gain_over_n0"] = None if n0 is None or entry is n0 else entry["psnr"] - n0["psnr"]
            entry["gain_over_nafnet"] = (
                None
                if nafnet is None or entry is nafnet
                else entry["psnr"] - nafnet["psnr"]
            )
        payload["order"] = CONDITION_ORDER.index(condition) if condition in CONDITION_ORDER else 99

    result["conditions"] = dict(
        sorted(result["conditions"].items(), key=lambda item: item[1]["order"])
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    for condition, payload in result["conditions"].items():
        print(f"\n### {condition}  (crop {payload['crop_size']}, n={payload['models'][0]['count']})")
        print("| model | PSNR | dPSNR vs input | SSIM | MS-SSIM(std) | MAE | vs N0 |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for entry in sorted(payload["models"], key=lambda item: item["psnr"], reverse=True):
            gain_n0 = "-" if entry["gain_over_n0"] is None else f"{entry['gain_over_n0']:+.3f}"
            ms_std = "-" if entry["ms_ssim_std"] is None else f"{entry['ms_ssim_std']:.5f}"
            print(
                f"| {entry['display']} | {entry['psnr']:.3f} | {entry['delta_psnr']:+.3f} | "
                f"{entry['ssim']:.5f} | {ms_std} | {entry['mae']:.5f} | {gain_n0} |"
            )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
