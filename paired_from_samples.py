r"""Paired bootstrap between two per-frame dumps (no model inference needed).

Compares a single-frame baseline against window v3 on exactly the same frames by
joining their ``*.samples.jsonl`` dumps on ``(sequence_id, frame)`` and running a
5,000-draw paired bootstrap per metric (PSNR, SSIM, standard MS-SSIM).

    & $py .\paired_from_samples.py `
        --baseline runs/nafnet_wireless_v2_20k/test_best.samples.jsonl `
        --model runs/window_v3_wireless_ssim_30k/test_best.samples.jsonl `
        --condition wireless --out runs/paired_v3_vs_teacher/wireless.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--baseline-name", default="teacher")
    parser.add_argument("--model-name", default="window v3")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def normalize(row: dict) -> dict:
    """Accept both evaluate.py and fidelity-report field names."""
    if "psnr" not in row and "psnr_db" in row:
        row["psnr"] = row["psnr_db"]
    if "ms_ssim_std" not in row and "ms_ssim" in row:
        row["ms_ssim_std"] = row["ms_ssim"]
    if "mae" not in row and "mae_255" in row:
        row["mae"] = row["mae_255"]
    return row


def load(path: str) -> dict[tuple[int, int], dict]:
    rows = {}
    for line in Path(path).open("r", encoding="utf-8"):
        if not line.strip():
            continue
        row = normalize(json.loads(line))
        rows[(int(row["sequence_id"]), int(row["frame"]))] = row
    return rows


def mae_scale(rows: dict[tuple[int, int], dict]) -> float:
    """Return 255.0 if the dump stores MAE as a [0,1] fraction, else 1.0.

    ``evaluate.py`` and ``evaluate_window.py`` historically wrote MAE on
    different scales (fraction vs 0..255). Comparing them directly produced a
    meaningless ``+4.0`` MAE delta, so scale each dump by its median before
    pairing.
    """
    values = [row["mae"] for row in rows.values() if "mae" in row]
    if not values:
        return 1.0
    return 255.0 if float(np.median(values)) < 1.0 else 1.0


def summarize_delta(delta: np.ndarray, rng: np.random.Generator, draws: int) -> dict:
    indices = rng.integers(0, len(delta), size=(draws, len(delta)))
    means = delta[indices].mean(axis=1)
    return {
        "mean": float(delta.mean()),
        "median": float(np.median(delta)),
        "std": float(delta.std(ddof=1)),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        "win_rate": float((delta > 0).mean()),
        "nonnegative_rate": float((delta >= 0).mean()),
    }


def main() -> None:
    args = parse_args()
    baseline = load(args.baseline)
    model = load(args.model)
    keys = sorted(set(baseline) & set(model))
    if not keys:
        raise SystemExit("the two dumps share no frames")
    rng = np.random.default_rng(args.seed)
    # MAE is stored on different scales by different evaluators; normalise both
    # dumps to the 0..255 scale before pairing.
    scale_baseline = mae_scale(baseline)
    scale_model = mae_scale(model)
    result = {
        "condition": args.condition,
        "baseline": args.baseline,
        "model": args.model,
        "baseline_name": args.baseline_name,
        "model_name": args.model_name,
        "frames": len(keys),
        "bootstrap_draws": args.bootstrap,
        "metrics": {},
    }
    for field in ("psnr", "ssim", "ms_ssim_std", "mae"):
        if field not in baseline[keys[0]] or field not in model[keys[0]]:
            continue
        base_values = np.array([baseline[key][field] for key in keys], dtype=np.float64)
        model_values = np.array([model[key][field] for key in keys], dtype=np.float64)
        if field == "mae":
            base_values = base_values * scale_baseline
            model_values = model_values * scale_model
            result["mae_scale"] = {"baseline_multiplier": scale_baseline,
                                   "model_multiplier": scale_model}
        delta = model_values - base_values
        result["metrics"][field] = {
            "baseline_mean": float(base_values.mean()),
            "model_mean": float(model_values.mean()),
            "delta": summarize_delta(delta, rng, args.bootstrap),
        }
    # tier pass rates
    base_psnr = np.array([baseline[key]["psnr"] for key in keys])
    base_ssim = np.array([baseline[key]["ssim"] for key in keys])
    model_psnr = np.array([model[key]["psnr"] for key in keys])
    model_ssim = np.array([model[key]["ssim"] for key in keys])
    result["tiers"] = {
        "baseline": {
            "tier_c": float(np.mean((base_psnr >= 25) & (base_ssim >= 0.90))),
            "tier_b": float(np.mean((base_psnr >= 30) & (base_ssim >= 0.95))),
        },
        "model": {
            "tier_c": float(np.mean((model_psnr >= 25) & (model_ssim >= 0.90))),
            "tier_b": float(np.mean((model_psnr >= 30) & (model_ssim >= 0.95))),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    d = result["metrics"]["psnr"]["delta"]
    s = result["metrics"]["ssim"]["delta"]
    print(
        f"{args.condition:<9} n={len(keys):>5}  dPSNR={d['mean']:+.3f} "
        f"CI[{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] win={d['win_rate']:.1%}  "
        f"dSSIM={s['mean']:+.4f} win={s['win_rate']:.1%}  "
        f"TierC {result['tiers']['baseline']['tier_c']:.1%} -> {result['tiers']['model']['tier_c']:.1%}"
    )


if __name__ == "__main__":
    main()
