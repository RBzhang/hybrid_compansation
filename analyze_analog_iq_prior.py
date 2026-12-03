r"""Can per-frame IQ/decoder statistics inform a restoration prior?

Every received BMP comes with a decoder JSON: the nine-level phase calibration
curve, 12 pilot correlations and offsets, the per-frame sample step, and the
frequency-offset fit residual.  If those frame-global IQ statistics predicted how
much restoration can recover, a dedicated IQ-conditioned prior would be
worthwhile.  This script measures that directly.

    conda run -n kun python analyze_analog_iq_prior.py `
        --root C:\baidunetdiskdownload\receivedImage `
        --samples runs\analog_nafnet_v1\test_best.samples.jsonl `
        --out runs\analog_iq_prior_analysis.json

It reports, within each pixel rate (so the rate effect is removed):
  * Pearson r between each IQ feature and the per-frame restoration gain
    (teacher PSNR - input PSNR), the input PSNR, and the teacher PSNR;
  * the R^2 of a linear model of the gain / input PSNR on all IQ features.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

RATES = (100, 200, 300, 400, 500)
TEST_SCENES = tuple(f"{i:03d}" for i in range(243, 270))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=r"C:\baidunetdiskdownload\receivedImage")
    parser.add_argument("--samples", default="runs/analog_nafnet_v1/test_best.samples.jsonl")
    parser.add_argument("--scenes", default="243-269")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", default="runs/analog_iq_prior_analysis.json")
    return parser.parse_args()


def frame_features(path: Path) -> dict | None:
    """Frame-global IQ/decoder features derived from one JSON."""
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    calibration = np.asarray(meta.get("calibration_phase_radians", []), dtype=np.float64)
    if calibration.size != 9:
        return None
    span = float(calibration[-1] - calibration[0])
    linear = np.linspace(calibration[0], calibration[-1], 9)
    linear_rmse = float(np.sqrt(np.mean((calibration - linear) ** 2)))
    pilots = np.asarray(meta.get("pilot_correlations", []), dtype=np.float64)
    offsets = np.asarray(meta.get("pilot_offsets_samples", []), dtype=np.float64)
    step = float(meta.get("last_samples_per_pixel", 5.0))
    return {
        "calibration_span": span,
        "calibration_linear_rmse": linear_rmse,
        "pilot_min": float(pilots.min()) if pilots.size else np.nan,
        "pilot_mean": float(pilots.mean()) if pilots.size else np.nan,
        "pilot_std": float(pilots.std()) if pilots.size else np.nan,
        "pilot_offset_absmax": float(np.abs(offsets).max()) if offsets.size else np.nan,
        "pilot_offset_std": float(offsets.std()) if offsets.size else np.nan,
        "sample_step_dev": abs(step / 5.0 - 1.0),
        "freq_offset_abs": abs(float(meta.get("frequency_offset_hz", 0.0))),
        "freq_fit_residual": float(meta.get("frequency_fit_residual_radians", 0.0)),
    }


def within_rate(values: np.ndarray, rates: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float64)
    for rate in RATES:
        mask = rates == rate
        if not mask.any():
            continue
        group = values[mask].astype(np.float64)
        out[mask] = (group - group.mean()) / (group.std() + 1e-12)
    return out


def r_squared(features: np.ndarray, target: np.ndarray) -> float:
    design = np.concatenate([features, np.ones((len(target), 1))], axis=1)
    beta, *_ = np.linalg.lstsq(design, target, rcond=None)
    prediction = design @ beta
    residual = ((target - prediction) ** 2).sum()
    total = ((target - target.mean()) ** 2).sum()
    return float(1.0 - residual / total)


def main() -> None:
    args = parse_args()
    if "-" in args.scenes:
        low, high = args.scenes.split("-")
        scenes = tuple(f"{i:03d}" for i in range(int(low), int(high) + 1))
    else:
        scenes = tuple(part.strip() for part in args.scenes.split(","))
    root = Path(args.root)

    tasks = []
    for rate in RATES:
        base = root / "receive_REDS" / f"{rate}KSPS"
        for scene in scenes:
            for frame in range(100):
                tasks.append((rate, scene, frame, base / scene / f"{frame:08d}.json"))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        parsed = list(pool.map(lambda task: (task, frame_features(task[3])), tasks))
    features_by_key = {
        (scene, frame, rate): feature
        for (rate, scene, frame, _), feature in parsed
        if feature is not None
    }
    print(f"parsed {len(features_by_key)} decoder JSONs")

    rows = [json.loads(line) for line in Path(args.samples).open("r", encoding="utf-8")]
    keys, gains, inputs, teachers = [], [], [], []
    for row in rows:
        key = (row["scene"], int(row["frame"]), int(row["rate"]))
        if key not in features_by_key:
            continue
        keys.append(key)
        gains.append(row["psnr"] - row["input_psnr"])
        inputs.append(row["input_psnr"])
        teachers.append(row["psnr"])
    gains = np.asarray(gains)
    inputs = np.asarray(inputs)
    teachers = np.asarray(teachers)
    rates = np.asarray([key[2] for key in keys])
    print(f"joined {len(keys)} No-Key frames")

    names = list(features_by_key[keys[0]].keys())
    matrix = np.stack([[features_by_key[key][name] for name in names] for key in keys])
    matrix = np.nan_to_num(matrix, nan=0.0)
    scaled = np.stack([within_rate(matrix[:, index], rates) for index in range(matrix.shape[1])], axis=1)
    gain_z = within_rate(gains, rates)
    input_z = within_rate(inputs, rates)
    teacher_z = within_rate(teachers, rates)

    table = []
    for index, name in enumerate(names):
        if matrix[:, index].std() < 1e-12:
            continue
        table.append({
            "feature": name,
            "r_gain": float(np.corrcoef(scaled[:, index], gain_z)[0, 1]),
            "r_input": float(np.corrcoef(scaled[:, index], input_z)[0, 1]),
            "r_teacher": float(np.corrcoef(scaled[:, index], teacher_z)[0, 1]),
        })
    table.sort(key=lambda row: -abs(row["r_input"]))

    result = {
        "frames": len(keys),
        "json_parsed": len(features_by_key),
        "scenes": f"{scenes[0]}-{scenes[-1]}",
        "rates": list(RATES),
        "correlations_within_rate": table,
        "r2_gain_from_iq_features": r_squared(scaled, gain_z),
        "r2_input_psnr_from_iq_features": r_squared(scaled, input_z),
        "note": (
            "All correlations are computed after z-scoring each quantity inside its pixel rate; "
            "the gain is teacher PSNR minus input PSNR on the same frame."
        ),
    }
    print("\nfeature                        r(gain)  r(input)  r(teacher)")
    for row in table:
        print(f"{row['feature']:<30} {row['r_gain']:+.3f}   {row['r_input']:+.3f}    {row['r_teacher']:+.3f}")
    print(f"\nR^2 of the gain from IQ features:  {result['r2_gain_from_iq_features']:.3f}")
    print(f"R^2 of the input PSNR from them:  {result['r2_input_psnr_from_iq_features']:.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
