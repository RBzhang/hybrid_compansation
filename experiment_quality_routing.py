r"""Measure "route by estimated observation quality" instead of asserting it.

The docs recommend deploying NAFNet (single frame) above ~22 dB observed input
quality and the multi-frame ``window`` v2 model below ~21 dB. This script turns
that rule into a measurement on the existing test dumps. It needs **no model
inference and no new training**:

* per-frame PSNR / SSIM / MS-SSIM of both candidates are read from the existing
  ``*.samples.jsonl`` dumps (same 2,430 test No-Key frames per condition, full
  frame 320x180, corrected manifest);
* the observation-quality estimator reads only the noisy memmap cache, so a
  routing decision never sees the clean frame or the per-frame metrics;
* the estimator -> input-PSNR mapping is fitted on the **val** split, and the
  routing threshold is either fixed a priori (``--threshold 21.5``) or swept.
  Swept optima are reported as *oracle upper bounds*, not as deployable numbers.

Policies compared on the test split (``window`` chosen when quality < threshold):

  single              NAFNet everywhere
  window              window v2 everywhere
  declared            metadata-level: val mean observed input PSNR of the condition
  frame_nr            frame-level: no-reference estimate of that frame
  oracle_condition    per-condition best of the two (upper bound)
  oracle_frame        per-frame best PSNR of the two (upper bound)

Run:

    & $py .\experiment_quality_routing.py `
        --data-root 'data/metaiot_received_dataset' `
        --out 'runs/routing_2026_11_27/quality_routing.json' `
        --figure 'docs/figures/routing_threshold_sweep.png'

The 0 dB condition is excluded: it has no ``window`` v2 model (see README).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# condition -> (cache root, NAFNet dump, window dump). The dumps are all
# full-frame (crop_size=0) test evaluations on the 2,430 No-Key frames.
CONDITION_SPEC = {
    "-40dB": {
        "cache": "data/array_cache_mild",
        "single": "runs/nafnet_neg40_v1/test_best.samples.jsonl",
        "window": "runs/window_neg40_v2/test_best.samples.jsonl",
    },
    "-50dB": {
        "cache": "data/array_cache_severe",
        "single": "runs/nafnet_neg50_v1/test_best.samples.jsonl",
        "window": "runs/window_neg50_v2/test_best.samples.jsonl",
    },
    "-60dB": {
        "cache": "data/array_cache_neg60_transfer",
        "single": "runs/nafnet_neg60_nonkey_v1/test_best.samples.jsonl",
        "window": "runs/window_neg60_v2/test_best.samples.jsonl",
    },
    "-70dB": {
        "cache": "data/array_cache_severe",
        "single": "runs/nafnet_neg70_nonkey_v1/test_best.samples.jsonl",
        "window": "runs/window_neg70_w6/test_best.samples.jsonl",
    },
    "wireless": {
        "cache": "data/array_cache_severe",
        "single": "runs/nafnet_wireless_v2_20k/test_best.samples.jsonl",
        "window": "runs/window_wireless_v2_20k/test_best.samples.jsonl",
    },
}

CONDITION_ORDER = ["-40dB", "-50dB", "-60dB", "-70dB", "wireless"]
TIER_C = (25.0, 0.90)
TIER_B = (30.0, 0.95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/metaiot_received_dataset")
    parser.add_argument("--out", default="runs/routing_2026_11_27/quality_routing.json")
    parser.add_argument("--figure", default="docs/figures/routing_threshold_sweep.png")
    parser.add_argument("--threshold", type=float, default=21.5, help="a-priori routing threshold in dB")
    parser.add_argument("--threshold-min", type=float, default=17.0)
    parser.add_argument("--threshold-max", type=float, default=25.0)
    parser.add_argument("--threshold-step", type=float, default=0.25)
    parser.add_argument("--calib-stride", type=int, default=2, help="use every Nth val frame for calibration")
    parser.add_argument("--estimator", choices=("immerkaer", "mad_hp", "both"), default="both")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_dump(path: str | Path) -> dict[tuple[int, int], dict]:
    frames: dict[tuple[int, int], dict] = {}
    for row in read_jsonl(path):
        key = (int(row["sequence_id"]), int(row["frame"]))
        if key in frames:
            raise ValueError(f"duplicate frame {key} in {path}")
        frames[key] = row
    return frames


# --------------------------------------------------------------------------- #
# no-reference noise estimators (peak=1 float frames)
# --------------------------------------------------------------------------- #


def median3x3(image: np.ndarray) -> np.ndarray:
    """3x3 median filter without scipy (3x3 window median)."""
    padded = np.pad(image, 1, mode="reflect")
    stack = np.stack(
        [
            padded[dy : dy + image.shape[0], dx : dx + image.shape[1]]
            for dy in range(3)
            for dx in range(3)
        ]
    )
    return np.partition(stack, 4, axis=0)[4]


def sigma_immerkaer(image: np.ndarray) -> float:
    """Immerkaer's fast AWGN sigma estimator (Immerkaer, 1996)."""
    conv = (
        image[:-2, :-2]
        - 2.0 * image[:-2, 1:-1]
        + image[:-2, 2:]
        - 2.0 * image[1:-1, :-2]
        + 4.0 * image[1:-1, 1:-1]
        - 2.0 * image[1:-1, 2:]
        + image[2:, :-2]
        - 2.0 * image[2:, 1:-1]
        + image[2:, 2:]
    )
    return float(math.sqrt(math.pi / 2.0) * np.mean(np.abs(conv)) / 6.0)


def sigma_mad_hp(image: np.ndarray) -> float:
    """Robust sigma from the median absolute deviation of a 3x3 high-pass residual."""
    residual = image - median3x3(image)
    return float(1.4826 * np.median(np.abs(residual - np.median(residual))))


ESTIMATORS = {"immerkaer": sigma_immerkaer, "mad_hp": sigma_mad_hp}


def estimate(image: np.ndarray, name: str) -> float:
    return ESTIMATORS[name](image)


# --------------------------------------------------------------------------- #
# calibration on the val split
# --------------------------------------------------------------------------- #


def calibrate(args: argparse.Namespace) -> dict:
    """Fit sigma -> input PSNR on val non-key frames and derive per-condition quality."""
    data_root = Path(args.data_root)
    val_records = read_jsonl(data_root / "metadata" / "val.jsonl")
    by_condition: dict[str, list[dict]] = {name: [] for name in CONDITION_ORDER}
    for record in val_records:
        condition = str(record["condition"])
        if condition not in by_condition or record.get("is_key"):
            continue
        by_condition[condition].append(record)

    estimators = ["immerkaer", "mad_hp"] if args.estimator == "both" else [args.estimator]
    samples: dict[str, list[tuple[float, float]]] = {name: [] for name in estimators}
    declared: dict[str, float] = {}
    per_condition_pairs: dict[str, dict[str, list[tuple[float, float]]]] = {
        name: {condition: [] for condition in CONDITION_ORDER} for name in estimators
    }
    counts: dict[str, int] = {}

    for condition in CONDITION_ORDER:
        records = by_condition[condition]
        if not records:
            raise ValueError(f"no val records for {condition}")
        cache = Path(CONDITION_SPEC[condition]["cache"])
        clean = np.load(cache / "clean.npy", mmap_mode="r")
        noisy = np.load(cache / "noisy" / f"{condition}.npy", mmap_mode="r")
        input_psnrs: list[float] = []
        used = 0
        for index, record in enumerate(records):
            if index % max(args.calib_stride, 1) != 0:
                continue
            sequence, frame = int(record["sequence_id"]), int(record["frame"])
            clean_frame = np.asarray(clean[sequence, frame], dtype=np.float32) / 255.0
            noisy_frame = np.asarray(noisy[sequence, frame], dtype=np.float32) / 255.0
            mse = float(np.mean((noisy_frame - clean_frame) ** 2))
            psnr_true = 10.0 * math.log10(1.0 / max(mse, 1e-12))
            input_psnrs.append(psnr_true)
            for name in estimators:
                value = max(estimate(noisy_frame, name), 1e-5)
                samples[name].append((math.log10(value), psnr_true))
                per_condition_pairs[name][condition].append((math.log10(value), psnr_true))
            used += 1
        declared[condition] = float(np.mean(input_psnrs))
        counts[condition] = used

    fitted: dict[str, dict] = {}
    for name in estimators:
        xs = np.array([pair[0] for pair in samples[name]])
        ys = np.array([pair[1] for pair in samples[name]])
        slope, intercept = np.polyfit(xs, ys, 1)
        prediction = slope * xs + intercept
        ss_res = float(np.sum((ys - prediction) ** 2))
        ss_tot = float(np.sum((ys - ys.mean()) ** 2))
        per_condition: dict[str, dict] = {}
        for condition, pairs in per_condition_pairs[name].items():
            cxs = np.array([pair[0] for pair in pairs])
            cys = np.array([pair[1] for pair in pairs])
            cslope, cintercept = np.polyfit(cxs, cys, 1)
            cprediction = cslope * cxs + cintercept
            c_rmse = float(np.sqrt(np.mean((cys - cprediction) ** 2)))
            c_r2 = 1.0 - float(np.sum((cys - cprediction) ** 2)) / max(
                float(np.sum((cys - cys.mean()) ** 2)), 1e-12
            )
            per_condition[condition] = {
                "r2": c_r2,
                "rmse_db": c_rmse,
                "slope": float(cslope),
                "intercept": float(cintercept),
                "sigma_median": float(10.0 ** np.median(cxs)),
            }
        fitted[name] = {
            "slope": float(slope),
            "intercept": float(intercept),
            "r2": 1.0 - ss_res / max(ss_tot, 1e-12),
            "rmse_db": float(np.sqrt(np.mean((ys - prediction) ** 2))),
            "per_condition": per_condition,
        }

    return {
        "metadata": str(data_root / "metadata" / "val.jsonl"),
        "calib_stride": args.calib_stride,
        "frames_per_condition": counts,
        "declared_quality_db": declared,
        "estimators": fitted,
    }


def predict_psnr(log_sigma: np.ndarray, fit: dict) -> np.ndarray:
    return fit["slope"] * log_sigma + fit["intercept"]


# --------------------------------------------------------------------------- #
# test metrics
# --------------------------------------------------------------------------- #


def summarise(psnr: np.ndarray, ssim: np.ndarray, ms_ssim: np.ndarray, input_psnr: np.ndarray) -> dict:
    n = int(len(psnr))
    if n == 0:
        raise ValueError("empty metric set")
    return {
        "n": n,
        "psnr": float(np.mean(psnr)),
        "ssim": float(np.mean(ssim)),
        "ms_ssim": float(np.mean(ms_ssim)),
        "tier_c": float(np.mean((psnr >= TIER_C[0]) & (ssim >= TIER_C[1]))),
        "tier_b": float(np.mean((psnr >= TIER_B[0]) & (ssim >= TIER_B[1]))),
        "worse_than_input": float(np.mean(psnr < input_psnr)),
    }


def routed(single: dict, window: dict, use_window: np.ndarray) -> dict:
    """Pick per frame: single-frame denoiser where use_window is False."""
    out = {}
    for name in ("psnr", "ssim", "ms_ssim", "input_psnr"):
        out[name] = np.where(use_window, window[name], single[name])
    return out


def evaluate_test(args: argparse.Namespace, calibration: dict) -> dict:
    per_condition: dict[str, dict] = {}
    pooled: dict[str, dict[str, list[np.ndarray]]] = {}
    estimators = list(calibration["estimators"].keys())

    for condition in CONDITION_ORDER:
        spec = CONDITION_SPEC[condition]
        dump_single = load_dump(spec["single"])
        dump_window = load_dump(spec["window"])
        keys = sorted(set(dump_single) & set(dump_window))
        if len(keys) != len(dump_single) or len(keys) != len(dump_window):
            raise ValueError(f"{condition}: frame sets differ between dumps")
        if len(keys) != 2430:
            raise ValueError(f"{condition}: expected 2430 No-Key test frames, got {len(keys)}")

        cache = Path(spec["cache"])
        noisy = np.load(cache / "noisy" / f"{condition}.npy", mmap_mode="r")
        sigmas: dict[str, np.ndarray] = {name: np.empty(len(keys), dtype=np.float64) for name in estimators}
        for index, (sequence, frame) in enumerate(keys):
            image = np.asarray(noisy[sequence, frame], dtype=np.float32) / 255.0
            for name in estimators:
                sigmas[name][index] = max(estimate(image, name), 1e-5)

        single = {
            "psnr": np.array([dump_single[key]["psnr"] for key in keys]),
            "ssim": np.array([dump_single[key]["ssim"] for key in keys]),
            "ms_ssim": np.array([dump_single[key]["ms_ssim_std"] for key in keys]),
            "input_psnr": np.array([dump_single[key]["input_psnr"] for key in keys]),
        }
        window = {
            "psnr": np.array([dump_window[key]["psnr"] for key in keys]),
            "ssim": np.array([dump_window[key]["ssim"] for key in keys]),
            "ms_ssim": np.array([dump_window[key]["ms_ssim_std"] for key in keys]),
            "input_psnr": np.array([dump_window[key]["input_psnr"] for key in keys]),
        }
        # input PSNR is a property of the data, not of the model
        if not np.allclose(single["input_psnr"], window["input_psnr"], atol=1e-3):
            raise ValueError(f"{condition}: input PSNR differs between dumps")

        oracle_frame = routed(single, window, window["psnr"] > single["psnr"])
        better_is_window = float(np.mean(window["psnr"] > single["psnr"]))
        better_is_single = float(np.mean(window["psnr"] < single["psnr"]))
        tie = 1.0 - better_is_window - better_is_single

        table = {
            "single": summarise(**single),
            "window": summarise(**window),
            "oracle_frame": summarise(**oracle_frame),
            "better_choice_share": {"window": better_is_window, "single": better_is_single, "tie": tie},
            "declared_quality_db": calibration["declared_quality_db"][condition],
        }
        # per-condition oracle: the better of the two models by mean PSNR
        table["oracle_condition"] = (
            table["window"] if table["window"]["psnr"] > table["single"]["psnr"] else table["single"]
        )

        for name in estimators:
            fit = calibration["estimators"][name]
            psnr_est = predict_psnr(np.log10(sigmas[name]), fit)
            table[f"psnr_est_{name}"] = {
                "mean": float(np.mean(psnr_est)),
                "p5": float(np.percentile(psnr_est, 5)),
                "p95": float(np.percentile(psnr_est, 95)),
                "corr_with_true_input_psnr": float(np.corrcoef(psnr_est, single["input_psnr"])[0, 1]),
            }
            table.setdefault("policies", {})[name] = {
                "frame_nr": summarise(**routed(single, window, psnr_est < args.threshold)),
                "window_share": float(np.mean(psnr_est < args.threshold)),
            }
        table["policies"]["declared"] = {
            "declared": summarise(
                **routed(single, window, np.full(len(keys), table["declared_quality_db"] < args.threshold))
            ),
            "window_share": float(table["declared_quality_db"] < args.threshold),
        }

        per_condition[condition] = {
            "table": table,
            "arrays": {"single": single, "window": window, "sigmas": sigmas},
        }

    return per_condition


def merge_metric_dicts(dicts: list[dict]) -> dict:
    """Pool frames across conditions (equal frame counts -> average of means)."""
    keys = [key for key in dicts[0] if key != "n"]
    merged = {"n": int(sum(item["n"] for item in dicts))}
    for key in keys:
        merged[key] = float(np.mean([item[key] for item in dicts]))
    return merged


def main() -> None:
    args = parse_args()
    print("[1/3] calibrating the no-reference estimator on the val split")
    calibration = calibrate(args)
    print(json.dumps({"declared_quality_db": calibration["declared_quality_db"],
                      "estimators": {name: {"r2": fit["r2"], "rmse_db": fit["rmse_db"]}
                                     for name, fit in calibration["estimators"].items()}},
                      indent=2, ensure_ascii=False))

    print("[2/3] collecting test frames and estimating quality")
    per_condition = evaluate_test(args, calibration)

    print("[3/3] aggregating policies and sweeping the threshold")
    policies = ["single", "window", "declared", "oracle_frame", "oracle_condition"]
    estimator_names = list(calibration["estimators"].keys())
    for name in estimator_names:
        policies.append(f"frame_nr_{name}")

    aggregates: dict[str, dict] = {}
    for policy in policies:
        parts = []
        for condition in CONDITION_ORDER:
            table = per_condition[condition]["table"]
            if policy in ("single", "window", "oracle_frame", "oracle_condition"):
                parts.append(table[policy])
            elif policy == "declared":
                parts.append(table["policies"]["declared"]["declared"])
            else:
                name = policy[len("frame_nr_"):]
                parts.append(table["policies"][name]["frame_nr"])
        aggregates[policy] = merge_metric_dicts(parts)

    thresholds = np.arange(args.threshold_min, args.threshold_max + 1e-9, args.threshold_step)
    sweep: list[dict] = []
    for threshold in thresholds:
        entry: dict = {"threshold": float(threshold)}
        for name in estimator_names:
            parts = []
            window_share = []
            for condition in CONDITION_ORDER:
                item = per_condition[condition]
                table = item["table"]
                psnr_est = predict_psnr(np.log10(item["arrays"]["sigmas"][name]),
                                        calibration["estimators"][name])
                use_window = psnr_est < threshold
                parts.append(summarise(**routed(item["arrays"]["single"], item["arrays"]["window"], use_window)))
                window_share.append(float(np.mean(use_window)))
            entry[f"frame_nr_{name}"] = merge_metric_dicts(parts)
            entry[f"frame_nr_{name}_window_share"] = float(np.mean(window_share))
        parts = []
        window_share = []
        for condition in CONDITION_ORDER:
            item = per_condition[condition]
            declared = item["table"]["declared_quality_db"]
            use_window = np.full(len(item["arrays"]["single"]["psnr"]), declared < threshold)
            parts.append(summarise(**routed(item["arrays"]["single"], item["arrays"]["window"], use_window)))
            window_share.append(float(use_window[0]))
        entry["declared"] = merge_metric_dicts(parts)
        entry["declared_window_share"] = float(np.mean(window_share))
        sweep.append(entry)

    best: dict[str, dict] = {}
    for name in estimator_names:
        key = f"frame_nr_{name}"
        entry = max(sweep, key=lambda item: item[key]["psnr"])
        best[key] = {"threshold": entry["threshold"], **entry[key]}
    entry = max(sweep, key=lambda item: item["declared"]["psnr"])
    best["declared"] = {"threshold": entry["threshold"], **entry["declared"]}

    result = {
        "protocol": {
            "split": "test",
            "conditions": CONDITION_ORDER,
            "excluded": {"0dB": "no window v2 model was trained for this condition"},
            "frames_per_condition": 2430,
            "crop_size": 0,
            "metadata": "data/metaiot_received_dataset/metadata (corrected manifest)",
            "inputs": {condition: CONDITION_SPEC[condition] for condition in CONDITION_ORDER},
            "rule": "use window v2 when estimated input PSNR < threshold, else NAFNet",
            "a_priori_threshold_db": args.threshold,
            "note": (
                "Routing decisions never see the clean frame, the reference frames or the "
                "per-frame metrics; per-frame metrics of both candidates come from existing "
                "full-frame test dumps. Swept optima are oracle upper bounds."
            ),
        },
        "calibration": calibration,
        "per_condition": {
            condition: {
                "table": per_condition[condition]["table"],
            }
            for condition in CONDITION_ORDER
        },
        "aggregate_at_apriori_threshold": aggregates,
        "threshold_sweep": sweep,
        "oracle_sweep_optimum": best,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\naggregate over the 5 conditions (12,150 test frames), threshold "
          f"{args.threshold:.2f} dB:")
    header = f"{'policy':<22}{'PSNR':>8}{'SSIM':>8}{'MS-SSIM':>9}{'TierC':>8}{'TierB':>8}"
    print(header)
    for policy, metrics in aggregates.items():
        print(
            f"{policy:<22}{metrics['psnr']:>8.3f}{metrics['ssim']:>8.4f}"
            f"{metrics['ms_ssim']:>9.4f}{metrics['tier_c']:>7.1%}{metrics['tier_b']:>8.1%}"
        )
    print("\nsweep optima (oracle upper bounds):")
    for policy, item in best.items():
        print(f"  {policy:<22} threshold={item['threshold']:.2f} dB  PSNR={item['psnr']:.3f}")

    if args.figure:
        plot_sweep(sweep, aggregates, best, Path(args.figure))
        print(f"figure -> {args.figure}")
    print(f"json -> {args.out}")


def plot_sweep(sweep: list[dict], aggregates: dict, best: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(7.4, 4.6))
    thresholds = [item["threshold"] for item in sweep]
    estimator_names = [key[len("frame_nr_"):] for key in best if key.startswith("frame_nr_")]
    for name in estimator_names:
        axes.plot(thresholds, [item[f"frame_nr_{name}"]["psnr"] for item in sweep], label=f"frame routing ({name})")
    axes.plot(thresholds, [item["declared"]["psnr"] for item in sweep], label="condition routing (declared)")

    for policy, style in (("single", ":"), ("window", ":"), ("oracle_frame", "--")):
        axes.axhline(aggregates[policy]["psnr"], linestyle=style, linewidth=1.0,
                     label=f"{policy} ({aggregates[policy]['psnr']:.2f})")
    axes.set_xlabel("routing threshold: use window v2 below this estimated input PSNR (dB)")
    axes.set_ylabel("aggregate PSNR over 5 conditions (dB)")
    axes.set_title("Quality-based routing between NAFNet and window v2")
    axes.grid(alpha=0.3)
    axes.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
