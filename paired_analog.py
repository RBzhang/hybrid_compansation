r"""Paired bootstrap between two analog evaluation dumps (same test frames).

    conda run -n kun python paired_analog.py `
        --a runs\analog_nafnet_v1\test_best.samples.jsonl `
        --b runs\analog_v3_v1\test_best.samples.jsonl `
        --out runs\analog_v3_v1\paired_v3_vs_prior.json `
        --label-a prior --label-b v3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RATE_ORDER = (100, 200, 300, 400, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--label-a", default="a")
    parser.add_argument("--label-b", default="b")
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def load(path: str) -> dict[tuple[str, int, int], dict]:
    rows = {}
    for line in Path(path).open("r", encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        rows[(row["scene"], int(row["frame"]), int(row["rate"]))] = row
    return rows


def bootstrap(values: np.ndarray, iterations: int, rng: np.random.Generator) -> tuple[float, float]:
    means = np.empty(iterations)
    for index in range(iterations):
        sample = rng.integers(0, values.size, values.size)
        means[index] = values[sample].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    args = parse_args()
    a = load(args.a)
    b = load(args.b)
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit("the two dumps share no frames")
    rng = np.random.default_rng(args.seed)
    result = {
        "a": args.a,
        "b": args.b,
        "label_a": args.label_a,
        "label_b": args.label_b,
        "frames": len(keys),
        "rates": {},
    }
    for rate in RATE_ORDER:
        subset = [key for key in keys if key[2] == rate]
        if not subset:
            continue
        psnr = np.array([b[key]["psnr"] - a[key]["psnr"] for key in subset])
        ssim = np.array([b[key]["ssim"] - a[key]["ssim"] for key in subset])
        low, high = bootstrap(psnr, args.iterations, rng)
        entry = {
            "n": len(subset),
            "delta_psnr": float(psnr.mean()),
            "psnr_ci95": [low, high],
            "psnr_win_rate": float((psnr > 0).mean()),
            "median_delta_psnr": float(np.median(psnr)),
            "delta_ssim": float(ssim.mean()),
            "ssim_win_rate": float((ssim > 0).mean()),
            "delta_psnr_p5": float(np.percentile(psnr, 5)),
            "delta_psnr_p95": float(np.percentile(psnr, 95)),
        }
        result["rates"][str(rate)] = entry
        print(f"{rate} kSPS n={entry['n']} dPSNR={entry['delta_psnr']:+.3f} "
              f"CI[{low:+.3f},{high:+.3f}] win={entry['psnr_win_rate']:.1%} "
              f"dSSIM={entry['delta_ssim']:+.4f}")
    all_psnr = np.array([b[key]["psnr"] - a[key]["psnr"] for key in keys])
    result["overall"] = {
        "n": len(keys),
        "delta_psnr": float(all_psnr.mean()),
        "psnr_win_rate": float((all_psnr > 0).mean()),
    }
    print(f"overall n={len(keys)} dPSNR={all_psnr.mean():+.3f} win={float((all_psnr>0).mean()):.1%}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
