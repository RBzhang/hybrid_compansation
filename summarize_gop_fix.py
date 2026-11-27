r"""Aggregate the retrained GOP ablation (GOP=5/10/20) into one table.

Reads, for each GOP:

* ``runs/n0_neg70_gop<G>fix/test_best.json``            (full-frame N0 metrics)
* ``runs/warp_gop<G>fix_neg70_v1/test_best.json``       (full-frame Warp metrics)
* ``runs/paired_significance_gop<G>fix_neg70.json``     (paired bootstrap)

and writes a JSON summary plus a markdown table. Missing rows are reported
instead of raising, so the script can run while some GOPs are still training.

Run:

    & $py .\summarize_gop_fix.py `
        --out 'runs/gop_fix_comparison_neg70.json' `
        --markdown 'runs/gop_fix_comparison_neg70.md'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", default="-70dB")
    parser.add_argument("--gops", default="5,10,20")
    parser.add_argument("--out", default="runs/gop_fix_comparison_neg70.json")
    parser.add_argument("--markdown", default="runs/gop_fix_comparison_neg70.md")
    return parser.parse_args()


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def group_metrics(path: Path, condition: str) -> dict | None:
    payload = load_json(path)
    if payload is None:
        return None
    groups = payload.get("groups", {})
    for key, values in groups.items():
        if key == f"{condition}/non_key":
            return values
    # fall back to the only group if the naming differs
    if len(groups) == 1:
        return next(iter(groups.values()))
    return None


def paired_metrics(path: Path) -> dict | None:
    payload = load_json(path)
    if payload is None:
        return None
    return payload


def build_row(gop: int, condition: str) -> dict:
    n0_path = Path(f"runs/n0_neg70_gop{gop}fix/test_best.json")
    warp_path = Path(f"runs/warp_gop{gop}fix_neg70_v1/test_best.json")
    paired_path = Path(f"runs/paired_significance_gop{gop}fix_neg70.json")

    n0 = group_metrics(n0_path, condition)
    warp = group_metrics(warp_path, condition)
    paired = paired_metrics(paired_path)

    row: dict = {
        "gop": gop,
        "n0_dir": str(n0_path.parent) if n0 else None,
        "warp_run": str(warp_path.parent) if warp else None,
        "paired": str(paired_path) if paired else None,
    }
    if n0:
        row["frames"] = int(n0["count"])
        row["n0_psnr"] = float(n0["psnr_mean"])
        row["n0_ssim"] = float(n0["ssim_mean"])
        row["n0_ms_ssim"] = float(n0["ms_ssim_std_mean"])
    if warp:
        row["warp_psnr"] = float(warp["psnr_mean"])
        row["warp_ssim"] = float(warp["ssim_mean"])
        row["warp_ms_ssim"] = float(warp["ms_ssim_std_mean"])
    if n0 and warp:
        row["gain_psnr"] = row["warp_psnr"] - row["n0_psnr"]
        row["gain_ssim"] = row["warp_ssim"] - row["n0_ssim"]
        row["gain_ms_ssim"] = row["warp_ms_ssim"] - row["n0_ms_ssim"]
    if paired:
        for name, key in (
            ("psnr_db", "psnr"),
            ("ssim", "ssim"),
            ("ms_ssim", "ms_ssim"),
            ("ms_ssim_std", "ms_ssim_std"),
        ):
            metric = paired["metrics"].get(name)
            if not metric:
                continue
            delta = metric["delta"]
            row[f"paired_{key}_mean"] = float(delta["mean"])
            row[f"paired_{key}_median"] = float(delta["median"])
            row[f"paired_{key}_ci95"] = [
                float(delta["bootstrap_ci95_low"]),
                float(delta["bootstrap_ci95_high"]),
            ]
            row[f"paired_{key}_win_rate"] = float(delta["win_rate"])
        row["paired_frames"] = int(paired["count"])
    return row


def format_markdown(rows: list[dict], condition: str) -> str:
    lines = [
        f"# GOP ablation on the corrected manifests ({condition}, full frame)",
        "",
        "Warp retrained for each GOP on its own corrected metadata view; N0 is the same",
        "checkpoint evaluated on the same No-Key frames. Paired bootstrap: 5,000 draws.",
        "",
        "| GOP | 帧数 | N0 PSNR | Warp PSNR | 增益 | 95% CI | 胜率 | N0 SSIM | Warp SSIM | ΔSSIM | ΔMS-SSIM | ΔMS-SSIM 95% CI |",
        "|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if "gain_psnr" not in row:
            lines.append(f"| {row['gop']} | — | — | — | 未完成 | — | — | — | — | — | — | — |")
            continue
        ci = row.get("paired_psnr_ci95") or [float("nan"), float("nan")]
        ci_ms = row.get("paired_ms_ssim_std_ci95") or [float("nan"), float("nan")]
        win = row.get("paired_psnr_win_rate")
        lines.append(
            f"| {row['gop']} | {row['frames']:,} | {row['n0_psnr']:.3f} | {row['warp_psnr']:.3f} | "
            f"**{row['gain_psnr']:+.3f}** | [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
            f"{(f'{win:.1%}' if win is not None else '—')} | {row['n0_ssim']:.4f} | "
            f"{row['warp_ssim']:.4f} | {row['gain_ssim']:+.4f} | {row['gain_ms_ssim']:+.4f} | "
            f"[{ci_ms[0]:+.4f}, {ci_ms[1]:+.4f}] |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    gops = [int(value) for value in args.gops.split(",") if value.strip()]
    rows = [build_row(gop, args.condition) for gop in gops]
    payload = {
        "condition": args.condition,
        "protocol": (
            "Warp retrained on the corrected manifest of each GOP; N0 evaluated on the "
            "same No-Key test frames; full frame 320x180; corrected manifest"
        ),
        "rows": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    markdown = format_markdown(rows, args.condition)
    Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
    Path(args.markdown).write_text(markdown + "\n", encoding="utf-8")

    print(markdown)
    print(f"json -> {args.out}")
    print(f"markdown -> {args.markdown}")


if __name__ == "__main__":
    main()
