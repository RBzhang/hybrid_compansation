r"""Audit the final window-v3 results against every document table.

Rebuilds the ground truth from the run JSONs, then checks four things:

1. every authoritative ("最终") table in README and the three summary documents
   matches the run outputs within rounding (PSNR, SSIM, Tier B, Tier C);
2. the robustness artefact used for each condition exists, covers 2,430 test
   frames and was produced from the same checkpoint as the final model;
3. the paired-bootstrap artefact for each condition exists and its delta equals
   the table gain (so the CI/win-rate claims cannot drift away from the table);
4. README / NETWORK_AND_RESULTS_SUMMARY do not contain the superseded headline
   numbers, and do contain the current headline range, mean, max Tier B and min
   Tier C.

    & $py .\audit_final_results.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# Windows consoles default to GBK; the tables use U+2212 (minus) and CJK text.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CONDITIONS = {
    "0 dB": dict(
        safe="0dB_heavy",
        paired="0dB",
        run="runs/window_v3_nafnet_0dB_ssim_heavy_v1",
        teacher="runs/nafnet_0dB_v1",
        robustness="runs/diagnostics/v3_robustness_final_0dB_heavy.json",
    ),
    "-10 dB": dict(
        safe="neg10_heavy",
        paired="neg10",
        run="runs/window_v3_nafnet_neg10_ssim_heavy_v1",
        teacher="runs/nafnet_neg10_v1",
        robustness="runs/diagnostics/v3_robustness_final_neg10_heavy.json",
    ),
    "-20 dB": dict(
        safe="neg20_heavy",
        paired="neg20",
        run="runs/window_v3_nafnet_neg20_ssim_heavy_v1",
        teacher="runs/nafnet_neg20_v1",
        robustness="runs/diagnostics/v3_robustness_final_neg20_heavy.json",
    ),
    "-40 dB": dict(
        safe="neg40",
        paired="neg40",
        run="runs/window_v3_neg40_mismatch_v1",
        teacher="runs/nafnet_neg40_v1",
        robustness="runs/diagnostics/v3_robustness_neg40_mismatch.json",
    ),
    "-50 dB": dict(
        safe="neg50_heavy",
        paired="neg50",
        run="runs/window_v3_neg50_ssim_heavy_v1",
        teacher="runs/nafnet_neg50_v1",
        robustness="runs/diagnostics/v3_robustness_final_neg50_heavy.json",
    ),
    "-60 dB": dict(
        safe="neg60_heavy",
        paired="neg60",
        run="runs/window_v3_neg60_ssim_heavy_v1",
        teacher="runs/nafnet_neg60_nonkey_v1",
        robustness="runs/diagnostics/v3_robustness_final_neg60_heavy.json",
    ),
    "-70 dB": dict(
        safe="neg70_heavy",
        paired="neg70",
        run="runs/window_v3_neg70_mismatch_v1",
        teacher="runs/nafnet_neg70_nonkey_v1",
        robustness="runs/diagnostics/v3_robustness_neg70_mismatch.json",
    ),
    "wireless": dict(
        safe="wireless_20k",
        paired="wireless",
        run="runs/window_v3_nafnet_wireless_ssim_20k",
        teacher="runs/nafnet_wireless_v2_20k",
        robustness="runs/diagnostics/v3_robustness_final_wireless_20k.json",
    ),
}

DOCS = ["README.md", "docs/NETWORK_AND_RESULTS_SUMMARY.md",
        "docs/PROJECT_SUMMARY.md", "docs/WINDOW_V3_PREALIGNED_2026-11-28.md"]

# Entry documents must not still advertise the superseded (2026-12-01) numbers.
# Historical sections are not exempt because these specific values only ever
# belonged to the *final* tables of the previous round.
STALE_TOKENS = [
    "33.227", "33.135", "33.235", "31.682", "30.410", "29.526", "25.524",
    "+1.31", "+1.33", "+1.37", "+1.48", "+2.31", "+2.39", "+2.00",
    "88.8%", "86.0%", "86.1%", "78.4%", "37.0%", "51.6%", "54.3%", "79.8%", "11.9%", "29.569",
    "0.95–0.98", "0.95–1.70", "−0.95～−1.70", "（1.7–2.0%）",
]


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_tiers(path: str) -> dict:
    """Recompute Tier A/B/C (and the downstream-structure gate) per frame."""
    rows = [json.loads(line) for line in Path(path).open("r", encoding="utf-8") if line.strip()]
    n = len(rows)
    return {
        "n": n,
        "tier_a": sum(1 for r in rows if r["psnr"] >= 35 and r["ssim"] >= 0.98) / n,
        "tier_b": sum(1 for r in rows if r["psnr"] >= 30 and r["ssim"] >= 0.95) / n,
        "tier_c": sum(1 for r in rows if r["psnr"] >= 25 and r["ssim"] >= 0.90) / n,
        "down": sum(1 for r in rows if r["ssim"] >= 0.90 and r["ms_ssim_std"] >= 0.95
                    and r.get("grad_corr", 1.0) >= 0.90) / n,
    }


def build_truth(problems: list[str]) -> dict:
    truth = {}
    print("=== ground truth from run JSONs ===")
    for name, spec in CONDITIONS.items():
        result = load(f"{spec['run']}/test_best.json")
        teacher = load(f"{spec['teacher']}/test_best.json")
        teacher_group = next(iter(teacher["groups"].values()))
        metrics = result["metrics"]
        acceptance = result["acceptance"]
        config = load(f"{spec['run']}/config.json")
        tiers = dump_tiers(f"{spec['run']}/test_best.samples.jsonl")
        for key in ("tier_b", "tier_c"):
            if abs(tiers[key] - acceptance[f"{key}_pass_rate"]) > 0.002:
                problems.append(f"{name}: {key} in test_best.json disagrees with the per-frame dump")
        row = {
            "psnr": metrics["psnr"]["mean"],
            "ssim": metrics["ssim"]["mean"],
            "ms": metrics["ms_ssim_std"]["mean"],
            "tier_a": tiers["tier_a"],
            "tier_c": tiers["tier_c"],
            "tier_b": tiers["tier_b"],
            "down": tiers["down"],
            "frames": result["count"],
            "step": config.get("steps"),
            "seed": config.get("seed"),
            "ssim_weight": config.get("ssim_weight"),
            "ref_mismatch": config.get("ref_mismatch"),
            "ref_dropout": config.get("ref_dropout"),
            "teacher_psnr": teacher_group["psnr_mean"],
            "teacher_ssim": teacher_group["ssim_mean"],
            "safe": spec["safe"],
            "paired": spec["paired"],
            "run": spec["run"],
        }
        truth[name] = row
        print(
            f"{name:<9} n={row['frames']:>5} step={row['step']:>6} seed={row['seed']} "
            f"v3={row['psnr']:.3f}/{row['ssim']:.4f} teacher={row['teacher_psnr']:.3f} "
            f"gain={row['psnr']-row['teacher_psnr']:+.3f} TierC={row['tier_c']:.1%} "
            f"TierB={row['tier_b']:.1%} TierA={row['tier_a']:.1%} "
            f"ssim_w={row['ssim_weight']} mismatch={row['ref_mismatch']}"
        )
        if row["frames"] != 2430:
            problems.append(f"{name}: frames={row['frames']} (expected 2430)")
        if row["step"] is None:
            problems.append(f"{name}: config has no step")
    return truth


def check_robustness(truth: dict, problems: list[str]) -> None:
    print("\n=== robustness artefacts ===")
    for name, row in truth.items():
        spec = CONDITIONS[name]
        path = Path(spec["robustness"])
        if not path.exists():
            problems.append(f"{name}: missing robustness artefact {path}")
            continue
        payload = load(str(path))
        modes = payload["modes"]
        clean = modes["clean"]["psnr"]
        mismatch = modes["sequence-wrong"]["psnr"] if "sequence-wrong" in modes else None
        print(f"{name:<9} {path.name:<38} clean={clean:.3f}"
              + (f" mismatch={mismatch:.3f} loss={mismatch-clean:+.3f}" if mismatch else ""))
        if modes["clean"]["n"] != 2430:
            problems.append(f"{name}: robustness n={modes['clean']['n']} (expected 2430)")
        # The artefact must have been produced from the final checkpoint.
        ckpt = payload.get("checkpoint", "")
        if ckpt.replace("\\", "/") != f"{row['run']}/best.pt":
            problems.append(f"{name}: robustness used {ckpt}, final model is {row['run']}/best.pt")


def check_paired(truth: dict, problems: list[str]) -> None:
    print("\n=== paired tests on the final checkpoints ===")
    for name, row in truth.items():
        path = Path(f"runs/paired_v3_final_vs_teacher/{row['paired']}.json")
        if not path.exists():
            problems.append(f"{name}: missing paired artefact {path}")
            continue
        payload = load(str(path))
        delta = payload["metrics"]["psnr"]["delta"]
        expected = row["psnr"] - row["teacher_psnr"]
        print(f"{name:<9} n={payload['frames']:>5} dPSNR={delta['mean']:+.3f} "
              f"CI[{delta['ci95'][0]:+.3f},{delta['ci95'][1]:+.3f}] win={delta['win_rate']:.1%}")
        if payload["frames"] != 2430:
            problems.append(f"{name}: paired frames={payload['frames']} (expected 2430)")
        if abs(delta["mean"] - expected) > 0.01:
            problems.append(f"{name}: paired dPSNR {delta['mean']:+.3f} != table gain {expected:+.3f}")
        if delta["ci95"][0] <= 0:
            problems.append(f"{name}: paired CI lower bound is not positive")


def check_docs(truth: dict, problems: list[str]) -> None:
    print("\n=== document tables ===")
    for doc in DOCS:
        text = Path(doc).read_text(encoding="utf-8")
        # only audit the authoritative "final" table in each document; older
        # tables are kept as history and are not expected to match
        lines = text.splitlines()
        start = next((index for index, line in enumerate(lines)
                      if line.startswith("|") and "最终" in line and "Tier C" in line), None)
        if start is None:
            problems.append(f"{doc}: no final table found")
            print(f"{doc:<48} no final table found")
            continue
        end = start
        while end < len(lines) and lines[end].startswith("|"):
            end += 1
        table_lines = lines[start:end]
        has_ssim = "SSIM" in table_lines[0]
        has_tier_a = "Tier A" in table_lines[0]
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
                percents = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)%", line)]
                if not any(abs(value - row["psnr"]) <= 0.002 for value in numbers):
                    problems.append(f"{doc}: {name} row lacks PSNR {row['psnr']:.3f}: {line.strip()[:90]}")
                elif has_ssim and not any(abs(value - row["ssim"]) <= 0.0003 for value in numbers):
                    problems.append(f"{doc}: {name} row lacks SSIM {row['ssim']:.4f}: {line.strip()[:90]}")
                elif not any(abs(value - 100 * row["tier_c"]) <= 0.3 for value in percents):
                    problems.append(f"{doc}: {name} row lacks Tier C {100*row['tier_c']:.1f}%: {line.strip()[:90]}")
                elif not any(abs(value - 100 * row["tier_b"]) <= 0.3 for value in percents):
                    problems.append(f"{doc}: {name} row lacks Tier B {100*row['tier_b']:.1f}%: {line.strip()[:90]}")
                elif has_tier_a and not any(abs(value - 100 * row["tier_a"]) <= 0.3 for value in percents):
                    problems.append(f"{doc}: {name} row lacks Tier A {100*row['tier_a']:.1f}%: {line.strip()[:90]}")
                else:
                    checked += 1
        print(f"{doc:<48} rows checked: {checked}")


def check_extras(problems: list[str]) -> dict:
    """Seed replication and ensemble artefacts referenced by the docs."""
    print("\n=== seed / ensemble artefacts ===")
    extras = {
        "seed2024_14k": "runs/window_v3_nafnet_wireless_seed2024_ssim_v1/test_best.json",
        "ensemble": "runs/window_v3_nafnet_wireless_ensemble/test_best.json",
    }
    out = {}
    for name, path in extras.items():
        if not Path(path).exists():
            problems.append(f"{name}: missing {path}")
            continue
        payload = load(path)
        out[name] = payload["metrics"]["psnr"]["mean"]
        print(f"{name:<14} n={payload['count']:>5} psnr={payload['metrics']['psnr']['mean']:.3f} "
              f"ssim={payload['metrics']['ssim']['mean']:.4f} "
              f"TierC={payload['acceptance']['tier_c_pass_rate']:.1%} "
              f"TierB={payload['acceptance']['tier_b_pass_rate']:.1%}")
        if payload["count"] != 2430:
            problems.append(f"{name}: frames={payload['count']} (expected 2430)")
    return out


def check_entry_docs(truth: dict, problems: list[str], extras: dict) -> None:
    print("\n=== entry-document prose ===")
    gains = [row["psnr"] - row["teacher_psnr"] for row in truth.values()]
    low, high, mean = min(gains), max(gains), sum(gains) / len(gains)
    max_tb = max(row["tier_b"] for row in truth.values())
    min_tc = min(row["tier_c"] for row in truth.values())
    claims = [
        f"{low:+.2f}",
        f"{high:+.2f}",
        f"{mean:+.2f}",
        f"{max_tb*100:.1f}%",
        f"{min_tc*100:.1f}%",
    ]
    print(f"headline: gain {low:+.2f}..{high:+.2f} mean {mean:+.2f} "
          f"max TierB {max_tb:.1%} min TierC {min_tc:.1%}")
    for doc in DOCS[:2]:
        text = Path(doc).read_text(encoding="utf-8")
        stale = [token for token in STALE_TOKENS if token in text]
        if stale:
            problems.append(f"{doc}: superseded numbers still present: {', '.join(stale)}")
        missing = [claim for claim in claims if claim not in text]
        if missing:
            problems.append(f"{doc}: headline numbers missing: {', '.join(missing)}")
        print(f"{doc:<48} stale={len(stale)} missing={len(missing)}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-acceptance", default=None,
                        help="rewrite this JSON from the per-frame dumps (tier A/B/C + downstream)")
    args = parser.parse_args()

    problems: list[str] = []
    truth = build_truth(problems)
    check_robustness(truth, problems)
    check_paired(truth, problems)
    check_docs(truth, problems)
    extras = check_extras(problems)
    check_entry_docs(truth, problems, extras)

    if args.write_acceptance:
        payload = {
            name: {"a": row["tier_a"], "b": row["tier_b"], "c": row["tier_c"], "down": row["down"]}
            for name, row in truth.items()
        }
        Path(args.write_acceptance).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nwrote {args.write_acceptance}")

    print("\n=== summary ===")
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems:
            print("  -", problem)
        raise SystemExit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
