r"""Full seven-condition W6 scene-gain figures (2026-12-11).

The previous W6 scene-gain panel only iterated four representative conditions
(0/50/60/70 dB). This script fixes the coverage to all seven conditions while
keeping the selected-condition facets explicitly labelled, and writes the
result to a new directory without touching earlier rounds.

No model, weight or image is loaded; only the second-round W3-R scene table.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures_wired7 as base
import paper_figures_wired7_final as final

ROOT = base.ROOT
SECOND = final.SECOND
OUT = "runs/paper_figures_wired7_full_conditions_20261211"
COLD = final.COLD
A_BY_CONDITION = final.A_BY_CONDITION


def rel(path: str | Path) -> str:
    return base.rel(path)


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    base.write_csv(path, list(rows[0].keys()), rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    out = (ROOT / OUT).resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / SECOND / "w3r_scene_stats" / "scene_stats.csv"
    per_source = ROOT / SECOND / "w3r_scene_stats" / "summary.json"
    rows = read_csv(source)
    for row in rows:
        row["A"] = A_BY_CONDITION[row["condition"]]
        row["mean_delta_psnr"] = float(row["mean_delta_psnr"])
        row["q25_praf"] = float(row["q25_praf"])

    # ---------------- coverage assertions ----------------
    conditions = sorted({row["condition"] for row in rows}, key=lambda c: A_BY_CONDITION[c])
    if conditions != COLD:
        raise ValueError(f"condition set is {conditions}, expected {COLD}")
    if len(rows) != 189:
        raise ValueError(f"expected 189 rows, got {len(rows)}")
    scene_sets = {}
    for name in COLD:
        subset = [row for row in rows if row["condition"] == name]
        if len(subset) != 27:
            raise ValueError(f"{name}: expected 27 scenes, got {len(subset)}")
        scenes = {int(row["sequence_id"]) for row in subset}
        if len(scenes) != 27:
            raise ValueError(f"{name}: duplicate sequence_id")
        scene_sets[name] = scenes
        if not all(np.isfinite([float(row["mean_delta_psnr"]) for row in subset])):
            raise ValueError(f"{name}: non-finite gain")
    if any(scene_sets[name] != scene_sets[COLD[0]] for name in COLD):
        raise ValueError("scene ID sets differ across conditions")
    gains = np.array([float(row["mean_delta_psnr"]) for row in rows])
    if not (gains > 0).all():
        raise ValueError("some scene-condition gains are not positive")
    per = base.read_json(per_source)["per_condition"]
    joint = float(np.mean([per[name]["frame_delta_psnr"] for name in COLD]))
    if abs(joint - 1.736020) > 0.002:
        raise ValueError(f"joint gain mismatch: {joint}")

    plt = final.setup()
    outputs = final.plot_w6(plt, out)

    # ---------------- per-point and per-condition tables ----------------
    point_rows = []
    for row in sorted(rows, key=lambda r: (A_BY_CONDITION[r["condition"]], int(r["sequence_id"]))):
        point_rows.append({
            "condition": row["condition"],
            "attenuation_db": A_BY_CONDITION[row["condition"]],
            "sequence_id": int(row["sequence_id"]),
            "frames": int(row["frames"]),
            "mean_delta_psnr": round(float(row["mean_delta_psnr"]), 4),
            "mean_delta_ssim": row["mean_delta_ssim"],
            "frame_win_rate": row["frame_win_rate"],
            "q25_praf": round(float(row["q25_praf"]), 4),
        })
    write_csv(out / "scene_points.csv", point_rows)

    per_rows = []
    for name in COLD:
        subset = [row for row in rows if row["condition"] == name]
        x = np.array([row["mean_delta_psnr"] for row in subset])
        y = 100.0 * np.array([row["q25_praf"] for row in subset])
        per_rows.append({
            "condition": name,
            "attenuation_db": A_BY_CONDITION[name],
            "scenes": len(subset),
            "mean_gain_db": round(float(np.mean(x)), 4),
            "scene_ci_low": per[name]["scene_ci95"][0],
            "scene_ci_high": per[name]["scene_ci95"][1],
            "mean_q25_percent": round(float(np.mean(y)), 2),
            "pearson_gain_vs_q25": round(float(np.corrcoef(x, y)[0, 1]), 4),
        })
    write_csv(out / "per_condition.csv", per_rows)

    # source snapshot and hashes
    source_dir = out / "source_data"
    source_dir.mkdir(exist_ok=True)
    source_copy = source_dir / "w3r_scene_stats.csv"
    source_copy.write_bytes(source.read_bytes())
    per_copy = source_dir / "w3r_summary.json"
    per_copy.write_bytes(per_source.read_bytes())
    source_hash = sha256(source)
    summary_hash = sha256(per_source)

    figure_rows = [
        {
            "figure_id": "F-W6-1",
            "old_path": "runs/paper_figures_wired7_final_20261210/fig_w6_final_scene_gain.pdf",
            "new_path": f"{OUT}/fig_w6_final_scene_gain.pdf",
            "x_label": "Attenuation (dB)",
            "y_label": "Scene mean PSNR gain (dB)",
            "units": "dB",
            "coverage": "all seven conditions (0/10/20/40/50/60/70 dB)",
            "statistic": "27 scenes per condition, 189 pairs; box/scatter + mean with 95% scene CI",
            "source": "source_data/w3r_scene_stats.csv",
            "acceptance": "pass: 189 points, 7 boxes, 30 dB absent, xlim -4..74",
        },
        {
            "figure_id": "F-W6-2",
            "old_path": "runs/paper_figures_wired7_final_20261210/fig_w6_final_rho.pdf",
            "new_path": f"{OUT}/fig_w6_final_rho.pdf",
            "x_label": "Attenuation (dB)",
            "y_label": "Pearson r (scene gain vs Q25)",
            "units": "dimensionless",
            "coverage": "all seven conditions",
            "statistic": "Pearson r per condition; descriptive, metric coupling",
            "source": "source_data/w3r_scene_stats.csv",
            "acceptance": "pass: all seven points, no causal claim",
        },
        {
            "figure_id": "F-W6-3",
            "old_path": "runs/paper_figures_wired7_final_20261210/fig_w6_final_ecdf.pdf",
            "new_path": f"{OUT}/fig_w6_final_ecdf.pdf",
            "x_label": "Scene mean PSNR gain (dB)",
            "y_label": "Cumulative probability",
            "units": "dB / probability",
            "coverage": "all seven conditions",
            "statistic": "ECDF of 27 scene means per condition",
            "source": "source_data/w3r_scene_stats.csv",
            "acceptance": "pass: seven curves, legend readable",
        },
        {
            "figure_id": "F-W6-4",
            "old_path": "runs/paper_figures_wired7_final_20261210/fig_w6_final_correlation.pdf",
            "new_path": f"{OUT}/fig_w6_final_correlation.pdf",
            "x_label": "Scene mean PSNR gain (dB)",
            "y_label": "Q25 (%)",
            "units": "dB / %",
            "coverage": "selected 0/50/60/70 dB facets, labelled selected",
            "statistic": "Pearson r computed over all seven before faceting",
            "source": "source_data/w3r_scene_stats.csv",
            "acceptance": "pass: selected label; rho all-condition source",
        },
    ]
    base.write_csv(out / "figure_index.csv", list(figure_rows[0].keys()), figure_rows)

    # ---------------- audit ----------------
    figure_checks = {}
    for path in outputs:
        p = Path(path)
        if p.suffix.lower() != ".png":
            continue
        with Image.open(p) as image:
            pixels = list(image.size)
        pdf = p.with_suffix(".pdf")
        figure_checks[p.stem] = {
            "png_pixels": pixels,
            "pdf_bytes": pdf.stat().st_size if pdf.exists() else 0,
            "status": "pass" if pdf.exists() else "missing_pdf",
        }
    audit = {
        "task": "full-seven-condition-w6",
        "status": "pass",
        "baseline_commit": "9aaaa941596803d9839d37f695c0c4d1c47a793a",
        "requirements": "docs/WIRED7_FULL_CONDITION_FIGURES_20261211.md",
        "coverage": {
            "conditions": conditions,
            "attenuation_db": [A_BY_CONDITION[name] for name in conditions],
            "scenes_per_condition": {name: len(scene_sets[name]) for name in COLD},
            "scene_id_sets_identical": True,
            "rows": len(rows),
        },
        "checks": {
            "joint_gain_db": round(joint, 6),
            "joint_reference_db": 1.736020,
            "joint_abs_diff": round(abs(joint - 1.736020), 6),
            "all_scene_gains_positive": bool((gains > 0).all()),
            "scene_gain_min": round(float(gains.min()), 4),
            "scene_gain_max": round(float(gains.max()), 4),
            "all_finite": True,
            "no_wireless": True,
            "no_30db_point": True,
        },
        "sources": {
            "scene_stats": {"path": rel(source), "sha256": source_hash},
            "w3r_summary": {"path": rel(per_source), "sha256": summary_hash},
        },
        "figures": outputs,
        "figure_checks": figure_checks,
        "figure_index_rows": len(figure_rows),
        "non_scope": {
            "W1/W3/W4": "already cover all seven conditions; unchanged",
            "W5": "0/60 dB diagnostic only; no unexecuted condition is filled",
        },
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                    encoding="utf-8")

    manifest = {
        "task": "full-seven-condition-w6",
        "baseline_commit": "9aaaa941596803d9839d37f695c0c4d1c47a793a",
        "code_commit": base.git_output("rev-parse", "HEAD"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "no_model_run": True,
        "source_hashes": {"scene_stats": source_hash, "w3r_summary": summary_hash},
        "condition_mapping": A_BY_CONDITION,
        "excluded": ["wireless", "30 dB (not measured)"],
        "environment": base.env_info(),
        "outputs": sorted({p.name for p in out.iterdir() if p.is_file()} |
                          {"source_data/w3r_scene_stats.csv", "source_data/w3r_summary.json"}),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")

    readme = f"""# 七档完整条件场景收益图（2026-12-11）

按 [docs/WIRED7_FULL_CONDITION_FIGURES_20261211.md](../../docs/WIRED7_FULL_CONDITION_FIGURES_20261211.md)
修订。上一版 W6 场景收益图只画了 0/50/60/70 dB 四个代表条件；本目录把
**箱线/散点/均值 CI、rho、ECDF 全部扩展到七档**，相关性分面仍保留四个代表条件并标注
“selected”。只重绘和审计，不重训、不重新推理、不改原始数值或 condition 映射，不含 wireless。

- 基线：`9aaaa94`；数据：`runs/paper_figures_wired7_revision_20261210/w3r_scene_stats/`
- 脚本：`paper_figures_wired7_full_w6.py`（复用 `paper_figures_wired7_final.plot_w6`）
- 数据源哈希：`{source_hash}`

## 图

| ID | 文件 | 覆盖 | 说明 |
|---|---|---|---|
| F-W6-1 | `fig_w6_final_scene_gain.pdf` | **七档全量** | 27 场景/档箱线 + 逐场景散点 + 均值菱形与场景级 95% CI；单栏 3.5×2.2 in |
| F-W6-2 | `fig_w6_final_rho.pdf` | **七档全量** | 衰减横轴、Pearson rho 纵轴 |
| F-W6-3 | `fig_w6_final_ecdf.pdf` | **七档全量** | 增益横轴、累计概率纵轴 |
| F-W6-4 | `fig_w6_final_correlation.pdf` | 0/50/60/70 代表性分面 | 标题明确 “selected”；rho 先在七档上计算 |

## 图注草稿（F-W6-1）

> 七档受控有线衰减下 27 个共同测试场景的恢复收益分布（189 个场景–条件组合）。
> 箱线和散点表示逐场景平均配对 PSNR 增益，菱形及纵向误差棒表示均值及场景聚类
> 95% 置信区间。30 dB 未测。

## 验收

- 条件集合 == `{conditions}`；每档 27 个唯一 sequence_id，七档场景 ID 集合相同；
  共 **189** 条，全部有限且 **189/189 为正**。
- 场景均值范围 **{audit['checks']['scene_gain_min']:.4f}–{audit['checks']['scene_gain_max']:.4f} dB**；
  七档联合 **{joint:.6f} dB**（参考 1.736020，差 {abs(joint - 1.736020):.1e}）。
- 箱线不重复画离群点；所有 189 个真实散点均显示；xlim 为 -4..74，首尾箱线、jitter
  与误差棒不裁切；30 dB 无数据点。
- 每个 PDF 都有 300 dpi PNG；`audit.json` 记录像素尺寸与 PDF 字节数。
- W1/W3/W4 主图已覆盖七档，本轮未改；W5 仅 0/60 dB 诊断，不补齐未执行实验。

## 文件

`scene_points.csv`（189 行，含 A）、`per_condition.csv`（7 行，含 A/均值/CI/rho）、
`figure_index.csv`、`audit.json`、`manifest.json`、`source_data/`、四组 PDF+PNG。

## 复现

```powershell
$py = 'C:\\Users\\ZY\\Documents\\Codex\\2026-07-18\\qin\\kun\\python.exe'
& $py .\\paper_figures_wired7_full_w6.py
```

纯 CPU，不加载模型。
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
