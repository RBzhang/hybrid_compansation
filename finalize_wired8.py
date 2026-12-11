r"""Finalize the eight-condition wired deliverables (2026-12-11).

Builds READMEs, figure indexes, manifests and audits from the CSV/JSON outputs
of ``build_wired8_results.py`` and the data recovery audit. It also copies the
selected seven-condition W4 and W-S3 figures without changing their pixels.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "runs" / "paper_figures_wired8_20261211"
SYS = ROOT / "runs" / "system_baselines_wired8_20261211"
CONDITIONS = ["0dB", "-10dB", "-20dB", "-30dB", "-40dB", "-50dB", "-60dB", "-70dB"]
A_BY = {"0dB": 0, "-10dB": 10, "-20dB": 20, "-30dB": 30,
        "-40dB": 40, "-50dB": 50, "-60dB": 60, "-70dB": 70}


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    paper_summary = json.loads((PAPER / "summary.json").read_text(encoding="utf-8"))
    w1 = {row["condition"]: row for row in read_csv(PAPER / "w1_wired8.csv")}
    w3 = {row["condition"]: row for row in read_csv(PAPER / "w3_per_condition.csv")}
    sys_rows = read_csv(SYS / "per_condition.csv")
    full = {(row["condition"], row["method"]): row for row in sys_rows if row["scope"] == "full"}

    # copy selected seven-condition W4 if not already
    w4 = PAPER / "w4_selected7"
    w4.mkdir(exist_ok=True)
    if not (w4 / "fig_w4_selected7.pdf").exists():
        src = ROOT / "runs" / "paper_figures_wired7_revision_20261210" / "w4r_mismatch"
        shutil.copyfile(src / "fig_w4r_mismatch.pdf", w4 / "fig_w4_selected7.pdf")
        shutil.copyfile(src / "fig_w4r_mismatch.png", w4 / "fig_w4_selected7.png")
        shutil.copyfile(src / "data.csv", w4 / "data.csv")
    (w4 / "README.md").write_text(
        "# W4：selected seven-condition diagnostics\n\n"
        "This directory is the frozen seven-condition mismatch/robustness figure "
        "copied from the revision round. The new -30 dB condition was not added to "
        "the W4 stress diagnostics in this round; the figure must be cited as "
        "**selected 0/-10/-20/-40/-50/-60/-70 dB**, not as an eight-condition result.\n",
        encoding="utf-8",
    )

    # copy selected W-S3 and the -30 sample into the system directory
    old_s3 = ROOT / "runs" / "system_baselines_wired7_20261211" / "fig_ws3_qualitative.pdf"
    old_s3_png = old_s3.with_suffix(".png")
    if old_s3.exists() and not (SYS / "fig_ws3_wired8_selected.pdf").exists():
        shutil.copyfile(old_s3, SYS / "fig_ws3_wired8_selected.pdf")
        shutil.copyfile(old_s3_png, SYS / "fig_ws3_wired8_selected.png")
    qual = PAPER / "qualitative_neg30"
    if (qual / "neg30dB_median.png").exists():
        shutil.copyfile(qual / "neg30dB_median.png", SYS / "fig_ws3_wired8_neg30.png")

    # W1 table
    w1_lines = [
        "| A (dB) | Raw | Analog+SFP | PRAF-S | gain | PRAF SSIM | Q25 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        row = w1[condition]
        w1_lines.append(
            f"| {A_BY[condition]} | {float(row['raw_psnr']):.3f} | {float(row['sfp_psnr']):.3f} | "
            f"{float(row['praf_psnr']):.3f} | {float(row['paired_gain_db']):.3f} | "
            f"{float(row['praf_ssim']):.4f} | {100*float(row['praf_q25']):.1f}% |"
        )
    w1_table = "\n".join(w1_lines)
    joint = paper_summary["w3_joint"]
    w3_table_lines = [
        "| A (dB) | frame ΔPSNR | frame 95% CI | scene 95% CI | win rate |",
        "|---:|---:|---|---|---:|",
    ]
    for condition in CONDITIONS:
        row = w3[condition]
        w3_table_lines.append(
            f"| {A_BY[condition]} | {float(row['frame_delta_psnr']):.3f} | {row['frame_ci95']} | "
            f"{row['scene_ci95']} | {100*float(row['frame_win_rate']):.1f}% |"
        )
    w3_table = "\n".join(w3_table_lines)

    paper_readme = f"""# 八档有线衰减论文结果（2026-12-11）

在原有七档有线结果上恢复并加入真实 **−30 dB** 条件。原始数据来自
`C:\\baidunetdiskdownload\\analog_video\\receivedImage_-30dB`（27,000 个 320×180 L BMP），
`analog_video/source/` 与当前 `clean/` 全部逐哈希一致；`metadata_wired8/` 为八档有线、
216,000 条的版本化 manifest。原七档与 wireless 数据/文档/权重均未覆盖。

- 基线：`ccbe710`；数据恢复审计：`data_recovery/audit.json`
- 新 NAFNet：`runs/nafnet_neg30_v1/best.pt`，10k 步、train-only、val 选 best（val PSNR 31.16）
- PRAF-S：固定 `runs/window_v3_mixed_distill_nofilm_heavy_275k/best.pt`，未重训
- 八档：0/10/20/30/40/50/60/70 dB；不含 wireless

## 数据恢复与身份

- 原始 −30 dB 共 **27,000** 帧、1,584,306,000 B；全部 320×180 L；0 个坏文件。
- 复制到 `data/metaiot_received_dataset/noisy/-30dB/`，27,000 帧逐字节一致；
  transfer_inventory 的 20 个样本 SHA256 全部匹配。
- 此前遗漏原因：原始归档有 −30 dB，但本工程 `metadata/conditions.json` 与数据 README
  的条件白名单只列了 0/−10/−20/−40/−50/−60/−70/wireless；属于 manifest/导出白名单遗漏，
  不是采集缺失。原 `metadata/` 未修改。
- `metadata_wired8`：216,000 条，train/val/test 172,800/21,600/21,600；八档各 27,000；
  重复 0、缺失 0、split 序列交集为空；test 21,600 帧（2,160 参考 + 19,440 模拟）。

## W1：八档模拟目标

{w1_table}

- −30 dB 的 Specialist 没有可核验的专用权重，本轮**未补训专用模型**，因此 W1 图与表中
  Specialist 在 −30 留空；图只画 Raw/Analog+SFP/PRAF-S。不能用相邻档专用模型冒充 −30。
- PRAF-S 未见过 −30 dB；这是固定融合权重在新增衰减条件上的测试，不是八档联合训练。

![W1](fig_w1_wired8_panel.png)

## W3：八档场景统计

七档 + −30（新）共八档、每档 27 场景 × 90 模拟帧 = 19,440 帧。
27 个共同场景联合重采样 5,000 次，seed=20261211：

**八档联合增益 {joint['point_estimate_db']:.4f} dB，95% 场景 CI
[{joint['scene_cluster_ci95'][0]:.4f}, {joint['scene_cluster_ci95'][1]:.4f}]**。

{w3_table}

![W3](fig_w3_wired8_joint.png)

## W6：八档场景收益

`w3_scene_stats_wired8.csv` 为 216 行（8×27）。箱线/散点/均值 CI、rho、ECDF
均覆盖八档；30 dB 有 27 个真实散点。

![W6 scene](fig_w6_wired8_scene_gain.png)

![W6 ECDF](fig_w6_wired8_ecdf.png)

## W4 与定性

- W4 错配/偏移诊断只完成了七档（`w4_selected7/`），−30 dB **未执行**；引用时必须写
  “selected seven-condition”，不能声称八档。 
- −30 dB 定性中位样本：`qualitative_neg30/neg30dB_median.png`
  （seq 262/frame 68，ΔPSNR +1.22 dB；high +2.86，low −0.26）。

## 文件

`w1_wired8.csv`、`w3_scene_stats_wired8.csv`、`w3_per_condition.csv`、
`summary.json`、`audit.json`、`manifest.json`、`figure_index.csv`、
`fig_w1_wired8_panel.*`、`fig_w3_wired8_joint.*`、`fig_w6_wired8_*.*`、
`w4_selected7/`、`qualitative_neg30/`、`data_recovery/`、`neg30/`。

## 复现

```powershell
# 数据恢复审计（不复制时可加 --verify-only）
$py .\\prepare_wired8_neg30.py --verify-only
# NAFNet -30（10k，train-only，val 选 best）
$py .\\train.py --data-root data/metaiot_received_dataset --metadata-dir data/metaiot_received_dataset/metadata_wired8 --condition=-30dB --model nafnet --steps 10000 --batch-size 16 --crop-size 128 --workers 0 --lr 0.0002 --eval-every 1000 --val-batches 0 --key-source noisy --non-key-only --array-cache-root data/array_cache_wired8_neg30 --preload-arrays --seed 1234 --out runs/nafnet_neg30_v1
# 修复/预对齐缓存与 PRAF-S 评测见 README 的命令记录
$py .\\evaluate_wired8_neg30.py
$py .\\build_wired8_results.py
```

## 限制

- −30 Specialist/W4 未补齐；不把七档对照均值与 −30 拼成八档均值，也不声称八档全部训练覆盖。
- PRAF-S 的 condition-id 槽没有 −30 标签，loader 回退到 0；最终模型无 FiLM，A1 消融显示
  条件标签影响很小，但 −30 仍是未见条件测试。
- NAFNet −30 为 10k 协议；−30 的 SFP/PRAF 数值低于相邻 −20/−40，可能是该档采集/退化
  特性，未用 test 调参，原样报告。
"""
    (PAPER / "README.md").write_text(paper_readme, encoding="utf-8")

    # paper figure index
    fig_rows = [
        dict(figure_id="W1-8", old_path="runs/paper_figures_wired7_final_20261210/fig_w1_final_three_panel.pdf",
             new_path="runs/paper_figures_wired8_20261211/fig_w1_wired8_panel.pdf",
             x_label="Attenuation (dB)", y_label="PSNR / gain / Q25", units="dB / dB / %",
             coverage="eight wired conditions", statistic="simulated targets; scene CI",
             source="w1_wired8.csv", acceptance="pass; specialist -30 missing and blank"),
        dict(figure_id="W3-8", old_path="runs/paper_figures_wired7_final_20261210/fig_w3_final_joint_interval.pdf",
             new_path="runs/paper_figures_wired8_20261211/fig_w3_wired8_joint.pdf",
             x_label="Joint eight-condition gain (dB)", y_label="Bootstrap draws",
             units="dB / count", coverage="eight wired conditions",
             statistic="27-scene joint bootstrap, 5000 draws, seed 20261211",
             source="w3_per_condition.csv", acceptance="pass"),
        dict(figure_id="W6-8-gain", old_path="runs/paper_figures_wired7_full_conditions_20261211/fig_w6_final_scene_gain.pdf",
             new_path="runs/paper_figures_wired8_20261211/fig_w6_wired8_scene_gain.pdf",
             x_label="Attenuation (dB)", y_label="Scene mean PSNR gain (dB)",
             units="dB", coverage="eight wired conditions, 27 scenes each",
             statistic="box/scatter + mean 95% scene CI", source="w3_scene_stats_wired8.csv",
             acceptance="pass; 30 dB has 27 real points"),
        dict(figure_id="W6-8-rho", old_path="none",
             new_path="runs/paper_figures_wired8_20261211/fig_w6_wired8_rho.pdf",
             x_label="Attenuation (dB)", y_label="Pearson r", units="dimensionless",
             coverage="eight wired conditions", statistic="descriptive correlation",
             source="w3_scene_stats_wired8.csv", acceptance="pass; not causal"),
        dict(figure_id="W6-8-ecdf", old_path="none",
             new_path="runs/paper_figures_wired8_20261211/fig_w6_wired8_ecdf.pdf",
             x_label="Scene mean PSNR gain (dB)", y_label="Cumulative probability",
             units="dB", coverage="eight wired conditions", statistic="ECDF",
             source="w3_scene_stats_wired8.csv", acceptance="pass"),
        dict(figure_id="W6-8-corr", old_path="none",
             new_path="runs/paper_figures_wired8_20261211/fig_w6_wired8_correlation.pdf",
             x_label="Scene mean PSNR gain (dB)", y_label="Q25 (%)", units="dB / %",
             coverage="eight wired conditions (2x4)", statistic="Pearson r per condition",
             source="w3_scene_stats_wired8.csv", acceptance="pass; selected descriptive"),
        dict(figure_id="W4-7", old_path="runs/paper_figures_wired7_revision_20261210/w4r_mismatch/fig_w4r_mismatch.pdf",
             new_path="runs/paper_figures_wired8_20261211/w4_selected7/fig_w4_selected7.pdf",
             x_label="Attenuation (dB)", y_label="PSNR loss / Q25", units="dB / %",
             coverage="selected seven conditions; -30 not run",
             statistic="positive loss, diagnostic clean", source="w4_selected7/data.csv",
             acceptance="partial: selected seven-condition only"),
        dict(figure_id="W3-neg30-qual", old_path="none",
             new_path="runs/paper_figures_wired8_20261211/qualitative_neg30/neg30dB_median.png",
             x_label="image columns", y_label="image rows", units="n/a",
             coverage="one -30 dB median sample", statistic="qualitative; ΔPSNR +1.22 dB",
             source="PRAF/test_neg30.samples.jsonl", acceptance="pass; single sample"),
    ]
    with (PAPER / "figure_index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fig_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fig_rows)

    # system README
    hybrid_lines = [
        "| A (dB) | Hybrid SSIM | Hybrid MSE | Hybrid pooled PSNR | Hybrid Q25 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        row = full[(condition, "hybrid")]
        hybrid_lines.append(
            f"| {A_BY[condition]} | {float(row['ssim']):.4f} | {float(row['mse']):.6f} | "
            f"{row['pooled_psnr']} | {100*float(row['q25']):.1f}% |"
        )
    hybrid_table = "\n".join(hybrid_lines)
    sys_readme = f"""# 八档四系统完整视频对照（2026-12-11）

按 `docs/SYSTEM_BASELINE_COMPARISON_20261211.md` 扩展为八档有线衰减
（0/10/20/30/40/50/60/70 dB），沿用七个已通过的系统定义：

* Pure Analog：所有时刻真实 `noisy`（含参考位置）
* Analog + SFP：NAFNet 从真实 `noisy` 恢复，含参考位置，不读 GT/Key
* Hybrid：真实数字参考位置用 GT；其余 2,430 帧用固定 PRAF-S dump
* Ideal Digital：全 GT（无损上界假设）

完整视频 2,700 帧/档、八档 **21,600**；模拟目标 2,430/档、八档 **19,440**；
参考 270/档、共 **2,160**；27 共同场景。

## Full-video Hybrid

{hybrid_table}

GT：MSE=0、SSIM=1、Q25/Q30=100%、PSNR=∞（JSON null，CSV inf）。
完整视频 Raw/SFP/GT 的全部数值见 `per_condition.csv`；逐帧见 `frames_full.csv`；
逐场景见 `per_scene.csv`。

## 数字 payload

单帧 56.25 KiB；每 100 帧 Hybrid 562.5 KiB、Ideal 5,625 KiB；L10 参考使未压缩
数字 payload 相对全数字减少 **90%**。不代表 PHY 速率/带宽/功耗/交付率。

## 定性

`fig_ws3_wired8_selected.pdf`：原代表样本（0/50/60 dB），明确 selected；
`fig_ws3_wired8_neg30.png`：真实 −30 dB 中位样本（seq 262/frame 68）。

## 限制

- GT 是理想数字参考假设，不是实测数字链路；完整视频是离线拼接。
- 不含 wireless；不推导实际吞吐、时延、能量或可靠性。
- W-S4 插值基线未执行。
"""
    (SYS / "README.md").write_text(sys_readme, encoding="utf-8")
    sys_fig_rows = [
        dict(figure_id="WS2-8", old_path="runs/system_baselines_wired7_20261211/fig_ws2_full_video_metrics.pdf",
             new_path="runs/system_baselines_wired8_20261211/fig_ws2_wired8_full_video.pdf",
             x_label="Attenuation (dB)", y_label="SSIM / mean MSE / Q25", units="dimensionless / MSE / %",
             coverage="eight wired conditions, full 2700/condition",
             statistic="full-video metrics; GT lossless", source="summary.json, per_condition.csv",
             acceptance="pass; 30 dB included"),
        dict(figure_id="WS3-8-selected", old_path="runs/system_baselines_wired7_20261211/fig_ws3_qualitative.pdf",
             new_path="runs/system_baselines_wired8_20261211/fig_ws3_wired8_selected.pdf",
             x_label="image columns", y_label="image rows", units="n/a",
             coverage="selected 0/50/60 dB", statistic="four-system legend",
             source="system_baselines_wired7_20261211", acceptance="pass; selected"),
        dict(figure_id="WS3-8-neg30", old_path="none",
             new_path="runs/system_baselines_wired8_20261211/fig_ws3_wired8_neg30.png",
             x_label="image columns", y_label="image rows", units="n/a",
             coverage="one -30 dB median sample", statistic="qualitative",
             source="runs/paper_figures_wired8_20261211/qualitative_neg30",
             acceptance="pass; single sample"),
    ]
    with (SYS / "figure_index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sys_fig_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sys_fig_rows)

    # manifests and audits
    checkpoint = ROOT / "runs" / "window_v3_mixed_distill_nofilm_heavy_275k" / "best.pt"
    nafnet = ROOT / "runs" / "nafnet_neg30_v1" / "best.pt"
    data_recovery = PAPER / "data_recovery" / "audit.json"
    paper_audit = {
        "task": "wired8-paper-results",
        "status": "partial",
        "baseline_commit": "ccbe710521779911987b3f75fbd192f148b0e12f",
        "conditions": CONDITIONS,
        "counts": {"simulated": 19440, "full": 21600, "reference": 2160,
                   "scenes": 27, "per_condition": 2700},
        "data_recovery": "data_recovery/audit.json",
        "w1": w1,
        "w3_joint": joint,
        "missing": {
            "specialist_-30": "not trained; W1 specialist cell blank",
            "w4_-30": "not run; W4 is selected seven-condition",
        },
        "checkpoint_sha256": {"praf": sha256(checkpoint), "nafnet_neg30": sha256(nafnet)},
        "figures": [row["new_path"] for row in fig_rows],
        "figure_checks": {},
    }
    from PIL import Image
    for path in PAPER.glob("*.png"):
        with Image.open(path) as image:
            paper_audit["figure_checks"][path.stem] = {"png_pixels": list(image.size),
                                                       "pdf_bytes": path.with_suffix(".pdf").stat().st_size
                                                       if path.with_suffix(".pdf").exists() else 0}
    (PAPER / "audit.json").write_text(json.dumps(paper_audit, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    paper_manifest = {
        "task": "wired8-paper-results",
        "baseline_commit": "ccbe710521779911987b3f75fbd192f148b0e12f",
        "code_commit": "",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "conditions": {c: A_BY[c] for c in CONDITIONS},
        "data_recovery": "data_recovery/audit.json",
        "checkpoints": {"praf": str(checkpoint), "nafnet_neg30": str(nafnet),
                        "sha256": {"praf": sha256(checkpoint), "nafnet_neg30": sha256(nafnet)}},
        "outputs": sorted(p.name for p in PAPER.iterdir() if p.is_file()),
        "notes": ["W1/W3/W6 eight-condition complete", "specialist -30 missing",
                  "W4 selected seven-condition", "no retraining of the shared PRAF-S"],
    }
    (PAPER / "manifest.json").write_text(json.dumps(paper_manifest, indent=2, ensure_ascii=False),
                                         encoding="utf-8")

    sys_audit = {
        "task": "system-baselines-wired8",
        "status": "pass",
        "counts": {"full": 21600, "simulated": 19440, "reference": 2160,
                   "per_condition": 2700, "scenes": 27},
        "gt": {"hybrid_reference": "GT", "ideal_all": "GT",
               "analog_sfp": "noisy-only NAFNet; all 2700 frames"},
        "checkpoint_sha256": {"praf": sha256(checkpoint), "nafnet_neg30": sha256(nafnet)},
        "figures": [row["new_path"] for row in sys_fig_rows],
        "notes": ["GT lossless stored as null+is_lossless in JSON / inf in CSV",
                  "no digital PHY/throughput/power claims"],
    }
    (SYS / "audit.json").write_text(json.dumps(sys_audit, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    sys_manifest = {
        "task": "system-baselines-wired8",
        "baseline_commit": "ccbe710521779911987b3f75fbd192f148b0e12f",
        "code_commit": "",
        "conditions": {c: A_BY[c] for c in CONDITIONS},
        "checkpoint_sha256": {"praf": sha256(checkpoint), "nafnet_neg30": sha256(nafnet)},
        "outputs": sorted(p.name for p in SYS.iterdir() if p.is_file()),
        "no_training": False,
        "w_s4": "deferred",
    }
    (SYS / "manifest.json").write_text(json.dumps(sys_manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print("wrote documentation and manifests")


if __name__ == "__main__":
    main()
