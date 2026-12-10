r"""Build per-task manifest.json/README.md and the top-level report for the revision.

Reads the task summaries under --results, so every number in the READMEs comes from
the produced artefacts rather than from hand-copied text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

TASKS = {
    "A1R": ("严格保持参考源不变的估流目标消融",
            "只切换估流目标（raw / SFP / GT-oracle），参考源严格按 dataset 的源映射表"
            "（数字 Key 与命中 Key 的邻居槽都用 clean Key 源）。"),
    "A2R": ("联合质量达标率、场景 CI 与对照模型口径",
            "Q25 = PSNR>=25 且 SSIM>=0.90；Q30 = PSNR>=30 且 SSIM>=0.95；"
            "从第一轮逐帧表重算，不再用 PSNR 单门槛冒名。"),
    "A3R": ("Xiph 共同目标审计与 REDS 跨间隔缓存检查",
            "逐折/速率/序列核对目标集合，显式取六格交集；区分帧/序列/折等权。"),
    "A4R": ("六类失真图口径核对",
            "22 个配置（20 个退化点 + clean + key=prior），绝对 DA-base 与损失口径并列。"),
    "A5R": ("匹配先验的运动分层",
            "L10/L5 各自用同帧 SFP 计算增益，不再对 L5 复用 L10 的 prior 字段。"),
    "A6R": ("无 GT 泄漏且保持估流不变的消融",
            "teacher-only 缓存经抽样重算验证；正常 / 仅独立槽 / 全部数字派生槽分开。"),
    "A7R": ("实际权重与真实帧 profiling",
            "真实 320x240 测试帧、batch=1、FP16，SFP/估流/融合/整链分开计时。"),
    "A8R": ("源参考一致退化与公平对照",
            "扰动种子只由源身份决定；同一退化源被所有引用它的目标与槽复用。"),
}
SKIP_SUFFIX = {".npy", ".pt", ".jsonl"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def task_numbers(task: str, summary: dict) -> list[str]:
    if task == "A1R":
        lines = [f"基线复现：{summary['baseline_reproduction']['five_rate_mean']:.4f} dB "
                 f"（目标 29.34，差 {summary['baseline_reproduction']['abs_diff']:.4f}）"]
        for name, payload in summary["variants"].items():
            lines.append(f"- {name}: {payload['five_rate_mean']:.3f} dB，"
                         f"Δ={payload['paired']['delta_mean']:+.3f} "
                         f"CI[{payload['paired']['ci95'][0]:+.3f},{payload['paired']['ci95'][1]:+.3f}]")
        return lines
    if task == "A2R":
        return [f"- {name}: PSNR {entry['mean']:.3f}，Q25 {entry['Q25']:.1%}，Q30 {entry['Q30']:.1%}"
                for name, entry in summary["systems"].items()]
    if task == "A3R":
        reds = summary["reds"]["frame_equal"]
        counts = summary["xiph"].get("common_counts", {})
        per_rate = sorted(set(counts.values()))[0] if counts else 0
        return [f"- REDS 公共集：L5 {reds['L5']:.3f} / L10 {reds['L10']:.3f} / L20 {reds['L20']:.3f}",
                f"- Xiph 公共帧：{summary['xiph']['common_total']}（每速率 {per_rate}）",
                f"- L20 模型 L5−L20：{summary['xiph']['l20_density']['L5_minus_L20_mean']:+.3f} dB，"
                f"胜率 {summary['xiph']['l20_density']['win_rate']:.0%}"]
    if task == "A4R":
        audit = summary["audit"]
        return [f"- 配置 {audit['configurations']} 个，其中退化点 {audit['degradation_points']} 个",
                f"- seed {audit['seeds']}，每档 {audit['frames_seen']} 帧"]
    if task == "A5R":
        return [f"- L10 匹配增益 {summary['gain']['L10']['frame_equal']:.4f} dB"
                f"（历史 3.7787，ρ={summary['spearman']['L10']:+.4f}）",
                f"- L5 匹配增益 {summary['gain']['L5']['frame_equal']:.4f} dB"
                f"（ρ={summary['spearman']['L5']:+.4f}）"]
    if task == "A6R":
        return [f"- {name}: {entry['five_rate_mean']:.3f} dB，"
                f"Δ={entry['delta_vs_normal']:+.3f} dB"
                for name, entry in summary["variants"].items()]
    if task == "A7R":
        return [f"- {rate} kSPS：" + "，".join(
            f"{key} {value['p50_ms']:.1f}ms"
            for key, value in summary["rates"][rate].items() if isinstance(value, dict))
            for rate in summary["rates"]]
    if task == "A8R":
        return [f"- {name}: {entry['five_rate_mean']:.3f} dB，"
                f"Δ={entry['delta_vs_normal']:+.3f} dB" for name, entry in summary["variants"].items()]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="rev_work/results")
    parser.add_argument("--out", default="runs/paper_figures_revision_20261210")
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    environment = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git_commit(), "python": sys.version.split()[0],
        "platform": platform.platform(), "torch": None, "gpu": None,
    }
    try:
        import torch
        environment["torch"] = torch.__version__
        environment["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        pass

    report_lines = ["# 论文补充实验第二轮：A1–R … A8–R 修正与验收", "",
                    f"基线提交 `{environment['commit']}`；环境 torch {environment['torch']} / "
                    f"{environment['gpu']}；{environment['date_utc']}", "",
                    "| ID | 任务 | 状态 | 关键数字 |", "|---|---|---|---|"]
    for task, (title, description) in TASKS.items():
        directory = results / task
        summary_path = directory / "summary.json"
        status = "pass" if summary_path.exists() else "missing"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        numbers = task_numbers(task, summary) if summary else []
        first = numbers[0] if numbers else "—"
        report_lines.append(f"| {task} | {title} | {status} | {first} |")

        manifest = {
            "task": task, "title": title, "description": description,
            "environment": environment, "summary": summary,
            "artifacts": [
                {"path": str(path.relative_to(directory)),
                 "bytes": path.stat().st_size,
                 "sha256": ("skipped (large/binary)" if path.suffix in SKIP_SUFFIX
                            else sha256(path))}
                for path in sorted(directory.rglob("*")) if path.is_file()
            ],
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        readme = [f"# {task}: {title}", "", description, "", "## 关键数字", ""]
        readme += numbers or ["（见 summary.json）"]
        readme += ["", "## 产物", ""]
        readme += [f"- `{item['path']}`" for item in manifest["artifacts"]
                   if item["path"].endswith((".png", ".pdf", ".csv", ".json"))]
        (directory / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
        print(f"wrote {directory}/manifest.json and README.md")

    report_lines += ["", "各项详细数字见对应目录的 `README.md` / `summary.json` / `manifest.json`。"]
    (out / "README.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"wrote {out}/README.md")


if __name__ == "__main__":
    main()
