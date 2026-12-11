# 七档完整条件场景收益图（2026-12-11）

按 [docs/WIRED7_FULL_CONDITION_FIGURES_20261211.md](../../docs/WIRED7_FULL_CONDITION_FIGURES_20261211.md)
修订。上一版 W6 场景收益图只画了 0/50/60/70 dB 四个代表条件；本目录把
**箱线/散点/均值 CI、rho、ECDF 全部扩展到七档**，相关性分面仍保留四个代表条件并标注
“selected”。只重绘和审计，不重训、不重新推理、不改原始数值或 condition 映射，不含 wireless。

- 基线：`9aaaa94`；数据：`runs/paper_figures_wired7_revision_20261210/w3r_scene_stats/`
- 脚本：`paper_figures_wired7_full_w6.py`（复用 `paper_figures_wired7_final.plot_w6`）
- 数据源哈希：`0b2e0d3bdb17e13f3ef46abeaa67d4a2f7e3e82bd00704260122597c852bfeda`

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

- 条件集合 == `['0dB', '-10dB', '-20dB', '-40dB', '-50dB', '-60dB', '-70dB']`；每档 27 个唯一 sequence_id，七档场景 ID 集合相同；
  共 **189** 条，全部有限且 **189/189 为正**。
- 场景均值范围 **0.7093–5.7309 dB**；
  七档联合 **1.736014 dB**（参考 1.736020，差 5.7e-06）。
- 箱线不重复画离群点；所有 189 个真实散点均显示；xlim 为 -4..74，首尾箱线、jitter
  与误差棒不裁切；30 dB 无数据点。
- 每个 PDF 都有 300 dpi PNG；`audit.json` 记录像素尺寸与 PDF 字节数。
- W1/W3/W4 主图已覆盖七档，本轮未改；W5 仅 0/60 dB 诊断，不补齐未执行实验。

## 文件

`scene_points.csv`（189 行，含 A）、`per_condition.csv`（7 行，含 A/均值/CI/rho）、
`figure_index.csv`、`audit.json`、`manifest.json`、`source_data/`、四组 PDF+PNG。

## 复现

```powershell
$py = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'
& $py .\paper_figures_wired7_full_w6.py
```

纯 CPU，不加载模型。
