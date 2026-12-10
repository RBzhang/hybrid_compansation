# 七档受控衰减论文图表（2026-12-10）

按 [docs/PAPER_FIGURE_EXPERIMENT_PLAN.md](../../docs/PAPER_FIGURE_EXPERIMENT_PLAN.md) 执行。
范围仅限 320×180 的七档受控有线衰减（0、−10、−20、−40、−50、−60、−70 dB），
**不展示 wireless**；不重训、不改 condition 映射/归一化；沿用最终 PRAF-S 权重
`runs/window_v3_mixed_distill_nofilm_heavy_275k/best.pt` 与各条件专用模型、匹配先验。

- 计划基线：`b56d58c`（七档 CSV 的 `source_commit` 也是它）
- 执行代码提交：`0c87014`（`paper_figures_wired7.py`）；各任务 manifest 里记录的是该提交
- 生成环境：Windows 11 / Python 3.12.13 / numpy 2.4.4 / matplotlib 3.11.1 /
  torch 2.11.0+cu128 / RTX 5070 Ti Laptop
- 固定 seed：`20261210`；bootstrap：5,000 次

## 任务状态

| ID | 任务 | 类型 | 状态 | 目录 |
|---|---|---|---|---|
| W1 | 七档 PSNR、配对增益、Q25 三联图 | 现有数据聚合 | 完成 | `w1_psnr_gain_q25/` |
| W2 | −50 dB 中位定性样本 | 已有权重推理（3 帧） | 完成 | `w2_qualitative_neg50/` |
| W3 | 场景级配对 CI 与收益 ECDF | dump 分析 | 完成 | `w3_scene_ci/` |
| W4 | 七档参考错配与 Q25 失败 | 现有诊断聚合 | 完成 | `w4_mismatch/` |
| W5 | 在线估流/缓存阶段耗时 | 固定权重 profiling | 完成（60 帧/条件的指示性测量） | `w5_timing/` |

每个目录都有 `data.csv`、`summary.json`、`PDF`、`PNG`、`manifest.json` 和 `command.txt`
（W1/W3/W4/W5 的图表是矢量 PDF；W2 是照片面板，PDF 只作容器）。
W2 另有 `make_final_figures.py` 的三张原始面板与 `neg50dB_manifest.json`。

## W1：绝对 PSNR、配对增益与 Q25

7 档 × 2,430 帧 = 17,010 帧。来源为各条件最终专用模型的 `test_best.json`/逐帧 dump、
最终共享模型 `test_<condition>.json`/dump、匹配 NAFNet 的逐帧 dump，以及
`runs/paired_final_single_vs_nafnet/*.json` 的帧级配对 bootstrap。

| 衰减 (dB) | Raw | SFP | Specialist | PRAF-S | 配对增益 (dB) | 95% CI | SSIM | Q25 |
|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | 23.007 | 31.895 | 33.399 | 33.425 | 1.530 | [1.501, 1.559] | 0.960 | 98.0% |
| −10 | 23.043 | 31.829 | 33.270 | 33.322 | 1.494 | [1.463, 1.525] | 0.957 | 97.0% |
| −20 | 23.301 | 31.868 | 33.390 | 33.179 | 1.311 | [1.283, 1.340] | 0.956 | 97.2% |
| −40 | 23.235 | 31.532 | 33.021 | 32.892 | 1.360 | [1.330, 1.391] | 0.953 | 97.3% |
| −50 | 22.984 | 29.845 | 31.793 | 31.653 | 1.808 | [1.772, 1.844] | 0.937 | 94.9% |
| −60 | 20.056 | 27.213 | 29.635 | 29.525 | 2.312 | [2.263, 2.359] | 0.895 | 53.3% |
| −70 | 14.923 | 23.132 | 25.514 | 25.470 | 2.338 | [2.262, 2.418] | 0.786 | 6.9% |

七档等权均值：Specialist **31.432**、PRAF-S **31.352**、配对增益 **1.736 dB**、
SSIM **0.921**、Q25 **77.8%**。与计划引用的数值完全一致。

![W1](w1_psnr_gain_q25/fig_w1.png)

## W2：−50 dB 中位/高分位/低分位定性样本

选样规则在看图前固定：PRAF-S 相对 SFP 的逐帧 ΔPSNR 排序，中位（q=0.50）、
高分位（q=0.95）、低分位（q=0.02）；放大区域固定为 PRAF-S 误差最大像素的 64 px
裁剪（5× 最近邻）。没有换样本、没有挑图。

| 选样 | 序列/帧 | ΔPSNR | ΔSSIM |
|---|---|---:|---:|
| median (0.50) | 269 / 84 | +1.690 | +0.0356 |
| high (0.95) | 249 / 44 | +3.476 | +0.0460 |
| low (0.02) | 260 / 41 | +0.026 | −0.0143 |

low 档几乎与单帧先验持平（SSIM 还略低），这是真实分布，不应隐藏。中位样本的
放大区落在暗部，视觉冲击不强，但规则是预先固定的，未据此重选。
列顺序为 input / single-frame (SFP) / PRAF-S / clean，下排为同一 ROI 放大。

按计划保留已有的 0 dB 中位与 −60 dB 高/低样本，与新的 −50 dB 中位组成四组
（2×2，不展示 wireless）：

| 组 | 序列/帧 | ΔPSNR |
|---|---|---:|
| 0 dB median（原有） | 268 / 54 | +1.44 |
| −50 dB median（新增） | 269 / 84 | +1.69 |
| −60 dB high（原有） | 249 / 42 | +4.69 |
| −60 dB low（原有） | 259 / 63 | +0.00 |

![W2 four groups](w2_qualitative_neg50/fig_w2_four_groups.png)

![W2 median](w2_qualitative_neg50/neg50dB_median.png)

## W3：场景级 CI 与收益分布

每档 27 个测试场景、2,430 帧，三份 dump 的 `(sequence_id, frame)` 完全一致（无重复、
无缺失）。帧级 CI 来自原 `runs/paired_final_single_vs_nafnet`；场景级 CI 为 27 场景
cluster bootstrap；七档联合区间对 27 个共同场景做联合重采样、按条件等权。

| 衰减 (dB) | 帧级 ΔPSNR [95% CI] | 场景级 95% CI | 帧胜率 |
|---:|---|---|---:|
| 0 | 1.530 [1.501, 1.559] | [1.359, 1.717] | 98.7% |
| −10 | 1.494 [1.463, 1.525] | [1.315, 1.689] | 97.7% |
| −20 | 1.311 [1.283, 1.340] | [1.150, 1.487] | 98.6% |
| −40 | 1.360 [1.330, 1.391] | [1.189, 1.549] | 97.5% |
| −50 | 1.808 [1.772, 1.844] | [1.611, 2.027] | 98.1% |
| −60 | 2.312 [2.263, 2.359] | [2.041, 2.619] | 98.0% |
| −70 | 2.338 [2.262, 2.418] | [1.956, 2.782] | 92.0% |

七档联合等权：**1.736 dB**，场景 cluster 95% CI **[1.522, 1.973]**（不是各档 CI 端点的平均）。

![W3](w3_scene_ci/fig_w3.png)

## W4：参考错配与 Q25

来源为 `runs/diagnostics/v3_robustness_final_nofilm_*.json`（最终 PRAF-S 权重）。
单 Key 空间平移损失 **0.087–0.222 dB**；整组参考来自另一序列损失
**1.048–1.887 dB**；−60 dB 的 Q25 从 **53.3% 降到 10.0%**。与计划一致。

| 衰减 (dB) | 单 Key 平移 ΔPSNR | 整组错配 ΔPSNR | Q25 clean → 错配 |
|---:|---:|---:|---:|
| 0 | −0.200 | −1.271 | 98.0 → 98.0% |
| −10 | −0.190 | −1.262 | 97.0 → 96.9% |
| −20 | −0.170 | −1.117 | 97.2 → 97.0% |
| −40 | −0.177 | −1.180 | 97.3 → 96.5% |
| −50 | −0.184 | −1.434 | 94.9 → 79.5% |
| −60 | −0.222 | −1.887 | 53.3 → 10.0% |
| −70 | −0.087 | −1.048 | 6.9 → 2.0% |

诊断 `clean` 与正式七档表来自两次独立推理，最大差 0.004 dB（−60），
已在 `summary.json` 的 `diagnostic_vs_formal_clean` 中逐档记录，两者不可混用。
专用模型只报告已核验的 0/−40/−60 独立对照，不做七档外推。

![W4](w4_mismatch/fig_w4.png)

## W5：在线对齐的阶段耗时（指示性）

同一设备、batch=1、GPU stage 用 fp16 autocast；Farneback 在 CPU。
每条件 60 帧，丢弃前 10 帧预热；p50/p95 为 wall-clock。

| 衰减 (dB) | SFP (ms) | 6×flow (ms) | fusion (ms) | total p50 | total p95 |
|---:|---:|---:|---:|---:|---:|
| 0 | 22.0 | 69.4 | 22.5 | **114.3** | 124.3 |
| −60 | 22.3 | 71.5 | 23.2 | **116.9** | 333.5 |

峰值显存约 135 MiB（两个模型 + batch=1 激活）；restored 缓存 1.45 GiB/条件，
warped 缓存 8.69 GiB/条件。p50 在多次运行中稳定在 114–125 ms；p95 对后台负载很敏感
（−60 本轮出现一次约 250 ms 的 Farneback 长尾，前几轮为 132–147 ms），所以只应把
p50 当作稳定指标、p95 当作负载相关的上界。`runs/diagnostics/online_*.json` 只有
PSNR/SSIM、没有耗时，因此本任务是直接计时，不是对旧 JSON 的重排。
**这是 60 帧子集，不是 2,430 帧基准**，也不能外推为 wireless 实时性。

![W5](w5_timing/fig_w5.png)

## 外部交叉校验

计划要求"以主仓库七档 CSV 交叉校验"。已从 `RBzhang/Hybrid_video`
（commit `6dfceb4`）取得 `window_v3_wired7_{shared,summary,specialist}.csv` 与
`Wired7_Paper_Results.md`，存于 `external/`（只读，见 `external/SOURCE.json`）。

- 逐档最大绝对差 **0.0004**（4 位小数舍入范围内）；
- 汇总最大差：PSNR/增益/SSIM ≤ 3×10⁻⁵，Q25 ≤ 0.0015 个百分点；
- 结论：本地重算与论文仓库七档 CSV **一致**。

## 复现

```powershell
$py = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'
& $py .\paper_figures_wired7.py --task all
# 或单任务：--task w1 / w3 / w4（CPU）；w2 / w5（GPU）
```

`--task all` 依次执行 W1 → W3 → W4 → W2 → W5；W1/W3/W4 是纯 CPU 聚合，
W2 只对 3 帧做推理，W5 是 2×60 帧 profiling。所有统计使用固定 seed，重复运行数值一致
（W5 的绝对耗时会有正常波动）。

## 固定信息

- 计划：`docs/PAPER_FIGURE_EXPERIMENT_PLAN.md`
- 基线提交：`b56d58c`；代码提交：`0c87014`
- PRAF-S checkpoint SHA256：`ff571dda64fa9e4cc5f24d77a76a785b9f564aa550c142b2f4066b7676b9e34d`
- 全部 15 个使用的 checkpoint 哈希：`checkpoint_sha256.json`
- 帧身份哈希、condition 映射、缓存路径、ROI、统计类型：各任务 `manifest.json`
- 原始八条件结果未被覆盖；本目录只新增七档产物

## 边界与未做

- W5 是 60 帧/条件的指示性 profiling，未做 2,430 帧全量基准，也未做真实无线时延。
- 没有重训、没有重新选权重、没有改 condition ID/归一化。
- 没有展示 wireless；八条件结果仅作为历史归档。
- "通知主仓库按固定提交同步"是跨仓库动作，本次未执行；提交哈希已在上面给出。
