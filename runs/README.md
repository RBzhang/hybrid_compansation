# 运行结果目录说明

本目录保存轻量级的实验配置和结果摘要。模型二进制 `*.pt` 与高频训练日志
`metrics.jsonl` 被 `.gitignore` 排除。

## 命名规则

```text
n0_<condition>_nonkey_v<version>       # 单帧 No-Key 基线
nafnet_<condition>_v<version>          # NAFNet 单帧去噪基线
warp_<condition>_cleankey_v<version>  # Clean-Key ReferenceWarpNet
warp_gop<G>_<condition>_v<version>     # 指定 GOP 的 Warp
window_<condition>_v<version>          # 多帧窗口原型（v2 为当前主模型）
window_<condition>_w<N>                # 窗口大小消融（w2 = t±1、w6 = t±2 邻居）
warp_gop<G>fix_neg70_v1                # 在 GOP=G 的修正 manifest 上重训的 Warp（干净口径）
n0_neg70_gop<G>fix                     # 同一 N0 checkpoint 在 GOP=G 的 No-Key 子集上的评测
window_v3_<cond>_v<version>            # window v3（预对齐参考 + 单帧先验）
window_v3_<cond>_mismatch_v1           # v3 + 序列级错配增强（4k 续训）
window_v3_<cond>_ssim_heavy_v1         # v3 + 第二轮 SSIM（w=0.3，4k 续训）
window_v3_nafnet_<cond>_ssim_heavy_v1  # NAFNet 先验 + SSIM 两轮的最终模型
window_v3_nafnet_wireless_ssim_20k     # wireless 最终单模型（20k）
window_v3_nafnet_wireless_seed2024_ssim_v1  # wireless 第二 seed（同配方 14k）
window_v3_nafnet_wireless_ensemble     # 20k + 第二 seed 的输出平均
window_v3_<cond>_seed2024_*           # seed 2024 复跑（base / ssim / ssim_heavy / mismatch）
```

## 目录约定

| 目录 | 内容 |
|---|---|
| `audit_protocol_fix/` | 旧/新 manifest 的 A/B 评测、逐帧影响 JSON |
| `reaudit_2026_11_25/` | 修正 manifest 上的全量重评：`crop128/`、`full/`、`gop_fixed/`、`paired/`、`analysis/` |
| `reaudit_2026_11_27/` | 旧 GOP checkpoint 的全帧同口径评测（用于隔离训练/评测协议差异） |
| `seed_variance_2026_11_25/` | 随机种子方差训练输出（`warp_gop10_<cond>_seed<S>_v{1,2}_20k`） |
| `cross_condition_transfer_neg70/` | -70 dB 权重的跨条件/跨 GOP 直接迁移结果 |
| `fidelity_2026_11_25/` | 保真度评测：`runs.json` 运行清单、`fidelity_full_frame.json` 结果、`samples_full/` 逐帧指标 |
| `window_2026_11_25/` | 多帧窗口模型汇总（`summary.json` 给出各条件 best/last 的 PSNR/SSIM/Tier 通过率与相对 N0/Warp 差值） |
| `routing_2026_11_27/` | 质量路由实验：`quality_routing.json`（各策略聚合/逐条件/阈值扫描/val 校准） |
| `ssim_tuning_neg60_v1/` | SSIM 损失微调（已证伪，保留用于复现） |
| `paired_v3_final_vs_teacher/` | 最终权重对 NAFNet 老师的八条件配对 bootstrap（`paired_from_samples.py` 生成，纯 CPU） |
| `diagnostics/v3_robustness_final_*.json` | 最终权重的序列级错配矩阵（clean / key-wrong / neighbour-shift / sequence-wrong…） |
| `diagnostics/*_spatial.json` | 含 `key-spatial-shift`（单个 Key 平移 4 px）的错配矩阵 |
| `diagnostics/temporal_*.json` | 无参考时序一致性（warp error / flicker），由 `evaluate_temporal_consistency.py` 生成 |

`reaudit_2026_11_25/crop128|full/` 下每次评测都有三份文件：

```text
<condition>_<run>.json                 # 聚合指标（含 ms_ssim_std）
<condition>_<run>.samples.jsonl        # 逐帧指标，供分桶/配对分析使用
```

`analysis/` 保存 Key 天花板与分桶结果，`summary_crop128.json` /
`summary_full_frame.json` 是聚合后的条件×模型总表。

## 文件规则

| 文件 | 用途 |
|---|---|
| `config.json` | 训练使用的数据根目录、模型、步数、batch、GOP/Key 协议等 |
| `test_metrics.json` | 测试集平均 PSNR、SSIM、MS-SSIM、MAE 和输入指标 |
| `test_best.json` / `test_last.json` | 全帧测试评测（均值/中位数/P5、Tier A/B/C 通过率与输入指标）；多帧窗口由 `evaluate_window.py` 产生 |
| `*.samples.jsonl` | 逐帧指标，供分桶/配对分析重算（不进 Git，可由 `--per-sample-out` / `--samples-out` 重新生成） |
| `paired_significance_*.json` | 同一帧上的 N0/Warp 配对差异和 bootstrap 区间 |
| `paired_v3_final_vs_teacher/*.json` | 最终权重对 NAFNet 老师的配对差异（`run_final_paired.ps1` 可复跑） |
| `acceptance_v3_final.json` | 八条件的 Tier A/B/C + 下游结构通过率，由 `audit_final_results.py --write-acceptance` 从逐帧 dump 重建 |
| `gop_comparison_neg70.json` | GOP=5/10/20 的统一对比 |
| `key_pixel_robustness_*.json` | Key 像素错误比例下的推理鲁棒性 |
| `condition_reference_analysis_test.json` | 各损伤条件和参考帧时序难度分析（旧版，使用旧 manifest；新版见 `reaudit_2026_11_25/analysis/key_ceiling_all_conditions.json`） |
| `gpu_summary.json` | 运行吞吐和 GPU 资源摘要（吞吐数字来自旧日志公式，`reaudit` 之后以 `metrics.jsonl` 的 `sec_per_step` 为准） |

`best.pt`、`last.pt` 和 `metrics.jsonl` 仍保留在本地运行目录中，便于继续训练
和复现实验，但不进入 Git。
