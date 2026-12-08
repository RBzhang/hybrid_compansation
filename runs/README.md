# 运行结果目录说明

本目录保存轻量级的实验配置和结果摘要。模型二进制 `*.pt` 与高频训练日志
`metrics.jsonl` 被 `.gitignore` 排除。

> **2026-12-06 状态**：当前主线是 `receivedImage` 模拟数据（`analog_*` 目录与
> `key_robustness_*`/`analog_ensemble_*` JSON）；下面第 1 节的命名规则属于旧
> MetaIoT 线，保留作历史。当前磁盘保留清单见 `docs/CLEANUP_2026-12-06.md` §3。

## 当前主线（analog）命名规则

```text
analog_nafnet_<tag>_v1              # 模拟数据单帧先验/老师（24k_fft 为主老师）
analog_nafnet_vanilla_v1            # vanilla NAFNet 单帧对照
analog_b0_v1                        # B0 式金字塔单帧对照
analog_v3_<tag>_v1                  # 门控融合 v3（已放弃，仅留指标）
analog_burstk_gop<G>_v1             # 多帧早融合（4 邻居）
analog_burstk6_<base><tag>_v1       # 6 邻居主模型（base64_48k：6.59 M + 48k + EMA）
analog_burstk6_base64_48k_seed2024_ssim_v1  # 同配置第二 seed（集成分支）
analog_burstk10_gop10_v1            # 10 邻居对照（+0.05 dB，已否定）
analog_twostage_gop10_v1            # 两段式精修（±0.00 dB，已否定）
```

关键汇总 JSON：

```text
runs/key_robustness_gop{5,10}.json          # Key 退化扫描，原始 2026-12-06 版（§6.21）
runs/key_robustness_gop{5,10}_base.json     # 同一扫描的 clean-Key 基线（固定种子，§6.22）
runs/key_robustness_gop{5,10}_deg.json      # Key 退化感知模型（固定种子，§6.22）
runs/key_robustness_gop{5,10}_compare.json  # 上面两者的并排对比
runs/analog_burstk6_deg_compare.json        # 退化感知 vs 基线 的全帧测试对比
runs/xiph_transfer_summary.json             # Xiph 单 split：输入/先验/融合三行表（§7.3）
runs/xiph_cv_summary.json                   # Xiph 8 折 CV 均值±sd（§7.4）
runs/xiph_cv_paired.json                    # Xiph 逐场景配对分析（§7.4）
runs/xiph_cv_density_summary.json           # 训练密度×测试密度矩阵（GOP=20 轮，§7.5）
runs/xiph_cv_density_paired.json            # 密度消融的逐场景配对（§7.5）
runs/xiph_cv_fold*/test_gop*.json           # 每折的 GOP=20/10/5 评测
runs/xiph_burstk6_v1-ssim/ablation_*.json   # Xiph 参考消融（§7.3）
runs/analog_ensemble_seeds_gop{5,10}.json   # 双 seed 同配置集成
runs/analog_ensemble4_gop{5,10}.json        # 容量异构集成（负结果）
```

## 历史主线（MetaIoT）命名规则

```text
n0_<condition>_nonkey_v<version>       # 单帧 No-Key 基线
nafnet_<condition>_v<version>          # NAFNet 单帧去噪基线
warp_<condition>_cleankey_v<version>  # Clean-Key ReferenceWarpNet
warp_gop<G>_<condition>_v<version>     # 指定 GOP 的 Warp
window_<condition>_v<version>          # 多帧窗口原型 v1/v2（历史，已被 v3 取代）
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
| `key_pixel_robustness_*.json` | Key 像素错误比例下的推理鲁棒性（旧线） |
| `key_robustness_gop{5,10}.json` | Key 退化扫描：噪声/量化/块丢失/平移/旋转/遮挡下的恢复 PSNR 与 Key PSNR（当前主线，`evaluate_analog_key_robustness.py` 生成） |
| `key_robustness_gop{5,10}_{base,deg}.json` | 同一扫描的 clean-Key 基线 / 退化感知模型（固定种子、可配对，§6.22） |
| `analog_burstk6_deg_compare.json` | 退化感知 vs 基线（clean Key）的全帧测试对比 |
| `condition_reference_analysis_test.json` | 各损伤条件和参考帧时序难度分析（旧版，使用旧 manifest；新版见 `reaudit_2026_11_25/analysis/key_ceiling_all_conditions.json`） |
| `gpu_summary.json` | 运行吞吐和 GPU 资源摘要（吞吐数字来自旧日志公式，`reaudit` 之后以 `metrics.jsonl` 的 `sec_per_step` 为准） |

`best.pt`、`last.pt` 和 `metrics.jsonl` 仍保留在本地运行目录中，便于继续训练
和复现实验，但不进入 Git。
