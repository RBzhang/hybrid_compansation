# 工程文件说明

本文件说明仓库中每个应纳入版本管理的文件或目录的用途。大数据、memmap、
checkpoint 和训练过程日志不进入 Git；它们的来源和生成方法记录在
`docs/PROJECT_SUMMARY.md` 和根目录 `README.md` 中。

## 核心 Python 文件

| 文件 | 用途 |
|---|---|
| `data.py` | 读取 metadata，加载当前帧、clean target 和前后 Key，支持 `key_source=clean`、`non_key_only`、memmap 和统一裁剪 |
| `nafnet.py` | 灰度轻量 NAFNet 去噪 baseline，纯 No-Key 输入 |
| `models.py` | 定义 NAFNet、B0/B1/B2/B4、ReferenceWarpNet 等模型及 `build_model` 工厂 |
| `losses.py` | Charbonnier、gradient、multiscale、SSIM/MS-SSIM 相关损失和指标 |
| `train.py` | 正式训练入口，支持验证、最佳 checkpoint 保存和 `--resume` 续训 |
| `evaluate.py` | 标准测试入口，输出 No-Key/Key 分组的 PSNR、SSIM、MS-SSIM、MAE 和输入增益 |
| `paired_significance.py` | 对同一测试帧配对比较 N0 与 Warp，计算逐帧差异、胜率和 bootstrap 置信区间 |
| `evaluate_key_pixel_robustness.py` | 推理时向 Key 注入稀疏像素错误，评估参考分支鲁棒性 |
| `generate_visual_examples.py` | 生成原始帧、No-Key 恢复、Clean-Key 恢复和局部细节放大图 |
| `build_array_cache.py` | 将图像转换为 NumPy memmap，减少训练期间的文件解码开销 |
| `build_restored_cache.py` | 两遍推理的第一遍：用已训好的单帧模型（warp 或 NAFNet）预生成全量修复邻居缓存 `restored.npy`（Key 帧保持 clean 原图） |
| `validate_manifest.py` | 检查 manifest 文件、路径、序列划分、Key 索引一致性，以及尾部 Key 泄漏 |
| `analyze_condition_reference.py` | 分析不同退化条件的输入质量和 clean Key 时序可匹配性（旧版，使用旧 manifest） |
| `analyze_reference_gain.py` | Key 参考天花板、按参考质量/运动量/未来 Key 是否存在的分桶收益分析 |
| `compare_eval_dumps.py` | 对比两份 per-sample 评测结果，量化协议变化（manifest 修正、裁剪、指标）的影响 |
| `summarize_eval_matrix.py` | 把批量评测输出聚合成条件×模型对比表 |
| `run_eval_matrix.ps1` | 在修正 manifest 上批量评测全部主结果 checkpoint（128 裁剪 + 全帧） |
| `run_seed_variance.ps1` | 补跑随机种子方差（两阶段 10k→20k 协议，可断点续跑） |
| `run_gop_fix_training.ps1` | GOP=5/10/20 在修正 manifest 上重训 Warp（10k 步、全量验证）+ 逐 GOP 的 N0/Warp 全帧评测 + 配对检验 + 汇总，可断点续跑 |
| `summarize_gop_fix.py` | 把逐 GOP 的评测与配对 JSON 聚合成 `runs/gop_fix_comparison_neg70.{json,md}` |
| `dryrun_memory.py` | 在不进入正式训练的情况下做显存和 forward/backward 检查 |
| `window_data.py` / `window_models.py` / `window_models_v2.py` / `train_window.py` / `evaluate_window.py` | 多帧窗口原型（5 帧滑窗 + 共享 flow 对齐 + 逐像素置信门控；v2 增加修复邻居、可标定证据门控与 1/2 尺度融合）的数据、模型、训练与全帧评测 |
| `warped_data.py` / `window_models_v3.py` | window v3：读取预对齐参考缓存 + 单帧修复先验的数据集，以及 1/4+1/2+1/1 融合、光度置信门控的模型 |
| `build_warped_reference_cache.py` | 用"修复目标 → 参考"的 Farneback 光流为全部 27,000 帧预生成对齐后的参考（uint8 memmap，约 8.7 GiB） |
| `diagnose_window_headroom.py` / `diagnose_v3_ablation.py` | 参考分支 headroom 诊断（normal/perfect_adj/self/prewarped…）与 v3 输入消融（full/refs_off/prior_off/both_off） |
| `flow_models.py` / `train_flow.py` | 小型 coarse-to-fine 光流网络与"干净光度监督"训练脚本（v3 的可选对齐方案；实测与 Farneback 等价，见 v3 文档 §5.9） |
| `run_window_conditions.ps1` / `summarize_window_results.py` | 多条件批处理与结果汇总 |
| `run_mild_conditions.ps1` | −50 / −40 dB 全流水线：N0 → NAFNet → 修复缓存 → window v2 → 全帧评测（预算对齐，可断点续跑） |
| `run_v3_conditions.ps1` | 其余条件的 window v3 全流水线：恢复缓存 → 预对齐参考缓存 → 训练 → 全帧评测（可断点续跑） |
| `experiment_reference_density.py` | 固定 checkpoint 只换参考帧，测参考密度/质量的收益上限 |
| `experiment_ensemble_tta.py` | 双 seed 集成与水平翻转 TTA 的免费增益 |
| `experiment_sharpening.py` | 输出锐化强度扫描（过平滑是否可后处理补救） |
| `analyze_damage_structure.py` | 损伤空间结构分析（均匀噪声 vs 局部成片损坏），判断参考帧的可利用空间 |
| `experiment_ensemble_window.py` | 多帧窗口模型与单帧去噪器的跨架构集成 |
| `experiment_quality_routing.py` | 按估计观测质量在 NAFNet 与 `window` v2 之间路由：读已有逐帧 dump + val 校准的无参考噪声估计，无需训练或推理 |
| `analyze_temporal_headroom.py` | Clean 帧时序参考质量曲线与经典平滑基线 |
| `evaluate_fidelity_report.py` | 逐帧测量修复帧与原始帧的保真度差距（PSNR/RMSE/SSIM/MS-SSIM/梯度/高频/残差分解）并按三套口径判定可接受性 |
| `plot_fidelity_report.py` | 生成保真度报告的三张图 |
| `selftest.py` | 快速自检：裁剪/全帧、SSIM 与 MS-SSIM 数值性质、模型前向形状、manifest 泄漏与 Key 网格、数据集样本形状 |
| `audit_final_results.py` | 从 run JSON 重建最终真值，校验四份文档的最终表（PSNR/SSIM/Tier A/B/C）、正文 headline、配对与鲁棒性产物；`--write-acceptance` 可刷新 `runs/acceptance_v3_final.json` |
| `paired_from_samples.py` | 纯 CPU 的配对 bootstrap：join 两份逐帧 dump，输出 ΔPSNR/ΔSSIM 的 CI 与胜率（MAE 会先统一到 0–255 尺度） |
| `evaluate_v3_robustness.py` | 最终权重的序列级/部分参考错配矩阵（clean、key-wrong、neighbour-shift、sequence-wrong…） |
| `evaluate_ensemble.py` | 平均两个 v3 checkpoint 的输出并评测（双 seed 集成） |

## 真实模拟接收数据（receivedImage）适配（2026-12-03）

| 文件 | 用途 |
|---|---|
| `analog_data.py` | 实测模拟数据的 No-Key 数据集：270 场景 × 100 帧 × 320×240、5 档像素速率、GOP 边界 clean Key、预对齐参考缓存 |
| `analog_models.py` | `AnalogNAFNet`（速率/版式条件化的单帧先验）与 `AnalogWindowV3`（源类型感知门控 + 三级对齐/融合） |
| `analog_key_augment.py` | Key 退化算子（噪声/量化/块丢失/平移/旋转/遮挡）：训练增强与评测扫描共用同一套实现 |
| `build_analog_cache.py` | GT/接收 BMP → uint8 memmap（约 12.4 GB） |
| `build_analog_restored_cache.py` | 全量单帧先验缓存（Key 帧保留 GT） |
| `build_analog_warped_cache.py` | 离线 Farneback 预对齐参考缓存（邻居 + Key） |
| `train_analog.py` | 两阶段训练入口（`--arch nafnet` / `v3`），支持参考 dropout/打乱/错配增强与按速率验证 |
| `evaluate_analog.py` | 全帧分档评测、Tier 通过率、Key 距离分桶与参考消融（`--ref-mode`） |
| `evaluate_analog_key_robustness.py` | Key 退化扫描：测试时对 clean Key 加噪/量化/块丢失/平移/旋转/遮挡，不重训，测恢复质量随 Key 质量的变化（§6.21） |
| `compare_key_robustness.py` | 把多份 Key 退化扫描并排对比，输出相对 clean-Key 基线的逐条件增益（§6.22） |
| `compare_analog_test.py` | 并排对比两份全帧测试结果（PSNR/SSIM/Tier A/B/C，逐速率与五档均值） |
| `test_key_augment.py` | Key 退化算子的自检（噪声 dB 精度、量化级数、块丢失比例、几何变换性质），CPU 可跑 |
| `plot_key_robustness.py` | 把上述扫描结果画成"Key PSNR → 恢复 PSNR"曲线（`docs/figures/key_robustness.png`） |
| `paired_analog.py` | 两份逐帧 dump 的配对 bootstrap |
| `summarize_analog.py` | 汇总 `test_best.json` 为对比表 |
| `run_analog.ps1` | 数据缓存 → 先验训练 → 先验/对齐缓存 → 融合训练 → 评测的一键流水线 |
| `analyze_analog_iq_prior.py` | 逐帧解码 JSON 的 IQ 统计（校准曲线/pilot/时钟/频偏）与恢复增益的相关性分析，判断 IQ 先验是否值得 |
| `build_analog_occlusion_cache.py` | 前后向一致性遮挡掩码（1/4 分辨率 uint8），供门控使用 |
| `train_analog_flow.py` / `eval_analog_flow.py` | 在“restored target → clean Key”上训练小光流网，并对比 Farneback 的 Key 对齐质量 |
| `build_analog_keys_flow.py` | 用学习式流重建 GOP Key 缓存与对应遮挡掩码（`_flow` 后缀，不覆盖 Farneback 缓存） |
| `docs/ANALOG_ADAPTATION.md` | 数据特性、协议设计、网络改动、结果与边界 |
| `xiph_data.py` | **Xiph 采集**（32 个变长场景、5 档速率）的数据集：扁平缓存索引、场景内 GOP Key 与邻居、与 REDS 版相同的样本格式（§7.2） |
| `build_xiph_cache.py` | 发送端 PNG + 接收端 BMP → 扁平 uint8 memmap（每档约 1.33 GB）+ 分层场景划分 `splits.json` |
| `build_xiph_restored_cache.py` | Xiph 两遍推理第一遍：单帧先验全量缓存（teacher-only） |
| `build_xiph_warped_cache.py` | Xiph 预对齐参考缓存（6 路邻居 + GOP 5/10/20 的 Key，Farneback，多进程） |
| `analyze_xiph_dataset.py` / `analyze_xiph_scenes.py` | Xiph 数据核对：逐档接收质量、误差结构、逐场景质量与划分依据 |
| `test_xiph_data.py` | Xiph 数据层自检（划分不相交、Key 网格、邻居不跨场景、样本形状），CPU 可跑 |
| `run_xiph_pipeline.ps1` | Xiph 复验流水线：先验缓存 → 预对齐 → burstk6 训练 → 全帧测试（可断点续跑） |
| `run_xiph_extra_eval.ps1` | Xiph 补测：base 12k 模型评测 + 参考消融（keys-off / neighbors-off / self） |
| `summarize_xiph.py` | 把 Xiph 的输入/先验/融合结果汇总成一张表（`runs/xiph_transfer_summary.json`） |
| `make_xiph_folds.py` | Xiph 场景级 8 折划分（每折 26/2/4 场景，test 互不重叠），写入 `xiph_folds.json` |
| `run_xiph_fold.ps1` | 单折全流程：该折先验 → 缓存 → GOP=10/GOP=5 两套 burstk6 → 评测 → 清理缓存 |
| `run_xiph_cv.ps1` | 顺序跑 8 折并写 `runs/xiph_cv.log`（可传 `-Folds 0,1` 只跑部分） |
| `summarize_xiph_cv.py` / `analyze_xiph_cv.py` | 8 折均值 ± 标准差（`xiph_cv_summary.json`）与逐场景配对分析（`xiph_cv_paired.json`） |
| `run_xiph_fold_gop20.ps1` | GOP=20 轮的单折：复用该折先验重建缓存、建 GOP 20/10/5 的 Key、训练 burstk6(GOP=20)、三档密度评测 |
| `run_xiph_cv_gop20.ps1` | GOP=20 轮 8 折顺序执行（`runs/xiph_cv_gop20.log`） |
| `summarize_xiph_cv_density.py` / `analyze_xiph_density.py` | 训练密度×测试密度矩阵（`xiph_cv_density_summary.json`）与逐场景配对（`xiph_cv_density_paired.json`） |
| `run_xiph_fold0_fill.ps1` | 补齐 fold 0 缺失的逐帧 dump（重建该折缓存 + 4 次评测，不重训），使配对分析覆盖全部 32 场景 |


## 收尾与复现脚本（2026-12-02）

| 文件 | 用途 |
|---|---|
| `run_v3_ssim_heavy.ps1` | 第二轮 SSIM 微调（w 0.3、4k 步）；已覆盖 0/−10/−20/−50/−60/−70，可断点续跑 |
| `run_v3_mismatch_finetune.ps1` | 把序列级错配增强补到 −40/−50/−60/−70（4k 步） |
| `run_v3_wireless_push.ps1` | wireless 延到 20k、第二 seed（10k+4k）与双模型集成 |
| `run_final_robustness.ps1` | 最终 checkpoint 的错配复测；`-Only '-60dB,-70dB'` 可只跑指定条件 |
| `run_final_paired.ps1` | 最终 checkpoint 对 NAFNet 老师的八条件配对 bootstrap |
| `run_queue_all.ps1` | A/B/C 三阶段总队列（错配 → wireless → SSIM-heavy），可断点续跑 |
| `run_key_deg_training.ps1` | Key 退化感知训练：48k base + 4k SSIM，除 `--key-degrade` 外与 `analog_burstk6_base64_48k{,_ssim}_v1` 完全同配置（§6.22） |
| `run_key_deg_eval.ps1` | 退化增强模型的对照评测：全帧测试 + GOP 10/5 的 Key 退化扫描 + 两张对比表（§6.22） |

## 配置和运行辅助文件

| 文件/目录 | 用途 |
|---|---|
| `configs/` | 早期 B0/B1/B2 配置示例 |
| `monitor_gpu.ps1` | 训练期间记录 GPU 利用率、显存、温度和功耗 |
| `gpu_summary.json` | 当前环境、吞吐、GPU 运行和主要 checkpoint 摘要 |
| `runs/*.json` | 测试指标、配对显著性、GOP 对比、跨条件迁移和像素鲁棒性结果 |
| `runs/*/config.json` | 每次训练的完整命令参数和数据协议 |
| `runs/audit_protocol_fix/` | 旧/新 manifest 的 A/B 评测与逐帧影响 |
| `runs/reaudit_2026_11_25/` | 修正 manifest 上的全部重评结果（128 裁剪、全帧、GOP、分析） |
| `runs/seed_variance_2026_11_25/` | 随机种子方差的训练输出 |
| `runs/fidelity_2026_11_25/` | 保真度评测：`runs.json` 运行清单、`fidelity_full_frame.json` 结果、`samples_full/` 逐帧指标 |
| `data/gop_metadata/gop5`, `gop20` | GOP=5/20 的**旧** metadata 视图（保留用于复现） |
| `data/gop_metadata/gop5_fix`, `gop20_fix` | GOP=5/20 的修正 metadata 视图 |
| `data/metaiot_received_dataset/metadata` | 当前默认（修正后）manifest |
| `data/metaiot_received_dataset/metadata_legacy` | 旧 manifest，用于复现 2026-11-07～11-09 的数字 |

## 文档

| 文件 | 用途 |
|---|---|
| `README.md` | 快速开始、训练命令、测试命令和当前实验结果 |
| `docs/PROJECT_LAYOUT.md` | 工程统一目录树、数据复制校验和 Git 边界 |
| `docs/PROJECT_SUMMARY.md` | 当前阶段完整研究总结，包括背景、网络、数据、实验和结论 |
| `docs/NETWORK_AND_RESULTS_SUMMARY.md` | **网络搭建、训练协议、结果与结论的总汇总（汇报/写作入口）** |
| `docs/PROTOCOL_FIX_2026-11-25.md` | 尾部 Key 泄漏的修正、量化影响与旧数字复现方式 |
| `docs/KEY_CEILING_AND_FULL_FRAME_2026-11-25.md` | Key 参考天花板、分桶收益、全帧评估与标准 MS-SSIM |
| `docs/SEED_VARIANCE_2026-11-25.md` | −70 dB 的随机种子方差结果与待跑的 −60 dB 种子说明 |
| `docs/WINDOW_PROTOTYPE_2026-11-25.md` | 多帧窗口原型 v1 的实现、−70/−60 dB 实测、失败原因与下一步 |
| `docs/WINDOW_PROTOTYPE_V2_2026-11-26.md` | 多帧原型 v2：修复邻居 + 可标定门控 + 1/2 融合，−70 dB 结果与门控行为证据 |
| `docs/QUALITY_ROUTING_2026-11-27.md` | 质量路由实测：5 条件 +0.49 dB vs NAFNet、等价逐条件最优、阈值扫描与无参考估计器诊断 |
| `docs/GOP_RETRAIN_2026-11-27.md` | GOP=5/10/20 在修正 manifest 上的干净重训：+1.675/+0.969/+0.203 dB、与旧混合口径的 A/B |
| `docs/WINDOW_V3_PREALIGNED_2026-11-28.md` | window v3：预对齐参考 + 全分辨率融合，wireless/−50/−40/0 dB 的 +1.3～+1.8 dB 增益与 Tier C/Tier B 提升 |
| `docs/HEADROOM_2026-11-25.md` | 可提升空间实测：参考密度上限、集成/TTA、SSIM 损失、可达性判定与路线图 |
| `docs/FIDELITY_REPORT_2026-11-25.md` | 修复帧 vs 原始帧的保真度差距、三套验收口径与判定结论 |
| `docs/NAFNET_BASELINE.md` | NAFNet baseline 的结构、训练配置、测试结果和与 N0/Warp 的公平比较 |
| `docs/CLEANUP_2026-12-06.md` | 存储清理记录：已放弃路线的中间缓存/权重删除清单、保留项、校验结果与重建方法 |
| `docs/FILE_GUIDE.md` | 本文件，解释仓库内文件职责和 Git 边界 |
| `docs/figures/` | 论文/报告可直接引用的定性恢复示例、网络结构图及生成说明 |

## 不进入 Git 的内容

以下内容保留在本地运行环境，但通过 `.gitignore` 排除：

```text
data/                      # 全部数据缓存（analog_cache / analog_restored / analog_warped，约 137 GB）
runs/**/*.pt               # 模型 checkpoint
runs/**/metrics.jsonl      # 高频训练日志
runs/**/*.samples.jsonl    # 逐帧指标 dump
array_cache_*/
__pycache__/
.sandbox_acl_recovery/     # 本机沙箱权限修复记录（2026-12-06）
```

数据根目录（2026-12-06 起）：

```text
data/analog_cache        # ✓ 存在，11.6 GB（REDS 采集）
data/analog_restored     # ✓ 存在，9.7 GB
data/analog_warped       # ✓ 存在，115.9 GB
data/xiph_cache          # ✓ 存在，约 8 GB（Xiph 采集，§7）
data/xiph_restored       # ✓ 存在，约 6.6 GB
data/xiph_warped         # ✓ 存在，约 53 GB
data/metaiot_received_dataset   # ✗ 已不存在（旧线，仅代码与结论保留）
```

Git 仓库只保存代码、配置、实验摘要和可复现的 metadata 说明，不保存原始数据
或模型二进制文件。旧线的数据完整性校验（243,006 个文件、13,738,646,892 字节、
216,000 条 manifest、缺失 0）见 `docs/PROJECT_SUMMARY.md` §2。

## 文档状态（2026-12-06）

| 文档 | 口径 |
|---|---|
| `docs/ANALOG_ADAPTATION.md` | **当前主线权威文档**（模拟数据 + burstk6） |
| `docs/CLEANUP_2026-12-06.md` | 当前磁盘内容、删除清单与重建方法 |
| `docs/PROJECT_LAYOUT.md` | 当前目录布局 |
| `docs/PROJECT_SUMMARY.md`、`docs/NETWORK_AND_RESULTS_SUMMARY.md` | 旧线（MetaIoT/window v3）研究总结，保留作历史 |
| 2026-11-25～11-28 的各专题文档 | 旧线专题归档，命令中的旧数据路径已不可用 |

所有文档中的 Python 解释器路径已于 2026-12-06 统一为当前环境：

```text
C:\Users\ZY\.conda\envs\kun\python.exe
```
