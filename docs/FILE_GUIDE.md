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
| `validate_manifest.py` | 检查 manifest 文件、路径、序列划分和 Key 索引一致性 |
| `analyze_condition_reference.py` | 分析不同退化条件的输入质量和 clean Key 时序可匹配性 |
| `dryrun_memory.py` | 在不进入正式训练的情况下做显存和 forward/backward 检查 |

## 配置和运行辅助文件

| 文件/目录 | 用途 |
|---|---|
| `configs/` | 早期 B0/B1/B2 配置示例 |
| `monitor_gpu.ps1` | 训练期间记录 GPU 利用率、显存、温度和功耗 |
| `gpu_summary.json` | 当前环境、吞吐、GPU 运行和主要 checkpoint 摘要 |
| `runs/*.json` | 测试指标、配对显著性、GOP 对比、跨条件迁移和像素鲁棒性结果 |
| `runs/*/config.json` | 每次训练的完整命令参数和数据协议 |
| `data/gop_metadata/gop5` | GOP=5 的 metadata 视图；图像来自工程内的 `data/metaiot_received_dataset` |
| `data/gop_metadata/gop20` | GOP=20 的 metadata 视图；图像来自工程内的 `data/metaiot_received_dataset` |

## 文档

| 文件 | 用途 |
|---|---|
| `README.md` | 快速开始、训练命令、测试命令和当前实验结果 |
| `docs/PROJECT_LAYOUT.md` | 工程统一目录树、数据复制校验和 Git 边界 |
| `docs/PROJECT_SUMMARY.md` | 当前阶段完整研究总结，包括背景、网络、数据、实验和结论 |
| `docs/NAFNET_BASELINE.md` | NAFNet baseline 的结构、训练配置、测试结果和与 N0/Warp 的公平比较 |
| `docs/FILE_GUIDE.md` | 本文件，解释仓库内文件职责和 Git 边界 |
| `docs/figures/` | 论文/报告可直接引用的定性恢复示例、网络结构图及生成说明 |

## 不进入 Git 的内容

以下内容保留在本地运行环境，但通过 `.gitignore` 排除：

```text
data/array_cache_*/              # 数 GB 级 NumPy memmap
data/gop_metadata/**/metadata/*.jsonl
runs/**/*.pt                # 模型 checkpoint
runs/**/metrics.jsonl       # 高频训练日志
__pycache__/
```

数据根目录默认位于：

```text
data/metaiot_received_dataset
```

Git 仓库只保存代码、配置、实验摘要和可复现的 metadata 说明，不保存原始数据
或模型二进制文件。
