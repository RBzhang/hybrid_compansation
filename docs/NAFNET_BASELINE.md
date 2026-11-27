# NAFNet 去噪 Baseline

## 目的

本实验增加一个只使用当前退化 No-Key 帧的 NAFNet baseline，用来回答一个
必要的对照问题：ReferenceWarpNet 在 No-Key 帧上的收益，是否只是因为单帧
网络容量更大，还是确实来自 Clean-Key 的时序参考。

NAFNet 不读取 `prev_key`、`next_key` 或 Key 元数据。它和已有 N0 (`b0`)
使用相同的数据划分、损伤条件、No-Key 过滤规则、裁剪方式、损失和测试指标。

> **2026-11-25 复评说明**：本文所有数字基于**旧** manifest。manifest 的尾部
> Key 截断被修正后（见 `docs/PROTOCOL_FIX_2026-11-25.md`），NAFNet 与 N0 的
> 数字**完全不变**（它们不读 Key），Warp 的数字下降：−70 dB Warp v2 由
> 23.802 变为 **23.693 dB**，因此 −70 dB 的 Key 增益由 +1.368 调整为
> **+1.259 dB**。NAFNet 与 N0 基本持平的结论不变。
>
> 另外，全帧（320×180）评估显示 **−60 dB 下 NAFNet（27.213）略高于 Warp v2
> （27.188）**，而 128 裁剪下 Warp 仅高 0.039 dB。因此"Warp 优于这个强单帧
> baseline"只能在 −70 dB 上成立，−60 dB 应表述为"相对 N0 有稳定增益、与 NAFNet
> 相当"。

## 输入与数据协议

- 数据根目录：`data/metaiot_received_dataset`
- 训练条件：`-70dB`
- 训练/验证/测试：沿用 `metadata/train.jsonl`、`val.jsonl`、`test.jsonl`
- `non_key_only=true`，只保留 `is_key=false` 的帧
- 输入：`noisy`，形状 `[B, 1, 128, 128]`，值域 `[0, 1]`
- 监督：对应 clean 帧
- Key 张量在 Dataset 中使用当前 noisy 帧作为占位符，NAFNet forward 明确忽略
- 训练数据使用 `data/array_cache_severe` 中的 `clean.npy` 和 `noisy/-70dB.npy`

## 结构

实现位于 [`nafnet.py`](../nafnet.py)，并通过 [`models.py`](../models.py) 中的
`build_model("nafnet")` 注册。

当前实现保留 NAFNet 的关键结构，但按本地 12 GiB GPU 做轻量化：

- 灰度输入输出：`in_channels=out_channels=1`
- 三个尺度，宽度 `base=32`
- 编码器 block 数：`[2, 2, 4]`
- Middle block 数：`4`
- 解码器 block 数：`[2, 2, 2]`
- `LayerNorm2d`、`SimpleGate`、简化通道注意力
- 每个 NAFBlock 的可学习残差缩放参数 `beta/gamma`
- 2 倍下采样和 PixelShuffle 上采样
- 全局残差输出：`restored = clamp(noisy + ending(features), 0, 1)`

参数量约为 1.67M。batch=4、crop=128 的 forward/backward dry-run 峰值显存
约 1.16 GiB。

## 网络结构示意图

下图采用论文双面板布局：左侧是当时的主模型 ReferenceWarpNet（2026-11-26 起主模型
改为多帧 `window` v2），右侧是只使用
当前 No-Key 帧的 NAFNet baseline。颜色分别表示输入、无损 Key、特征变换、
对齐/NAF blocks、融合和恢复输出；箭头中的多尺度标注对应实际实现中的
`1×/2×/4×` 特征层级。

![ReferenceWarpNet 与 NAFNet 结构示意图](figures/architecture_overview.png)

矢量版本可用于论文排版：

```text
docs/figures/architecture_overview.svg
```

## 训练和测试

训练输出目录：

```text
runs/nafnet_neg70_nonkey_v1
```

关键配置为 `10,000 steps / batch=16 / crop=128 / workers=4 / lr=2e-4`，
使用 `data/array_cache_severe` 和 `--non-key-only`。训练期间 GPU 利用率主要在
85%～97%，显存约 5.5 GiB/12.2 GiB，吞吐约 84～90 images/s。

测试命令：

```powershell
& 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe' `
  '.\evaluate.py' `
  --data-root 'data/metaiot_received_dataset' `
  --checkpoint '.\runs\nafnet_neg70_nonkey_v1\best.pt' `
  --model nafnet `
  --split test `
  --condition=-70dB `
  --crop-size 128 `
  --batch-size 16 `
  --base 32 `
  --workers 4 `
  --cache-size 0 `
  --array-cache-root '.\data/array_cache_severe' `
  --non-key-only `
  --out '.\runs\nafnet_neg70_nonkey_v1\test_metrics_best.json'
```

## 结果

完整测试集包含 2,430 个 `-70dB` No-Key 帧。统一比较见
[`runs/nafnet_neg70_comparison.json`](../runs/nafnet_neg70_comparison.json)。

| 方法 | 输入信息 | PSNR (dB) | SSIM | MS-SSIM | MAE |
|---|---|---:|---:|---:|---:|
| 输入 No-Key | 当前退化帧 | 14.79709 | 0.23231 | 0.55482 | 0.14544 |
| N0 (`b0`) | 当前退化帧 | 22.43403 | 0.65362 | 0.78444 | 0.05572 |
| NAFNet | 当前退化帧 | 22.42499 | 0.65096 | 0.78342 | 0.05515 |
| Warp v2 | 当前退化帧 + 前后 Clean-Key | 23.80209 | 0.72758 | 0.84057 | 0.04460 |

相对 N0，NAFNet 的差异为：

```text
PSNR：    -0.00904 dB
SSIM：    -0.00265
MS-SSIM： -0.00102
MAE：     -0.00057
```

NAFNet 和 N0 的 PSNR、结构相似度几乎持平，说明在当前训练步数和跨序列测试
划分下，单纯增加单帧去噪器的结构容量没有形成稳定收益。Warp v2 相对 NAFNet
仍提升约 1.377 dB PSNR、0.07662 SSIM 和 0.05715 MS-SSIM，支持当前研究中
“关键帧收益来自参考信息，而不是单帧网络变大”的判断。

## 论文中的定位与表述

NAFNet 在本文中作为**强单帧去噪 baseline**，不是本文的主要方法，也不承担
利用 Key 帧的功能。它的作用是控制单帧恢复网络容量：如果 ReferenceWarpNet
相对 NAFNet 仍然有稳定收益，则该收益更可能来自前后 Clean-Key 的时序参考和
对齐，而不是单纯来自更复杂的单帧去噪器。

推荐在论文中使用以下中文表述：

> 为区分单帧恢复能力和关键帧参考信息的作用，本文在相同的 No-Key 训练与测试
> 协议下比较了单帧恢复网络、轻量 NAFNet 去噪网络和 Clean-Key 参考恢复网络。
> 实验结果表明，NAFNet 与单帧基线性能基本持平，说明单纯增加单帧恢复网络的
> 结构复杂度无法解释关键帧辅助模型的收益。在 `-70dB` 测试集上，参考辅助模型
> 相较单帧基线提升 1.368 dB PSNR，同时带来 0.07396 的 SSIM 增益和 0.05613
> 的 MS-SSIM 增益，均方误差下降约 27.0%。进一步的 GOP 消融显示，GOP 从 5
> 增加到 20 时，关键帧增益从 1.897 dB 降至 0.607 dB，说明模型收益与关键帧
> 的可获得性和时序距离相关。

对应的英文表述为：

> To separate single-frame restoration capacity from the benefit of temporal
> references, we compare a single-frame baseline, a lightweight NAFNet-style
> denoiser, and a Clean-Key reference-assisted restoration model under the same
> non-key-only protocol. NAFNet performs comparably to the single-frame baseline,
> indicating that the gain of the reference-assisted model cannot be explained
> by increased single-frame capacity alone. On the `-70 dB` test set, the
> reference-assisted model improves PSNR by 1.368 dB over the single-frame
> baseline, with gains of 0.07396 in SSIM and 0.05613 in MS-SSIM. The PSNR gain
> decreases from 1.897 dB to 0.607 dB as GOP increases from 5 to 20, supporting
> the role of Key-frame availability and temporal proximity.

## -70dB 权重跨条件测试

将 `runs/nafnet_neg70_nonkey_v1/best.pt` 和
`runs/warp_neg70_cleankey_v2_20k/best.pt` 直接用于其他条件测试，未重新训练。
完整结果见 `runs/cross_condition_transfer_neg70/summary.json`。

| 测试条件 | 输入 PSNR | NAFNet(-70) | Warp(-70) |
|---|---:|---:|---:|
| 0dB | 22.667 | 19.070 | 22.450 |
| -50dB | 22.699 | 19.612 | 22.680 |
| -60dB | 19.840 | 20.669 | 23.497 |
| wireless | 19.931 | 20.498 | 20.069 |
| -70dB | 14.797 | 22.425 | 23.802 |

结果表明，-70dB 权重对较轻损伤条件存在明显分布偏移：NAFNet 在 0dB 和 -50dB
上发生负迁移；Warp 在 0dB 和 -50dB 上的 PSNR 也没有超过输入，但 SSIM 在
-50dB 上提升 0.05276。-60dB 和 wireless 是两个模型都保持 PSNR 正增益的跨条件
场景，Warp 的增益分别为 3.657 dB 和 0.138 dB。后续若要形成通用模型，应采用
多条件混合训练、损伤强度条件编码或条件自适应，而不能只依赖 -70dB 单条件权重。

### Warp 在 -60dB 上的 GOP 测试

固定使用 `runs/warp_neg70_cleankey_v2_20k/best.pt`，不重新训练，在
`-60dB` 测试集上测试 GOP=5、10、20。结果只统计 No-Key 帧：

| GOP | 测试帧数 | 输入 PSNR | Warp PSNR | PSNR 增益 | SSIM 增益 | MS-SSIM 增益 |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2,160 | 19.836 | 23.977 | **+4.142 dB** | +0.29910 | +0.13396 |
| 10 | 2,430 | 19.840 | 23.497 | **+3.657 dB** | +0.27663 | +0.11865 |
| 20 | 2,565 | 19.844 | 23.168 | **+3.324 dB** | +0.26032 | +0.10824 |

同一权重在三个 GOP 上都取得明显正收益，且 GOP 越小收益越大。逐 GOP 结果见
`runs/cross_condition_transfer_neg70/warp_on_neg60_gop5.json`、
`warp_on_neg60_gop10.json`、`warp_on_neg60_gop20.json`，汇总见
`warp_neg70_on_neg60_gop_comparison.json`。

## -60dB 条件匹配训练结果

为区分跨条件迁移误差和关键帧信息本身的收益，在 `-60dB` 上重新训练了 N0、
NAFNet 和 Warp。三者均训练 10,000 steps，并使用相同的 No-Key 测试协议：

| 模型 | 输入信息 | PSNR | SSIM | MS-SSIM | MAE |
|---|---|---:|---:|---:|---:|
| 输入 No-Key | 当前退化帧 | 19.840 | 0.45774 | 0.72092 | 0.07965 |
| N0 | 当前退化帧 | 26.449 | 0.81728 | 0.90407 | 0.03378 |
| NAFNet | 当前退化帧 | **26.627** | **0.82388** | **0.90884** | **0.03284** |
| Warp | 当前退化帧 + 前后 Clean-Key | 26.402 | 0.81678 | 0.90371 | 0.03377 |

此时 Warp 相对 N0 的 PSNR 差异为 `-0.0465 dB`，配对 bootstrap 95% 置信区间
为 `[-0.0576, -0.0356] dB`。因此，当前 `-60dB` 条件下不能宣称 Clean-Key
已经带来稳定增益；直接使用 `-70dB` 权重测试时观察到的 Warp 优势，包含了
NAFNet 跨条件分布失配因素。

### Warp v2 继续训练结果

从 `warp_neg60_cleankey_v1/best.pt` 继续训练到 20,000 steps，并将学习率降至
`1e-4` 后，Warp v2 的最佳验证点为 step 16,000。完整测试结果如下：

| 模型 | PSNR | SSIM | MS-SSIM | MAE |
|---|---:|---:|---:|---:|
| N0 | 26.449 | 0.81728 | 0.90407 | 0.03378 |
| NAFNet | 26.627 | 0.82388 | 0.90884 | 0.03284 |
| Warp v1（10k） | 26.402 | 0.81678 | 0.90371 | 0.03377 |
| Warp v2（20k） | **26.666** | **0.82484** | **0.90927** | **0.03278** |

Warp v2 相对 N0 的配对 PSNR 增益为 `+0.217 dB`，95% bootstrap 置信区间为
`[+0.206, +0.229] dB`；PSNR 逐帧获益率为 81.11%。相对 NAFNet，Warp v2
仍高 `+0.039 dB` PSNR。说明之前 v1 的无增益主要与训练不充分有关，而不是
Clean-Key 在 `-60dB` 上必然无效。

但这一 `+0.039 dB` 不能作为"优于 NAFNet"的证据：全帧评估下 NAFNet 为
**27.213**、Warp v2 为 **27.188**（见
`runs/reaudit_2026_11_25/summary_full_frame.json`），方向反转且差距远小于
条件间的方差。−60 dB 的可靠表述是：Warp 相对 N0 获得稳定 `+0.244 dB`（全帧），
与强单帧 baseline 相当。

对应文件：

```text
runs/nafnet_neg60_nonkey_v1/best.pt
runs/n0_neg60_nonkey_v1/best.pt
runs/warp_neg60_cleankey_v1/best.pt
runs/warp_neg60_cleankey_v2_20k/best.pt
runs/neg60_three_model_comparison.json
runs/neg60_three_model_comparison_v2.json
runs/paired_significance_neg60_v1.json
runs/paired_significance_neg60_v2.json
```


## 文件

- `nafnet.py`：灰度轻量 NAFNet 结构
- `models.py`：模型工厂注册
- `train.py`：训练入口和纯 No-Key 数据读取规则
- `evaluate.py`：统一测试入口
- `dryrun_memory.py`：显存和 forward/backward 自检
- `runs/nafnet_neg70_nonkey_v1/config.json`：训练配置
- `runs/nafnet_neg70_nonkey_v1/test_metrics_best.json`：最佳验证 checkpoint 的完整测试指标
- `runs/nafnet_neg70_nonkey_v1/test_metrics_last.json`：最后一步 checkpoint 的完整测试指标

