# KFM-Restore 当前阶段项目总结

日期：2026-11-07

## 1. 问题背景

项目研究的是混合模拟/数字回散射视频中的非关键帧恢复问题。接收端得到的
No-Key 帧可能受到不同程度的噪声、压缩和无线链路损伤；视频中周期性存在内容
完整的 Key 帧，可以作为当前损坏帧的时序参考。

最初的方案把当前接收帧、前后 Key 帧和元数据直接送入统一恢复网络。早期
B0/B2/B4 实验暴露出两个问题：

1. 旧 manifest 中 `prev_key_path/next_key_path` 指向退化 Key，不能直接解释为
   “无损 Key 帮助恢复”；
2. 如果把 Key 帧本身也纳入恢复指标，容易把 Key 的透传质量和 No-Key 恢复
   混在一起。

因此当前阶段重新定义了任务：

```text
输入：当前退化 No-Key 帧 Y_t、前后无损 Key K^-_t/K^+_t、元数据 M_t
输出：当前 No-Key 的恢复结果 X_hat_t
Key 帧：作为参考输入和系统锚点，不经过恢复头
主指标：只统计 is_key=false 的测试样本
```

当前工程重点验证两个问题：

- 显式对齐的 Clean-Key 是否能为严重损伤帧提供额外收益；
- Key 间隔 GOP 和少量 Key 像素错误对收益的影响。

## 2. 数据集和划分

本地统一数据集来自 MetaIoT-WHU-Intrant 数据。数据组织为：

```text
<data-root>/
├── clean/<sequence>/<frame>.png
├── noisy/<condition>/<sequence>/<frame>.bmp
└── metadata/
    ├── train.jsonl
    ├── val.jsonl
    └── test.jsonl
```

数据规模：

```text
序列数：270
每序列帧数：100
干净帧总数：27,000
退化条件：0dB、-10dB、-20dB、-40dB、-50dB、-60dB、-70dB、wireless
```

划分按序列进行，避免同一视频序列泄漏到不同集合：

```text
train：序列 0–215，约 80%
val：   序列 216–242，约 10%
test：  序列 243–269，约 10%
```

默认 GOP=10 时，每个序列有 10 个 Key 帧和 90 个 No-Key 帧，所以每个条件的
No-Key 测试样本为：

```text
27 个测试序列 × 90 个 No-Key 帧 = 2,430
```

GOP=5 和 GOP=20 的 No-Key 数量分别为 2,160 和 2,565。比较不同 GOP 时，
N0 会在对应 GOP 的 No-Key 子集重新评估，避免把不同样本集合直接比较。

## 3. Key 帧构建规则

当前 Key 选择是 manifest 预先生成的固定规则，不是模型动态选择：

```python
is_key = frame % gop == 0
prev_key_index = (frame // gop) * gop
next_key_index = min(((frame + gop - 1) // gop) * gop, 99)
```

GOP=10 时，Key 索引为：

```text
0, 10, 20, 30, 40, 50, 60, 70, 80, 90
```

正式 Clean-Key 实验中，Dataset 根据 `sequence_id` 和 Key 索引从
`clean/<sequence>/` 读取参考图像。当前网络始终接收固定的前后参考，不学习
Key 选择本身。

需要保留的边界说明：序列最后一段会把 `frame 99` 作为 `next_key_index`，
尽管 `frame 99` 的 `is_key=false`。这是当前 metadata 生成脚本的尾帧截断规则，
三个 GOP 的对比均一致使用该规则。

## 4. 网络结构

当前主模型为 `ReferenceWarpNet`，代码位于 `models.py`，模型入口名称为
`warp`。

```text
当前退化帧 Y_t
        │
        ▼
Observation Encoder ──> Q1, Q2, Q3

前 Clean-Key K^- ──> Shared Key Encoder ──> V^-_1, V^-_2, V^-_3
后 Clean-Key K^+ ──> Shared Key Encoder ──> V^+_1, V^+_2, V^+_3

[Q_s, V^-_s] ──> Flow/Offset Head ──> warp(V^-_s)
[Q_s, V^+_s] ──> Flow/Offset Head ──> warp(V^+_s)

[Q_s, W^-_s, W^+_s, M_t] ──> Confidence Gate
                                  │
R_s = Q_s + g^-_s(W^-_s-Q_s) + g^+_s(W^+_s-Q_s)
                                  │
                          Fusion Decoder
                                  │
X_hat_t = clip(Y_t + Δ_t, 0, 1)
```

实现特点：

- 当前帧和 Key 使用独立语义的编码分支；
- 前后 Key 使用共享编码器；
- 在 1/4 和 1/8 尺度预测二维 flow/offset；
- 使用 `grid_sample` 对 Key 特征做可微分 warp；
- confidence gate 允许网络在参考不可靠区域减小 Key 权重；
- Decoder 预测当前帧残差，而不是重建 Key；
- Key 帧不进入主恢复损失和主恢复指标。

训练损失为：

```text
Charbonnier reconstruction loss
+ gradient loss
+ multiscale loss
```

SSIM 和 MS-SSIM 用于验证和测试。此前尝试把 SSIM 直接放入 AMP 训练损失时
出现过 NaN/Inf，因此当前版本保留稳定的训练损失组合。

## 5. 训练和测试协议

主对照为：

```text
N0：只输入当前退化 No-Key，独立训练
Warp：当前退化 No-Key + 前后 Clean-Key，独立训练
```

两者采用相同的序列划分、裁剪尺寸、batch size、训练步数和测试子集。
测试指标包括：

```text
PSNR
SSIM
MS-SSIM
MAE
输入帧到恢复帧的指标增益
```

当前正式训练使用：

```text
crop：128 × 128
batch：16
base channels：32
workers：4
训练步数：10,000 或 20,000
device：CUDA
```

训练使用 NumPy memmap，避免重复解码 PNG/BMP。训练完成后按验证 PSNR 保存
`best.pt`，测试使用最佳验证 checkpoint。

## 6. 主要结果

### 6.1 三种损伤条件

三种条件的第一阶段对比如下：

| 条件 | 输入 PSNR | N0 PSNR | Warp PSNR | Key 增益 | SSIM 增益 | MS-SSIM 增益 |
|---|---:|---:|---:|---:|---:|---:|
| -50dB | 22.699 | 29.107 | 29.142 | +0.035 dB | +0.00221 | +0.00128 |
| -70dB | 14.797 | 22.434 | 23.373 | +0.939 dB | +0.04961 | +0.03828 |
| wireless | 19.931 | 27.412 | 27.604 | +0.192 dB | +0.00640 | +0.00471 |

配对 bootstrap 检验表明三个条件的 PSNR 增益区间都高于 0。-70dB 的第一阶段
增益区间为 `[+0.882, +0.996] dB`。

### 6.2 -70dB 第二阶段

从第一阶段 Warp 最佳 checkpoint 继续训练到 20,000 steps，得到：

```text
N0：      22.434 dB / 0.65362 SSIM / 0.78444 MS-SSIM
Warp v1： 23.373 dB / 0.70322 SSIM / 0.82272 MS-SSIM
Warp v2： 23.802 dB / 0.72758 SSIM / 0.84057 MS-SSIM
```

Warp v2 相对 N0：

```text
PSNR：    +1.368 dB，95% CI [+1.302, +1.435]
SSIM：    +0.07396
MS-SSIM： +0.05613
MAE：     -0.01113
```

### 6.3 不同 GOP

在 -70dB、每个模型训练 10,000 steps 的条件下：

| GOP | Key 数/100 帧 | N0 PSNR | Warp PSNR | Key 增益 |
|---:|---:|---:|---:|---:|
| 5 | 20 | 22.438 | 24.335 | **+1.897 dB** |
| 10 | 10 | 22.434 | 23.373 | +0.939 dB |
| 20 | 5 | 22.440 | 23.047 | +0.607 dB |

结果显示 GOP 越小，参考帧越密集，Warp 收益越大；GOP=20 仍保持显著正收益。

### 6.4 Key 像素错误

推理时将前后 Key 的 0.1%、0.5%、1% 和 2% 像素随机替换为 `[0, 1]` 值，
不重新训练模型。2% 错误率下：

```text
-50dB：   PSNR 变化 +0.00024 dB
-70dB：   PSNR 变化 -0.14400 dB
wireless：PSNR 变化 +0.00091 dB
```

少量 Key 像素错误不会破坏参考分支；最依赖 Key 的 -70dB 条件仍保留大部分
恢复收益。

### 6.5 可视化示例

以下示例来自 -70dB 测试集，使用 N0 `n0_neg70_nonkey_v1/best.pt` 和
Warp v2 `warp_neg70_cleankey_v2_20k/best.pt`。每张图从左到右依次展示：

```text
输入 No-Key、clean 原始目标、N0 单帧恢复、Warp + Clean-Key 恢复
```

下排是同一红框区域的细节放大。示例按逐帧 Warp-N0 PSNR 差异选择，覆盖中等
收益、参考分支失效或不利的样本，以及高收益样本。

![中等收益示例](figures/example_01_243_f038.png)

序列 243、帧 38 的 N0 PSNR 为 23.87 dB，Warp PSNR 为 24.74 dB，提升
0.87 dB。细节区域中，Warp 比 N0 更接近 clean 目标的轮廓和局部亮度。

![参考分支不利示例](figures/example_02_266_f057.png)

序列 266、帧 57 的 N0 PSNR 为 28.03 dB，Warp PSNR 为 24.01 dB，下降
4.02 dB。这个样本说明平均收益不代表每一帧都收益，参考内容在运动或纹理
不匹配时可能使结果变差。

![高收益示例](figures/example_03_266_f068.png)

序列 266、帧 68 的 N0 PSNR 为 20.04 dB，Warp PSNR 为 28.84 dB，提升
8.80 dB。细节放大显示，Warp 能利用 Clean-Key 恢复条纹结构，而 N0 仍保留
明显的模糊。

可视化生成脚本为 `generate_visual_examples.py`，示例元数据保存在
`docs/figures/examples.json`。

### 6.6 NAFNet 单帧去噪 baseline

为排除“单帧网络容量更大”这一解释，新增灰度轻量 NAFNet baseline。它只接收
当前 No-Key 帧，不读取前后 Key，结构和训练配置见
`docs/NAFNET_BASELINE.md`。

当前主模型和 NAFNet baseline 的结构对比如下。左侧显示双向 Clean-Key 编码、
多尺度 flow/offset 对齐、门控记忆融合和残差解码；右侧显示 NAFNet 的单帧
多尺度编码解码路径。

![当前主模型与 NAFNet 结构示意图](figures/architecture_overview.png)

在 -70dB、2,430 个 No-Key 测试帧上的统一结果为：

| 模型 | 输入信息 | PSNR | SSIM | MS-SSIM | MAE |
|---|---|---:|---:|---:|---:|
| 输入 | 当前退化帧 | 14.79709 | 0.23231 | 0.55482 | 0.14544 |
| N0 (`b0`) | 当前退化帧 | 22.43403 | 0.65362 | 0.78444 | 0.05572 |
| NAFNet | 当前退化帧 | 22.42499 | 0.65096 | 0.78342 | 0.05515 |
| Warp v2 | 当前退化帧 + Clean-Key | 23.80209 | 0.72758 | 0.84057 | 0.04460 |

NAFNet 与 N0 基本持平（PSNR 差异 -0.009 dB），因此本文将 NAFNet 定位为
强单帧去噪 baseline，而不是本文的主要方法。Warp v2 相对 NAFNet 仍有
+1.377 dB PSNR、+0.07662 SSIM 和 +0.05715 MS-SSIM。该控制实验支持
“Warp 的主要收益来自参考帧信息，而不是单帧去噪器变大”的判断。

论文中可将该实验概括为：在相同 No-Key 协议下，NAFNet 与 N0 性能基本持平，
而 Clean-Key 参考模型获得稳定增益；同时，GOP 从 5 增加到 20 时增益从
1.897 dB 降至 0.607 dB，说明收益与 Key 帧可获得性和时序距离相关。

### 6.7 -70dB 权重跨条件直接测试

为检验模型对损伤分布变化的泛化能力，直接使用 `-70dB` 训练得到的 NAFNet
和 Warp v2 权重，在 0dB、-50dB、-60dB 和 wireless 测试集上测试，未重新训练。所有
结果只统计 No-Key 帧；Warp 在目标条件读取对应的 Clean-Key。完整 JSON 结果见
`runs/cross_condition_transfer_neg70/summary.json`。

| 测试条件 | 输入 PSNR | NAFNet(-70) | Warp(-70) |
|---|---:|---:|---:|
| 0dB | 22.667 | 19.070 | 22.450 |
| -50dB | 22.699 | 19.612 | 22.680 |
| -60dB | 19.840 | 20.669 | 23.497 |
| wireless | 19.931 | 20.498 | 20.069 |
| -70dB（训练条件） | 14.797 | 22.425 | 23.802 |

直接迁移表现出明显的条件依赖：NAFNet(-70) 在 0dB 和 -50dB 上分别比输入低
3.597 dB 和 3.087 dB，说明单帧网络学到的残差强度与损伤分布不匹配；在
-60dB 和 wireless 上 PSNR 分别提升 0.829 dB 和 0.567 dB，但 wireless 的
MS-SSIM 下降 0.05352。Warp(-70) 在 0dB 上比输入低 0.218 dB、在 -50dB
上基本持平（-0.019 dB），而在 -60dB 和 wireless 上分别提升 3.657 dB 和
0.138 dB；-50dB 的 SSIM 提升 0.05276，wireless 的 SSIM 提升 0.02661。

因此，这组实验支持两个结论：

1. `-70dB` 权重在 -60dB 和 wireless 上保留了跨条件恢复能力，但在 0dB 和
   -50dB 上出现明显负迁移，不能直接视为面向所有损伤条件的通用模型；
2. 对不同损伤条件，需要按条件训练、混合条件训练，或引入损伤强度估计和条件
   自适应机制，避免模型在较轻损伤数据上过度去噪。

### 6.8 -60dB 上的跨 GOP 直接迁移

为检查关键帧间隔对跨条件迁移的影响，固定使用
`runs/warp_neg70_cleankey_v2_20k/best.pt`，不重新训练，在 `-60dB` 测试集上
分别使用 GOP=5、10、20 的 metadata 视图进行测试。三组测试都只统计 No-Key
帧，Warp 读取目标条件对应的 Clean-Key。

| GOP | Key 数/100 帧 | No-Key 测试数 | 输入 PSNR | Warp PSNR | PSNR 增益 | SSIM 增益 | MS-SSIM 增益 | MAE 变化 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 20 | 2,160 | 19.836 | 23.977 | **+4.142 dB** | +0.29910 | +0.13396 | -0.03727 |
| 10 | 10 | 2,430 | 19.840 | 23.497 | **+3.657 dB** | +0.27663 | +0.11865 | -0.03403 |
| 20 | 5 | 2,565 | 19.844 | 23.168 | **+3.324 dB** | +0.26032 | +0.10824 | -0.03138 |

结果显示，GOP 从 5 增大到 20 时，Warp 的 PSNR 迁移增益从
`+4.142 dB` 下降到 `+3.324 dB`，但三种 GOP 都保持明显的正收益。该结果与
`-70dB` 条件下的 GOP 趋势一致，说明在 `-60dB` 上，关键帧更密集仍能提高
参考帧对当前 No-Key 的补全能力。完整结果见
`runs/cross_condition_transfer_neg70/warp_neg70_on_neg60_gop_comparison.json`。

### 6.9 -60dB 条件匹配训练：N0、NAFNet 与 Warp

为排除跨条件迁移造成的单帧基线失配，进一步在 `-60dB` 上分别重新训练
N0、NAFNet 和 Warp。三者使用相同的序列划分、No-Key 过滤、GOP=10、裁剪尺寸、
batch size 和 10,000 steps；Warp 额外读取前后 Clean-Key。

| 模型 | 输入信息 | 测试 PSNR | SSIM | MS-SSIM | MAE | 相对输入 PSNR |
|---|---|---:|---:|---:|---:|---:|
| 输入 No-Key | 当前退化帧 | 19.840 | 0.45774 | 0.72092 | 0.07965 | — |
| N0 | 当前退化帧 | 26.449 | 0.81728 | 0.90407 | 0.03378 | +6.609 dB |
| NAFNet | 当前退化帧 | **26.627** | **0.82388** | **0.90884** | **0.03284** | +6.787 dB |
| Warp | 当前退化帧 + 前后 Clean-Key | 26.402 | 0.81678 | 0.90371 | 0.03377 | +6.563 dB |

在相同测试帧上的配对比较显示，Warp 相对 N0 的 PSNR 差异为
`-0.0465 dB`，95% bootstrap 置信区间为 `[-0.0576, -0.0356] dB`；
SSIM 和 MS-SSIM 的平均差异也略低于 0。说明在当前 10,000-step、GOP=10
配置下，`-60dB` 条件匹配训练尚未体现 Clean-Key 的额外收益，NAFNet 反而是
三者中测试指标最高的模型。

这组结果修正了直接迁移实验的解释：此前 `-70dB` 权重直接迁移到 `-60dB` 时，
Warp 相对 NAFNet 的 `+2.828 dB` 优势部分来自 NAFNet 的退化分布失配，不能
全部归因于 Key 信息。当前条件匹配结果更适合作为判断关键帧真实收益的基线。
完整汇总见 `runs/neg60_three_model_comparison.json`，配对检验见
`runs/paired_significance_neg60_v1.json`。

随后从 `warp_neg60_cleankey_v1/best.pt` 继续训练 Warp 到 20,000 steps，学习率
降为 `1e-4`。Warp v2 的最佳验证点在 step 16,000，完整测试结果为：

| 模型 | 测试 PSNR | SSIM | MS-SSIM | MAE |
|---|---:|---:|---:|---:|
| N0 | 26.449 | 0.81728 | 0.90407 | 0.03378 |
| NAFNet | 26.627 | 0.82388 | 0.90884 | 0.03284 |
| Warp v1（10k） | 26.402 | 0.81678 | 0.90371 | 0.03377 |
| Warp v2（20k） | **26.666** | **0.82484** | **0.90927** | **0.03278** |

Warp v2 相对 N0 的配对 PSNR 增益为 `+0.217 dB`，95% bootstrap 置信区间为
`[+0.206, +0.229] dB`；SSIM 增益为 `+0.00756`，MS-SSIM 增益为 `+0.00520`，
MAE 下降 `0.00099`。Warp v2 也比 NAFNet 高 `+0.039 dB` PSNR。该结果说明
10,000 steps 对 `-60dB` Warp 尚未充分，继续训练后 Clean-Key 的额外收益重新出现。
完整结果见 `runs/neg60_three_model_comparison_v2.json`，配对检验见
`runs/paired_significance_neg60_v2.json`。

## 7. 当前结论

当前阶段已经验证：

1. Clean-Key 不应进入恢复目标，No-Key 才是主评价对象；
2. 显式多尺度对齐比直接拼接 Key 更适合利用时序参考；
3. Key 在严重损伤条件下的收益明显放大；
4. GOP 越小，当前 Warp 的收益越大；
5. 少量 Key 像素错误具有一定鲁棒性；
6. 在 `-60dB` 条件匹配训练中，10,000-step Warp 尚未超过纯 No-Key 基线，
   继续训练到 20,000 steps 后，Warp v2 相对 N0 获得稳定的 `+0.217 dB`
   PSNR 增益；
7. 在 `-60dB` 跨条件测试中，Warp 在 GOP=5、10、20 均保持正收益，且 GOP 越小
   收益越大；
8. Key 选择目前是固定 GOP 规则，尚未做自适应 Key 选择。

## 8. 已知限制和下一步

- 需要修正或单独分析序列尾部 `frame 99` 作为 `next_key_index` 的边界语义；
- 需要按运动强度和遮挡程度分桶，解释不同 GOP 的收益差异；
- 可以增加 LPIPS、视频时序一致性和局部结构指标；
- 可以测试更长 GOP 或更高分辨率；
- 可以把 flow/offset 约束、遮挡建模和参考一致性损失加入下一版训练。

当前阶段不再优先测试系统中不会出现的缺失 Key、错序列 Key、前后交换 Key
或空间错位 Key。
