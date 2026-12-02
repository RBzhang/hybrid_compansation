# 把 KFM `window` v3 适配到真实模拟接收数据（receivedImage）

日期：2026-12-02
数据：`C:\baidunetdiskdownload\receivedImage`（270 场景 × 100 帧 × 320×240 灰度，
5 档像素速率），数据特性分析见 `C:\baidunetdiskdownload\hybrid_receive`
（`RECEIVED_DATA_GUIDE.md`、`ANALOG_ANALYSIS_STAGE2/3_REPORT.md`）。

## 1. 与旧基线数据的差别

| 项 | 旧 kfm_restore_baseline | 本数据 |
|---|---|---|
| 损伤来源 | 合成噪声/压缩（0～−70 dB、wireless） | **真实模拟链路**接收帧（BMP） |
| 分辨率 | 320×180 | **320×240** |
| 条件 | 8 个 SNR 条件 | **5 档像素速率**（100/200/300/400/500 kSPS） |
| 参考帧 | clean Key（GOP 边界） | clean Key（GOP 边界，GT）+ 模拟邻居 |
| 每场景帧数 | 100 | 100（与旧数据同为 REDS 270 段视频） |
| 划分 | 0–215 / 216–242 / 243–269 | 沿用同一场景划分（同源视频不跨集合） |

因此网络结构本身（全卷积、任意分辨率）可以复用，但**协议、条件编码、
失真模型和训练目标都必须改**：旧数据的误差是零均值噪声型，本数据的误差是
低通模糊 + 灰度相关偏置 + 方向不对称 + 组/行结构。

## 2. 实测失真特性（决定网络改法）

来自 `hybrid_receive` 的全量统计（135,000 接收帧）与本轮复核：

| 量 | 100 kSPS | 500 kSPS |
|---|---:|---:|
| 接收图 PSNR（测试非 Key 帧，本轮复核） | 23.78 dB | 19.42 dB |
| 平均误差（有符号） | +2.74 | +6.16 灰度级 |
| 暗部（GT<64）平均误差 | — | +28.1 灰度级 |
| 误差方差 | 295 | 829 |
| 帧间误差相关（lag 1） | 0.161 | 0.404 |
| 等效 BMP FIR 记忆长度 | 2 px | 10 px |
| 首个 −3 dB 交点（等效） | ≈10 kHz | ≈10 kHz |

结构性失真：12 组 × 20 行的逐组灰度校准、蛇形扫描（奇数行反向）造成的
**方向不对称**——500 kSPS 下大幅下降沿当前像素偏亮约 +56 级、上升沿偏暗约
−39 级；误差水平相关长度 2–3 px、垂直 1–3 px，行均值有 2 行周期成分。

**对参考帧的直接影响**（本轮在 27 个测试场景、5 档上实测）：

| 参考 | 对齐后 PSNR（距离 Key 2/3/5 帧） |
|---|---:|
| clean Key 直接使用（未对齐） | 16.3 / 15.6 / 14.2 dB |
| clean Key，Farneback 流来自**模拟目标** | **22.7 / 20.8 / 19.7 dB** |
| clean Key，Farneback 流来自 GT 目标（oracle） | 24.1 / 21.6 / 20.2 dB |

即：**对齐是让干净 Key 可用的前提**（+6.4/+5.2/+5.5 dB），而 Key 的价值随
时序距离快速衰减（d=5 时与输入帧本身相当）。这既解释了
`hybrid_receive` 中“简单高低频/平移融合反而比输入低 1.9–5.6 dB”的负结果，
也决定了本方案必须做**学习式对齐 + 置信门控**，并把 GOP 取短。

## 3. 协议设计

- **GOP=5**：每 5 帧一个 clean Key（GT），其余 4 帧为模拟接收 No-Key 帧；
  每场景 20 个 Key、80 个 No-Key。
- 非 Key 帧的参考：前一/后一 Key（clean GT）+ t±1 两个模拟邻居，全部用
  “修复目标 → 参考”的 Farneback 流**离线预对齐**（流程同旧 v3）。
- 训练/验证/测试只统计 No-Key 帧（Key 帧不参与损失与指标）：2,160 测试帧/档，
  共 10,800 帧。
- 为什么 GOP=5 而不是旧的 10：实测 Key 对齐后的质量在 d=5 已≈输入帧，
  旧数据的 GOP=5/10/20 消融也显示收益随 GOP 减小单调上升；本数据的系统
  含义是“数字关键帧更密”。

## 4. 网络改造（`analog_models.py`）

1. **速率 + 版式条件化**：输入除 `[noisy, prior]` 外增加 5 个常量平面——
   速率标量、归一化行/列坐标、组号（row//20）、行奇偶。12 维元数据（含速率
   one-hot、Key 距离、尾部标记）经 FiLM 调制三级金字塔特征。**一个模型覆盖
   5 档速率**，不再需要旧工程“每条件一个模型”。
2. **源类型感知门控**：6 路参考（2 邻居 + 2 Key 实际为 4 路，neighbors=2）里，
   Key 与邻居的可信度含义不同。门控输入增加 Key/邻居 one-hot；光度置信通道
   对 Key 用 `exp(-|key - prior|/τ)`（clean Key 与噪声观测的差本身包含链路
   低通，直接比会误判），对邻居仍用 `exp(-|neighbor - noisy|/τ)`。
3. **三级残差对齐 + 三级融合**：沿用 v3 的 `FlowFeatureAlign`（1/4、1/2、1/1）
   与逐像素 softmax 融合，参考已预对齐，网络只修残差。
4. **高频损失**：`L = Charbonnier + 0.1·梯度 + 0.1·多尺度 + 0.1·HF-L1`，
   其中 HF-L1 是 5×5 高通残差的 L1——本数据的误差几乎全部落在高频。
5. **单帧先验**：先训练 `AnalogNAFNet`（同条件化）做单帧去模糊，再用
   `build_analog_restored_cache.py` 生成全量 prior 与邻居源，最后训练融合模型。

## 5. 流水线

```powershell
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'

# 0) GT/接收帧 → uint8 memmap（270×100×240×320，6 个文件，约 12.4 GB）
& $py build_analog_cache.py --root 'C:\baidunetdiskdownload\receivedImage' --out 'data\analog_cache'

# 1) 多速率单帧先验（12k 步，约 40 分钟）
& $py train_analog.py --arch nafnet --cache-root 'data\analog_cache' --gop 5 `
  --steps 12000 --batch-size 16 --crop-size 128 --hf-weight 0.1 --out 'runs\analog_nafnet_v1'

# 2) 全量 prior 缓存（Key 帧保留 GT）
& $py build_analog_restored_cache.py --checkpoint 'runs\analog_nafnet_v1\best.pt' `
  --arch nafnet --cache-root 'data\analog_cache' --out 'data\analog_restored' --gop 5

# 3) 预对齐参考缓存（Farneback from restored target，约 8.3 GB/档）
& $py build_analog_warped_cache.py --cache-root 'data\analog_cache' `
  --restored-root 'data\analog_restored' --out 'data\analog_warped' --gop 5 --workers 4

# 4) 融合模型（含参考 dropout / Key 打乱 / prior dropout / 序列级错配增强）
& $py train_analog.py --arch v3 --cache-root 'data\analog_cache' `
  --restored-root 'data\analog_restored' --warped-root 'data\analog_warped' --gop 5 `
  --steps 12000 --batch-size 16 --crop-size 128 --hf-weight 0.1 `
  --ref-dropout 0.2 --key-shuffle-prob 0.1 --prior-dropout 0.05 --ref-mismatch 0.15 `
  --val-crop-size 128 --out 'runs\analog_v3_v1'

# 5) 全帧测试（每档 2,160 帧）
& $py evaluate_analog.py --arch nafnet --checkpoint 'runs\analog_nafnet_v1\best.pt' `
  --cache-root 'data\analog_cache' --out 'runs\analog_nafnet_v1\test_best.json'
& $py evaluate_analog.py --arch v3 --checkpoint 'runs\analog_v3_v1\best.pt' `
  --cache-root 'data\analog_cache' --restored-root 'data\analog_restored' `
  --warped-root 'data\analog_warped' --out 'runs\analog_v3_v1\test_best.json'
```

或一键：`.\run_analog.ps1 -Stages data,teacher,restored,warped,v3,eval`。

## 6. 结果

### 6.1 多速率单帧先验（`AnalogNAFNet`，1.68 M，12k 步）

测试集 27 个留出场景 × 80 个 No-Key 帧/档（共 2,160 帧/档），全帧 320×240：

| 速率 | 输入 PSNR | 先验 PSNR | 增益 | SSIM（输入 → 先验） | 比输入差的帧 |
|---|---:|---:|---:|---:|---:|
| 100 kSPS | 23.78 | **27.03** | **+3.25** | 0.700 → **0.827** | 0.0% |
| 200 kSPS | 21.64 | **24.74** | **+3.10** | 0.574 → **0.728** | 0.0% |
| 300 kSPS | 20.61 | **23.61** | **+2.99** | 0.502 → **0.669** | 0.0% |
| 400 kSPS | 19.91 | **22.78** | **+2.87** | 0.452 → **0.625** | 0.0% |
| 500 kSPS | 19.42 | **22.24** | **+2.82** | 0.423 → **0.596** | 0.0% |

五档平均：输入 21.07 → **24.08 dB（+3.01）**；逐场景增益 1.94–4.29 dB，
没有一帧被修得比输入差。验证集（全量 10,800 帧）PSNR 24.76 dB、SSIM 0.726。

### 6.2 多参考融合模型（`AnalogWindowV3`，2.84 M，12k 步）

同一批测试帧（27 场景 × 80 No-Key 帧/档），全帧 320×240：

| 速率 | 输入 | 单帧先验 | **v3 融合** | 对先验 | 对输入 | SSIM 输入→先验→v3 | Tier C | Tier B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 kSPS | 23.78 | 27.03 | **30.49** | **+3.46** | **+6.72** | 0.700 → 0.827 → **0.915** | **72.5%** | 13.8% |
| 200 kSPS | 21.64 | 24.74 | **28.97** | **+4.23** | **+7.33** | 0.574 → 0.728 → **0.888** | 43.6% | 7.4% |
| 300 kSPS | 20.61 | 23.61 | **28.07** | **+4.47** | **+7.46** | 0.502 → 0.669 → **0.866** | 27.5% | 2.3% |
| 400 kSPS | 19.91 | 22.78 | **27.06** | **+4.29** | **+7.16** | 0.452 → 0.625 → **0.841** | 13.9% | 0% |
| 500 kSPS | 19.42 | 22.24 | **26.16** | **+3.92** | **+6.74** | 0.423 → 0.596 → **0.817** | 4.0% | 0% |

五档平均：输入 21.07 → 先验 24.08 → **v3 28.15 dB**（对先验 **+4.07**、
对输入 **+7.08**）。SSIM 从 0.42–0.70 提到 **0.82–0.92**；Tier C
（PSNR≥25 & SSIM≥0.90）从先验的 0–0.1% 提到 **4.0–72.5%**。

### 6.3 逐帧配对检验（v3 − 先验，同一 10,800 帧）

| 速率 | ΔPSNR | 95% CI | PSNR 胜率 | ΔSSIM |
|---|---:|---|---:|---:|
| 100 kSPS | +3.463 | [+3.388, +3.536] | 99.8% | +0.0882 |
| 200 kSPS | +4.233 | [+4.155, +4.312] | 100.0% | +0.1601 |
| 300 kSPS | +4.468 | [+4.395, +4.541] | 100.0% | +0.1968 |
| 400 kSPS | +4.286 | [+4.221, +4.351] | 100.0% | +0.2164 |
| 500 kSPS | +3.918 | [+3.863, +3.974] | 99.9% | +0.2210 |
| 全部 | **+4.074** | — | **99.9%** | — |

（`paired_analog.py`，5,000 次配对 bootstrap，产物
`runs/analog_v3_v1/paired_v3_vs_prior.json`。）

### 6.4 参考消融（500 kSPS，2,160 帧）

| 输入 | PSNR | SSIM |
|---|---:|---:|
| v3 正常（2 邻居 + 2 Key） | **26.16** | 0.817 |
| 全部参考替换为噪声目标（`refs_off`） | 22.01 | 0.589 |
| 只去掉 Key（`keys-off`，保留邻居） | 23.53 | 0.669 |
| 只去掉邻居（`neighbors-off`，保留 Key） | 26.10 | 0.815 |

- 参考整体失效时模型退回单帧先验水平（22.01 ≈ 先验 22.24），没有像旧 v3
  那样崩坏，说明参考增强/门控有效；
- **收益主要来自 clean Key**：去掉 Key 掉 2.6 dB，去掉邻居只掉 0.06 dB；
  邻居单独仍能比先验高 1.3 dB（多帧去噪/亚像素信息），但在有 Key 时几乎不增加。
  这与第二节的诊断一致：模拟邻居同样被低通，只有 clean Key 提供真正的高频。

### 6.5 Key 时序距离的影响（v3，100/500 kSPS）

| 帧在 GOP 内位置 | 最近 Key 距离 | 100 kSPS | 500 kSPS |
|---|---:|---:|---:|
| 第 1 帧（前一 Key 距离 1） | 1 | 30.88 | 26.52 |
| 第 2 帧 | 2 | 30.17 | 25.90 |
| 第 3 帧 | 2（后一 Key） | 30.14 | 25.85 |
| 第 4 帧（后一 Key 距离 1） | 1 | 30.78 | 26.35 |

最近 Key 距离 1 的帧比距离 2 的帧高 **0.4–0.7 dB**，与“对齐后的 Key 质量随
距离衰减”一致；但即使距离 2，融合仍比单帧先验高 3–4 dB——预对齐把
可用窗口从 1–2 帧扩展到了整个 GOP。

### 6.6 与 `hybrid_receive` 简单融合负结果的对比

`hybrid_receive` 在 **GOP=17** 上用“静态高低频拼接 / 全局平移后拼接”融合
理想 GT Key，五档 PSNR 为 16.95–17.66 / 17.23–18.02 dB，**全部低于输入帧**
（19.2–23.6 dB）。本方案在 **GOP=5** 上：

- 只做单帧学习的先验就到 22.24–27.03 dB，已比简单融合高 4–10 dB；
- 加学习式预对齐 + 门控融合到 26.16–30.49 dB，比简单融合高 **8–13 dB**。

协议（GOP 与 Key 密度）不同，不能逐项相减；但结论清晰：**简单纹理拼接
不可用，学习式对齐/门控是把数字 Key 变成可用高频的前提**。

### 6.7 训练成本（RTX 5070 Ti Laptop，12 GB）

| 阶段 | 规模 | 耗时 |
|---|---|---:|
| GT/接收帧 memmap | 6 个数组，12.4 GB | 1.1 min |
| 单帧先验训练 | 12k 步、batch 16、128 裁剪（87 img/s） | 37 min |
| 全量先验缓存 | 135,000 帧全帧推理 | 41 min |
| 预对齐参考缓存 | 540,000 次 Farneback + warp（4 线程） | 12 min |
| 融合模型训练 | 12k 步、4 路参考（~105 img/s） | 30 min |
| 全帧测试 | 10,800 帧 | ~4 min |

合计约 2 小时；全部模型从零训练，没有使用任何预训练权重。


## 7. 已知边界

- Key 是“理想 GT Key”（与 `hybrid_receive` 的 `ideal_GT_not_wireless_digital`
  同一假设），不是实测数字无线接收帧；因此结果代表混合系统在 Key 完美时的上限。
- GOP=5 意味着 20% 的帧是 Key，No-Key 帧的最近 Key 距离不超过 4；若系统 Key
  更稀疏（GOP=10/17），收益会下降。按 6.5 的距离曲线外推，GOP=10 的最近距离
  会到 5，收益应显著缩小，但未实测（需要另一套 Key 缓存与重训）。
- 没有做 GOP 重训消融（GOP=5 是主协议）；GOP=10 需要另一套 Key 缓存。
- 对齐仍是离线 Farneback；大位移/遮挡区域会错，门控负责降权。
- 单种子（1234）单模型；没有做 per-rate 专家模型、SSIM 微调、种子方差与
  更大模型（base 48/64）的对照。
- 只验证了 PSNR/SSIM/MS-SSIM；LPIPS、下游任务与视频时序一致性未测。
- 训练/评测都只统计 No-Key 帧；Key 帧按定义直接透传 GT，不计入指标。
- 测试场景与 `hybrid_receive` 相同（243–269），同源视频不跨集合；5 档速率共享
  同一场景划分。
