# KFM-Restore

> **2026-12-19 P0 修复完成：** 已按[鲁棒参考 P0 修复任务书](docs/ROBUST_REFERENCE_P0_FIX_TASKS_20261219.md)修复真正中点插值、子集样本数/绝对值/∞胜率与门控分母，并新增公平数字自适应去噪。新结果见[修复轮报告](runs/robust_reference_p0fix_20261219/README.md)：T-corrected val K槽20.39 dB高于average19.60/legacy18.36，但val固定w仍=1，模拟反辅无正证据；val-OOF冻结的 D-select 把1 Mbps纯数字从raw29.04/中值27.39提高到**30.01 dB**，2–4 Mbps保持完整中值收益；主条件B3/B4=26.00仍强于H1 22.40与H4/H7 24.87。17/17验收通过。上一轮报告保留为历史归档。
>
> **2026-12-18 最新待办：** 上游已保存七组1–4 Mbps数字REDS接收数据（18.9万帧），低衰减观测无误码条件未重复存储；明确板卡时钟约束下五档模拟速率与数字码率的对应关系。下一轮冻结U1，优先在300 kSPS/90 dB使用真实3 Mbps参考帧进行完整视频对照、重新估流及槽级审计；既有GT参考结果保留。详见[真实数字参考帧任务书](docs/REAL_DIGITAL_REFERENCE_TASKS_20261218.md)。下方早期“当前最好结果”为历史实验记录，不替代U1或新任务。

从周期性干净 Key 帧恢复劣化 No-Key 帧的工程：把 NAFNet、B0/B1/B2/B4、
ReferenceWarpNet、多帧 `window` v1/v2/v3 和 `burst`/`burstk` 系列统一到一个
可复现实验入口中。

工程根目录：

```text
C:\baidunetdiskdownload\kfm_restore_baseline
```

## 先读哪里（2026-12-06 更新）

**当前主线是 `receivedImage` 实测模拟接收数据 + `burstk6` 多帧早融合，
不是下面第二节的 MetaIoT/window v3。** 旧线代码与结论完整保留，但其本地数据
（`data/metaiot_received_dataset`）已不存在，相关命令无法直接复跑。

| 你想了解 | 读 |
|---|---|
| 当前模型、协议、全部结果与负结果 | [`docs/ANALOG_ADAPTATION.md`](docs/ANALOG_ADAPTATION.md) |
| 当前磁盘上有什么、已删除什么、如何重建 | [`docs/CLEANUP_2026-12-06.md`](docs/CLEANUP_2026-12-06.md) |
| 文件职责与 Git 边界 | [`docs/FILE_GUIDE.md`](docs/FILE_GUIDE.md) |
| 当前目录布局 | [`docs/PROJECT_LAYOUT.md`](docs/PROJECT_LAYOUT.md) |
| 旧线（MetaIoT/window v3）研究总结 | [`docs/PROJECT_SUMMARY.md`](docs/PROJECT_SUMMARY.md)、[`docs/NETWORK_AND_RESULTS_SUMMARY.md`](docs/NETWORK_AND_RESULTS_SUMMARY.md) |

运行环境（旧文档里的 `C:\Users\ZY\Documents\Codex\...\python.exe` 已失效）：

```text
C:\Users\ZY\.conda\envs\kun\python.exe    # Python 3.12.13 / torch 2.11.0+cu128
```

## 当前主线详情：实测模拟接收数据（receivedImage）

`C:\baidunetdiskdownload\receivedImage` 是**实测模拟接收帧**（270 场景 × 100 帧 ×
320×240、5 档像素速率 100–500 kSPS、GOP 边界理想 GT Key）。协议、网络改动与完整
结果见 `docs/ANALOG_ADAPTATION.md`；入口为 `analog_data.py`、`analog_models.py`、
`build_analog_*.py`、`train_analog.py`、`evaluate_analog.py`、
`evaluate_analog_key_robustness.py`、`paired_analog.py` 和 `run_analog.ps1`
（全部模型从零训练，无预训练权重）。

**当前最好结果**：`burstk6` 多帧早融合（6 路预对齐邻居 + 2 个 clean Key，
base64 / 6.59 M，48k 步 + EMA + 4k SSIM 微调），seed 1234+2024 同配置集成：

| GOP | 五档平均 PSNR | 100 kSPS | 500 kSPS |
|---:|---:|---:|---:|
| 5 | **30.83 dB**（单模型 30.65） | 33.74 dB / SSIM 0.955 / Tier C 98.8% | 28.49 dB / SSIM 0.884 / Tier C 45.0% |
| 10 | **29.49 dB**（单模型 29.34） | 32.50 dB | 27.25 dB |

关键结论（细节见 `docs/ANALOG_ADAPTATION.md` §6）：五档速率由**一个模型**覆盖
（速率/版式条件化本身无收益，§6.2 负结果）；**多帧早融合**比门控融合 v3 高
+0.5～1.4 dB（§6.14）；GOP 每翻倍平均掉约 0.9 dB（§6.11）；邻居扩到 t±4/±5
只再 +0.05 dB，6 路已够用（§6.18）；容量是真实瓶颈（base32→48 +0.95 dB，
48→64 递减到 +0.29 dB，§6.16–6.17）；门控/对齐这条线已榨干（遮挡掩码 +0.03、
学习式流 −0.8、监督门控 −0.02、联合 flow −0.27 dB，§6.12–6.13）。

**Key 退化扫描（§6.21，当前最大软肋）**：测试时把 clean Key 依次加噪、量化、
块丢失、平移、旋转、遮挡（不重训）。GOP=10 平均 PSNR 从 29.02 掉到：35 dB 噪声
−0.66、30 dB 噪声 −1.58、1 px 平移 −0.75、块丢失 30% −2.45、遮挡 40% −1.87；
Key 质量 20 dB 时（24.04）已不如直接回退单帧先验。**系统门槛：Key 信道 ≥35 dB、
≥6 bit、块丢失 ≤5%、对齐 ≤1 px、遮挡 ≤10%**。

**Key 退化感知训练（§6.22，正结果）**：训练时按同一退化模型破坏 Key 后，
30 dB Key 噪声的损失从 **−1.58 收到 −0.30 dB**（25/20 dB 从 −3.1/−5.0 收到
−0.5/−0.9），块丢失 30% +1.88、遮挡 40% +0.94、Key=prior +0.74；代价是 clean Key
下 **−0.12（GOP=10）/ −0.30（GOP=5）dB**。GOP=5 + 30 dB Key 的 **29.80 dB** 已优于
GOP=10 + clean Key 的 29.02，即“密 Key + 鲁棒模型”能弥补 Key 信道质量。

**换一批发送端内容复验（§7，2026-12-07/08）**：同一套网络/协议在全新采集的 Xiph
CIF/SIF 数据（32 场景、17,294 帧、5 档速率）上复现。正式口径是**场景级 8 折交叉验证**
（每个场景恰好被留出测试一次，每折 26 训练/2 验证/4 测试、各自重训先验）：
单帧先验 **+2.44 ± 0.29 dB**、GOP=10 融合 **+4.20 ± 0.49**、GOP=5 融合
**+4.71 ± 0.32 dB**（总 +7.15，100 kSPS 32.86 dB / Tier C 93.5%）。8 折全为正，
逐场景增益从 +0.6（`football`，高运动）到 +6.7（`news`）。
单 split 的旧结果（先验 +2.17、融合 +6.00）偏乐观，已降级为参考口径。
Key 密度消融（§7.5）：同一批折只换 Key 密度，**训练密度几乎无关**（GOP=20/10/5
训练的模型在同一测试密度下只差 0.06–0.13 dB），而**测试密度**从 GOP=20 加密到
GOP=5 稳定涨 +0.55/+1.05 dB——训练一次 GOP=20 模型即可覆盖三档密度。
细节见 [`docs/ANALOG_ADAPTATION.md`](docs/ANALOG_ADAPTATION.md) §7。

## 历史主线：MetaIoT 数据（window v3，2026-12-02 口径）

> **本节及以下内容为旧线记录**，用于论文/汇报引用与复现历史结论。本地数据目录
> `data/metaiot_received_dataset` 已不存在；数字仍是当时在全帧 320×180、修正后
> manifest、2,430 个 No-Key 帧/条件上的正式结果。

旧线主模型是 **`window` v3**（预对齐参考 + 单帧修复先验 + 1/4+1/2+1/1 融合），
单帧基线为 **NAFNet**（1.67 M）；`window` v2 与 ReferenceWarpNet（warp v1/v2）为历史模型。

### 最终结果（八个条件，老师全部为 NAFNet）

| 条件 | 输入 | 单帧老师 | **window v3（最终）** | 增益 | SSIM | Tier A | Tier B | Tier C |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0 dB | 23.007 | NAFNet 31.895 | **33.399** | **+1.50** | 0.9601 | 4.8% | **89.8%** | **98.0%** |
| −10 dB | 23.043 | NAFNet 31.829 | **33.270** | **+1.44** | 0.9569 | 3.4% | **87.1%** | **97.1%** |
| −20 dB | 23.301 | NAFNet 31.868 | **33.390** | **+1.52** | 0.9588 | 4.2% | **88.1%** | **97.4%** |
| −40 dB | 23.235 | NAFNet 31.532 | **33.021** | **+1.49** | 0.9527 | 0.5% | **79.6%** | **97.4%** |
| −50 dB | 22.984 | NAFNet 29.845 | **31.793** | **+1.95** | 0.9381 | 0% | 40.3% | **95.3%** |
| −60 dB | 20.056 | NAFNet 27.213 | **29.635** | **+2.42** | 0.8975 | 0% | 4.1% | **56.6%** |
| −70 dB | 14.923 | NAFNet 23.132 | **25.514** | **+2.38** | 0.7896 | 0% | 0.3% | 6.3% |
| wireless | 20.042 | NAFNet 28.413 | **30.466** | **+2.05** | 0.9167 | 0% | 12.6% | **80.5%** |

Tier A = PSNR≥35 & SSIM≥0.98（近无损）；Tier B = ≥30 & ≥0.95（主机视觉）；
Tier C = ≥25 & ≥0.90（可接受）；均为逐帧判定。增益对同一份 NAFNet 老师，且在
**最终权重**上重做了配对 bootstrap（8 个 CI 全部高于 0，逐帧胜率 92.7%–99.8%）。

注：
- 七个条件的单帧老师均为 NAFNet 10k 步；wireless 为 NAFNet 20k。
- 八个条件全部完成序列级错配增强（`--ref-mismatch 0.15`）；整组参考不可信时的代价为
  **−1.04～−2.09 dB**（0/−10/−20 仅 1.04–1.09，wireless 1.75，−60 最大 2.09）。
- −60 dB 的最终值是 22k SSIM-heavy 模型（比 18k 版 +0.07 dB / +0.002 SSIM）；−70 dB 的
  同类微调**没有提升**（−0.12 dB），因此保留 18k 版——负结果记录在 v3 文档 §5.16。
- wireless 第二 seed（14k）为 **30.594 / 0.9207**，比 seed 1234 的 14k 高 **0.184 dB**；主表的 20k 延训 +0.06 落在种子噪声内，wireless 单模型水平为 **30.41–30.59**（v3 文档 §5.16.3）。双模型集成 **30.651 / Tier C 83.9% / Tier B 16.0%** 为可选部署形态。

### 历史：`window` v2（2026-11-27 口径，保留作为对照）

| 条件 | 输入 | N0 | NAFNet | Warp v2 | Window v2 | Window − NAFNet | Tier C（N0 / NAFNet / Window） |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 dB | 23.007 | 30.955 | — | —（N1：31.117） | — | — | 96.6% / — / — |
| −40 dB | 23.235 | 30.351 | **31.532** | — | 30.786 | −0.746 | 90.3% / **96.0%** / 90.4% |
| −50 dB | 22.984 | 29.356 | **29.845** | 29.510 | 29.613 | −0.232 | 40.0% / **70.5%** / 63.5% |
| −60 dB | 20.056 | 26.944 | 27.213 | 27.188 | **27.492** | +0.279 | 0.08% / 0.16% / **3.54%** |
| wireless | 20.042 | 27.785 | 28.413 | 27.992 | **28.919** | **+0.506** | 0.29% / 15.8% / **30.3%** |
| −70 dB | 14.923 | 23.051 | 23.132 | 24.314 | **24.818** | **+1.686** | 0.00% / 0.00% / **0.49%** |

### 四条必须一起读的结论

1. **参考增益随损伤加重总体上升**：+1.44（−10 dB）→ +1.49（−40）→ +1.95（−50）
   → +2.42（−60）→ +2.38（−70）dB，八条件均值 **+1.85**；−70 与 −60 基本持平。
   旧结论“参考只在 <21 dB 有用”是对齐缺陷，已被预对齐推翻。
2. **Tier C 已在 7/8 个条件上大面积达标**（6.3%～98.0%），Tier B 覆盖 0.3%～89.8%
   （0 dB 89.8%、−40 dB 79.6%、−50 dB 40.3%）；硬瓶颈只在 −60/−70 的 SSIM。
3. **轻损伤区间不再依赖“弱老师”**：换 NAFNet 做先验后，0/−10/−20 dB 相对强单帧基线
   仍有 +1.44～+1.52 dB，且 SSIM 同步更高。
4. **序列级错配已修复**：全部八条件都做了 `--ref-mismatch` 增强，整组参考不可信时的
   代价从 −3.56 dB 降到 **−1.04～−2.09 dB**。

## 2026-11-25 协议修正（历史口径：Warp 时代）

> 本节及以下"已完成的正式运行"保留 2026-11-07～11-27 的历史数字（含 128 裁剪与
> Warp 时代全帧），用于记录协议修正与旧口径复现；当前结论请以上一节为准。

manifest 的尾部 Key 规则曾被修正：旧规则把 `frame 99` 当作尾部帧的"未来 Key"，
在 `key_source=clean` 下等于**把干净标签当参考帧**喂给模型。修正后尾部帧
`next_key_valid=0`、`next_key` 回退到最后一个真实 Key。详见：

```text
docs/NETWORK_AND_RESULTS_SUMMARY.md # 网络搭建 / 训练 / 结果 / 结论 总汇总（建议先读）
docs/PROTOCOL_FIX_2026-11-25.md     # 修正内容、逐帧影响、旧数字复现方式
docs/KEY_CEILING_AND_FULL_FRAME_2026-11-25.md   # Key 天花板、分桶、全帧评估
docs/FIDELITY_REPORT_2026-11-25.md  # 修复帧 vs 原始帧的保真度差距与可接受性判定
docs/HEADROOM_2026-11-25.md         # 还能提升多少：各杠杆实测与可达性判定
docs/WINDOW_PROTOTYPE_2026-11-25.md  # 多帧窗口原型 v1 的实测结果（−70/−60 dB）
docs/WINDOW_PROTOTYPE_V2_2026-11-26.md # 多帧原型 v2：修复邻居 + 可标定门控（wireless +1.14 dB vs N0、+0.51 dB vs NAFNet，Tier C 30.3%）
docs/QUALITY_ROUTING_2026-11-27.md   # 按观测质量路由的实测：+0.49 dB vs NAFNet、等价逐条件最优
```

修正后的主结果（测试集 No-Key，2,430 帧/条件，**128×128 中心裁剪**）：

| 条件 | 输入 | N0 | NAFNet | Warp v1(10k) | Warp v2(20k) | Warp v2 − N0 |
|---|---:|---:|---:|---:|---:|---:|
| 0 dB | 22.667 | 31.148 | — | — | — | （N1：31.170，+0.021） |
| −50 dB | 22.699 | 29.107 | — | 29.142 | — | +0.035 |
| −60 dB | 19.840 | 26.449 | 26.627 | 26.402 | 26.666 | +0.217 |
| −70 dB | 14.797 | 22.434 | 22.425 | 23.286 | **23.693** | **+1.259** |
| wireless | 19.931 | 27.412 | — | 27.600 | — | +0.188 |

同一批 checkpoint 的**全帧（320×180）**结果：

| 条件 | 输入 | N0 | NAFNet | Warp | Warp − N0 |
|---|---:|---:|---:|---:|---:|
| 0 dB | 23.007 | 30.955 | — | 31.117（N1） | +0.162 |
| −50 dB | 22.984 | 29.356 | — | 29.510 | +0.154 |
| −60 dB | 20.056 | 26.944 | 27.213 | 27.188 | +0.244 |
| −70 dB | 14.923 | 23.051 | 23.132 | **24.314** | **+1.263** |
| wireless | 20.042 | 27.785 | — | 27.992 | +0.208 |

三条必须一起读的结论：

1. **Key 增益由"参考是否可用"决定，而不是由条件名称决定。** Clean Key 直接当作
   恢复结果时的 PSNR 恒为 17.47 dB（Key 与目标相隔约 10 帧）；只有 −70 dB 的输入
   （14.92 dB）低于该值，其余条件都高于它。参考净余量 −70 dB 为 +2.55 dB，
   −60 dB/wireless 约 −2.6 dB，0/−50 dB 约 −5.5 dB —— 与实测增益的量级一一对应。
2. **中心裁剪低估轻损伤条件的增益**：0 dB 从 +0.021 变为 +0.162 dB，−50 dB 从
   +0.035 变为 +0.154 dB；−70 dB 不受影响（+1.259 vs +1.263 dB）。
3. **−60 dB 不能声称优于 NAFNet**：全帧下 NAFNet（27.213）略高于 Warp v2
   （27.188）。可靠表述是"Warp 相对 N0 稳定 +0.24 dB，与强单帧 baseline 相当"。

**从下一节开始的历史章节保留 2026-11-07～11-09 的旧口径数字**（旧 manifest、
128 裁剪、3 尺度算术平均 MS-SSIM）。旧数字可用
`--metadata-dir data/metaiot_received_dataset/metadata_legacy` 完整复现。

配对 bootstrap（5,000 次，同一批 2,430 帧）在修正 manifest 上的结果：

| 条件（对比） | ΔPSNR | 95% CI | PSNR 获益率 | ΔSSIM | ΔMS-SSIM(std) |
|---|---:|---|---:|---:|---:|
| −70 dB（Warp v2 − N0） | **+1.259** | [+1.194, +1.325] | 83.7% | +0.0695 | +0.0529 |
| −60 dB（Warp v2 − N0） | +0.217 | [+0.206, +0.229] | 81.1% | +0.0076 | +0.0052 |
| wireless（Warp v1 − N0） | +0.188 | [+0.177, +0.199] | 78.9% | +0.0064 | +0.0047 |
| −50 dB（Warp v1 − N0） | +0.035 | [+0.018, +0.053] | 51.3% | +0.0022 | +0.0013 |
| 0 dB（N1 − N0） | +0.021 | [+0.001, +0.042] | **37.9%** | +0.0025 | +0.0018 |

注意 0 dB 一行的 PSNR 获益率只有 37.9%（低于 50%）：均值微正来自少数大幅获益帧，
**典型帧其实略有下降**；SSIM 获益率 54.6% 说明它用 PSNR 换结构相似度。−50 dB 的
获益率刚过 50%，同属"统计显著但实际意义有限"。

随机种子方差（`run_seed_variance.ps1`，种子 2024 对 −70 dB 完整复现两阶段 20k）：

| 协议 | 种子 1234 | 种子 2024 | 两 seed 极差 |
|---|---:|---:|---:|
| −70 dB，裁剪，增益 | +1.2593 dB | +1.2484 dB | 0.0109 dB |
| −70 dB，全帧，增益 | +1.2628 dB | +1.2551 dB | 0.0077 dB |
| −70 dB，裁剪，10k 增益 | +0.8520 dB | +0.8574 dB | 0.0054 dB |

种子间极差约 0.01 dB，相当于 1.25 dB 效应量的 0.8%，因此该结论不是单种子的偶然解。
`−60 dB` 的种子已排队（`.\run_seed_variance.ps1 -Conditions -60dB -Seeds 2024`），
详见 `docs/SEED_VARIANCE_2026-11-25.md`，汇总文件：

```text
runs/seed_variance_2026_11_25/seed_variance_summary.json
```


## 模型变体

| 名称 | 结构 |
|---|---|
| `nafnet` | 灰度轻量 NAFNet，纯当前 No-Key 帧去噪 |
| `b0` | 当前接收帧单帧恢复（= N0 基线） |
| `b1` | 当前帧与前后关键帧输入拼接 |
| `b2` | 双向关键帧记忆，无元数据门控 |
| `b3` | B2 + 元数据门控 + confidence/uncertainty heads |
| `b4` | B3 + 1/2、1/4 尺度残差特征对齐（= N1 / `ref`，已停止使用） |
| `warp` | ReferenceWarpNet：1/2、1/4 尺度 flow/offset warp + 门控记忆融合（早期主模型） |
| `window` v1 | 4 个接收邻居 + 2 个 Clean-Key = 6 参考；共享参考编码器 + 逐像素 softmax 门控（已被 v2 取代） |
| `window` v2 | v1 + 修复邻居（两遍推理）+ 可标定证据门控（相似度/分歧/方差）+ 1/2 尺度融合（历史，被 v3 取代，2.80 M） |
| `window` v3 | 预对齐参考（离线 Farneback）+ 单帧修复先验 + 1/4、1/2、1/1 残差对齐与融合 + 光度置信门控（**当前主模型**） |

## 先做数据校验

```powershell
& 'C:\Users\ZY\.conda\envs\kun\python.exe' `
  '.\validate_manifest.py' `
  --data-root 'data/metaiot_received_dataset'
```

## 只做一次显存 dry-run

该命令执行一个 batch 的 forward/backward，不进入训练循环，也不保存 checkpoint：

```powershell
& 'C:\Users\ZY\.conda\envs\kun\python.exe' `
  '.\dryrun_memory.py' `
  --data-root 'data/metaiot_received_dataset' `
  --model b2 `
  --condition 0dB `
  --batch-size 4 `
  --crop-size 128
```

## 训练入口

只有 dry-run 和数据检查通过后再运行：

```powershell
& 'C:\Users\ZY\.conda\envs\kun\python.exe' `
  '.\train.py' `
  --data-root 'data/metaiot_received_dataset' `
  --model b0 `
  --condition 0dB `
  --steps 10000 `
  --batch-size 4 `
  --crop-size 128 `
  --out '.\runs\b0_0dB'
```

训练所有退化条件时，将 `--condition 0dB` 改为 `--condition all`。

## 评估入口

```powershell
& 'C:\Users\ZY\.conda\envs\kun\python.exe' `
  '.\evaluate.py' `
  --data-root 'data/metaiot_received_dataset' `
  --checkpoint '.\runs\b0_0dB\last.pt' `
  --model b0 `
  --split test `
  --out '.\runs\b0_0dB\test_metrics.json'
```

评估结果按 condition 和 key/non-key 分组输出 PSNR、MAE 样本统计。

NAFNet baseline 的结构、运行命令和 -70 dB 对比结果见：

```text
docs/NAFNET_BASELINE.md
```

-70dB 权重跨条件直接测试结果见：

```text
runs/cross_condition_transfer_neg70/summary.json
```

## 当前边界

- Key 选择仍是固定 GOP 规则（`is_key = frame % gop == 0`），没有做自适应 Key 选择；
- 主协议只用 `clean/` 中的无损 Key 作为参考，同条件的接收帧不当参考；
- `window` v2/v3 的邻居都来自"两遍推理"：先用已训好的单帧模型（warp 或 NAFNet）跑一遍
  `build_restored_cache.py` 生成修复缓存（Key 帧保持 clean 原图）；v3 另外用
  `build_warped_reference_cache.py` 把参考预对齐到目标坐标，再训练融合网络；
- 主指标只统计 `is_key=false`，采用全帧 320×180；128×128 中心裁剪只作历史对照；
- 0 dB、−10 dB、−20 dB 的正式结果只来自 v3（NAFNet 先验）；v2 时代这三个条件没有
  训练结果，历史 v2 表在此为空；
- GOP=5/20 的 Warp 旧 checkpoint 仍是"旧 manifest 训练 + 新 manifest 评测"的混合口径；
  干净口径的 Warp 重训已完成（+1.675 / +0.969 / +0.203 dB，见
  `docs/GOP_RETRAIN_2026-11-27.md`），但 v3 尚未在 GOP=5/20 上重训。

## 已完成的工程验证

- 全量 manifest 校验：216,000 条记录，缺失文件 0，train/val/test 序列交集 0；
- 尾部 Key 泄漏已修正：`non_key_self_reference=0`、`key_index_off_gop_grid=0`、
  尾部帧 `next_key_valid=0`；
- `selftest.py` 18 项自检通过（裁剪/全帧、SSIM 与 MS-SSIM 数值性质、模型前向形状、
  manifest 泄漏与 Key 网格、数据集样本形状）；
- B0、B1、B2、B4 的 `batch=4, crop=128` forward/backward dry-run 均通过，
  输出形状 `[4, 1, 128, 128]`；B1 仅有 dry-run、B3 未训练，两者都没有正式结果；
- 参数量：B0 1.24 M、B2 3.46 M、B4 3.46 M、NAFNet 1.67 M、Warp 3.10 M、
  `window` v1 2.64 M、`window` v2 2.80 M；
- 已完成正式训练：B0/B2/B4（0 dB）、N0（0/−40/−50/−60/−70/wireless）、N1（0 dB）、
  NAFNet（0/−10/−20/−40/−50/−60/−70/wireless）、Warp v1/v2、`window` v1/v2/v3；
- `evaluate.py` / `evaluate_window.py` 支持全帧（`--crop-size 0`）、逐帧样本导出与
  Tier A/B/C 通过率；`paired_significance.py` 提供配对 bootstrap 与逐帧胜率。

## 数据吞吐优化

逐文件读取会让小模型等待 PNG/BMP 解码。工程支持两级优化：

1. 普通路径使用进程内解码缓存、persistent workers 和 prefetch；
2. 对训练条件生成 NumPy memmap 数组，按 `[sequence, frame, H, W]` 直接切片。

生成 0dB 数组缓存：

```powershell
& 'C:\Users\ZY\.conda\envs\kun\python.exe' `
  '.\build_array_cache.py' `
  --data-root 'data/metaiot_received_dataset' `
  --cache-root './data/array_cache_0dB' `
  --conditions 0dB
```

## 已完成的正式运行

### B0 单帧基线

输出目录：

```text
runs\b0_0dB_optimized
```

配置为 `0dB / 10,000 steps / batch=16 / workers=4`。启用解码缓存、跳过 B0 不使用的关键帧读取后，GPU 利用率约为 75%～87%，吞吐约 760 images/s。

0dB 测试集结果：

```text
输入接收帧 PSNR：约 22.67 dB
B0 non-key PSNR：31.17 dB
B0 key PSNR：30.93 dB
```

### B2 双向关键帧记忆

输出目录：

```text
runs\b2_0dB_arraycache
```

配置为 `0dB / 10,000 steps / batch=16 / workers=4`，使用 clean/0dB memmap。训练阶段 GPU 利用率约为 84%～92%，吞吐约 350～362 images/s。

0dB 测试集结果：

```text
输入接收帧 PSNR：约 22.67 dB
B2 non-key PSNR：31.29 dB
B2 key PSNR：31.10 dB
```

当前 B2 相对 B0 的提升较小，说明还需要继续训练或进入 B3 元数据门控、B4 残差对齐阶段，不能据此宣称关键帧机制已经充分发挥作用。

### B4 GPU-side metadata + feature alignment + uncertainty

> **实验语义说明（2026-11-07 修正）**：当前 MetaIoT manifest 的
> `prev_key_path/next_key_path` 指向 `noisy/<condition>/...`，因此本节 B4
> 实际测的是“退化 Key 辅助恢复”，不是“无损 Key 辅助恢复”。此前输出的
> key PSNR 不应作为模型收益指标，正式比较应只统计独立 No-Key 测试集。
> 修正后的数据接口、网络和指标协议见下文 "修正协议：N0 No-Key 与 N1 Clean-Key"、
> `docs/PROTOCOL_FIX_2026-11-25.md` 与
> `docs/KEY_CEILING_AND_FULL_FRAME_2026-11-25.md`。

输出目录：

```text
runs\b4_0dB_gpu_diff_v2
```

配置为 `0dB / 10,000 steps / batch=16 / workers=4`，使用 0dB clean/noisy
memmap。关键帧差分元数据在 batch 传到 GPU 后计算，避免 DataLoader 逐样本计算
成为瓶颈。训练吞吐从约 317 images/s 提升到约 323 images/s；`nvidia-smi dmon`
连续采样显示 SM 利用率约为 87%～92%，因此当前数据管线已经能够稳定供给 GPU。

最佳验证 checkpoint 的 0dB 测试结果如下：

```text
输入接收帧 PSNR：约 22.67 dB
B4 key PSNR：    31.15 dB
B4 non-key PSNR：31.52 dB
```

### 修正协议：N0 No-Key 与 N1 Clean-Key

2026-11-07 起，正式比较只统计 `is_key=false` 的 No-Key 帧。训练集和验证集
过滤 Key 帧，N0 与 N1 使用相同的 0 dB 数据划分、裁剪、batch、步数和损失。
N1 的前后 Key 通过 `key_source=clean` 从 `clean/` 按 Key 索引读取。

N0 输出目录：

```text
runs\n0_0dB_nonkey_v2
```

N1 输出目录：

```text
runs\n1_0dB_cleankey_v1
```

0 dB 测试集只有 2,430 个 No-Key 帧：

| 模型 | PSNR | SSIM | MS-SSIM | MAE |
|---|---:|---:|---:|---:|
| 输入 No-Key | 22.667 dB | 0.70218 | 0.82819 | 0.05476 |
| N0 No-Key | 31.148 dB | 0.93978 | 0.96943 | 0.01881 |
| N1 Clean-Key | 31.174 dB | 0.94238 | 0.97131 | 0.01898 |

Clean-Key 相对独立 No-Key 重训练的增益为：

```text
PSNR：    +0.025 dB
SSIM：    +0.00259
MS-SSIM： +0.00189
```

这说明当前轻量 B4/`ref` 融合结构在 0 dB、GOP10 数据上的 Key 利用率仍然很低。
它已经通过了数据语义修正，但还不足以证明 Key memory 能显著改善恢复。下一步
应优先做显式运动匹配/warp、错误 Key 失效矩阵和按运动强度分组的指标，而不是
继续增加普通卷积层数。

完整对比结果：

```text
runs\corrected_comparison_0dB.json
```

逐条件的 No-Key 损伤程度与 clean Key 时序可匹配性分析：

```text
runs\condition_reference_analysis_test.json
```

该分析显示 `-50dB` 的输入 PSNR 与 0dB 接近，而 `-70dB` 和 wireless 才是当前
测试集中的重损伤条件。后续实验已转向显式多尺度 flow/offset warp，并在
`-70dB`、wireless 和 `-50dB` 上分别训练 No-Key 与 ReferenceWarpNet。

对应文件：

```text
runs\b4_0dB_gpu_diff_v2\best.pt
runs\b4_0dB_gpu_diff_v2\last.pt
runs\b4_0dB_gpu_diff_v2\test_0dB_metrics_best.json
runs\b4_0dB_gpu_diff_v2\test_0dB_metrics.json
```

与同一测试集的 B0/B2 相比，B4 最佳 checkpoint 的 non-key PSNR
较 B0 提升约 0.35 dB、较 B2 提升约 0.23 dB；key PSNR 与 B2 接近，
说明当前收益主要来自对非关键帧的时序恢复，后续应重点做关键帧利用率
和跨退化条件泛化的消融实验。

GPU 监控脚本：

```text
monitor_gpu.ps1
```

可在训练时另开 PowerShell 记录：

```powershell
.\monitor_gpu.ps1 -Seconds 600 -Output .\runs\gpu_monitor.csv
```

## ReferenceWarpNet 三条件正式对比

本轮实验严格只统计测试集中的 No-Key 帧。N0 是独立训练的单帧 No-Key
模型，Warp 是使用 `clean/` 中前后无损 Key 的显式多尺度 flow/offset warp
模型；两者都使用相同的 2,430 个 No-Key 测试样本。Key 帧不经过恢复头，也不
参与主指标平均。

| 条件 | 输入 PSNR | N0 PSNR | Warp PSNR | Key 增益 | N0 SSIM | Warp SSIM | N0 MS-SSIM | Warp MS-SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| -50dB | 22.699 | 29.107 | 29.142 | +0.035 | 0.89929 | 0.90150 | 0.94941 | 0.95069 |
| -70dB | 14.797 | 22.434 | 23.373 | **+0.939** | 0.65362 | 0.70322 | 0.78444 | 0.82272 |
| wireless | 19.931 | 27.412 | 27.604 | +0.192 | 0.85746 | 0.86386 | 0.92576 | 0.93048 |

结果文件：

```text
runs\warp_severe_comparison.json
```

三组结果支持以下判断：

1. `-70dB` 是当前最能体现无损 Key 价值的条件。Warp 相对独立 N0 提升
   0.939 dB PSNR、0.04961 SSIM、0.03828 MS-SSIM，MAE 下降 0.00821。
2. `wireless` 也有稳定收益，提升 0.192 dB PSNR、0.00640 SSIM 和
   0.00471 MS-SSIM。
3. `-50dB` 的收益只有 0.035 dB，说明当前数据中的 `-50dB` 观测损伤并不比
   wireless 或 `-70dB` 更严重，不能仅凭条件名称预期更大 Key 增益。

本轮训练输出：

```text
runs\n0_neg50_nonkey_v1
runs\warp_neg50_cleankey_v1
runs\n0_neg70_nonkey_v1
runs\warp_neg70_cleankey_v1
runs\n0_wireless_nonkey_v1
runs\warp_wireless_cleankey_v1
```

wireless Warp 的最终训练步数为 10,000，吞吐约 300 images/s；最终验证指标为
29.517 dB PSNR、0.87438 SSIM、0.93213 MS-SSIM。测试时使用最佳验证
checkpoint，避免把最后一步的轻微波动当作最终模型质量。

## -70dB 第二阶段训练与配对显著性检验

由于第一阶段在 -70dB 上已经观察到稳定增益，第二阶段从
`runs\warp_neg70_cleankey_v1\best.pt` 继续训练到总计 20,000 steps，学习率降为
`1e-4`，输出目录为：

```text
runs\warp_neg70_cleankey_v2_20k
```

第二阶段最佳 checkpoint 的测试结果为：

```text
Warp v1 PSNR：23.373 dB
Warp v2 PSNR：23.802 dB
N0 PSNR：     22.434 dB
```

因此 v2 相对独立 N0 的增益达到：

```text
PSNR：    +1.368 dB
SSIM：    +0.07396
MS-SSIM： +0.05613
MAE：     -0.01113
```

配对 bootstrap 检验在同一组 2,430 个 No-Key 测试帧上进行。v2 相对 N0 的
PSNR 增益 95% 置信区间为 `[+1.302, +1.435] dB`，SSIM 区间为
`[+0.07117, +0.07681]`，MS-SSIM 区间为 `[+0.05384, +0.05855]`；三者
均完全高于 0。PSNR 逐帧获益率为 85.80%，SSIM 获益率为 93.99%，
MS-SSIM 获益率为 93.21%。

配对检验文件：

```text
runs\paired_significance_neg50.json
runs\paired_significance_neg70.json
runs\paired_significance_wireless.json
runs\paired_significance_neg70_v2.json
```

这说明当前显式 Key 对齐结构的收益具有统计稳定性，且在更严重损伤的
-70dB 条件下，继续训练能够进一步扩大结构恢复收益。

## Key 像素错误鲁棒性测试

按照系统实际约束，只测试 Key 帧中少量像素值被错误替换的情况，不测试缺失、
错序列、前后交换或空间错位。测试直接使用已经训练好的 checkpoint，在推理时
对前后 Clean-Key 的独立像素按比例替换为随机 `[0, 1]` 值，不重新训练模型。

测试比例为 0.1%、0.5%、1% 和 2%，结果文件为：

```text
runs\key_pixel_robustness_neg50_v1.json
runs\key_pixel_robustness_neg70_v2.json
runs\key_pixel_robustness_wireless_v1.json
```

2% 像素错误时相对干净 Key 的变化如下：

| 条件 / 模型 | PSNR 变化 | SSIM 变化 | MS-SSIM 变化 | MAE 变化 |
|---|---:|---:|---:|---:|
| -50dB / Warp v1 | +0.00024 dB | +0.000004 | +0.000003 | -0.0000004 |
| -70dB / Warp v2 | -0.14400 dB | -0.00959 | -0.00601 | +0.00103 |
| wireless / Warp v1 | +0.00091 dB | +0.000002 | +0.000003 | -0.0000030 |

这些结果表明，少量独立像素错误不会破坏 Key 参考分支。即使在最依赖 Key 的
-70dB 条件下，2% 像素错误仍然保留了绝大部分恢复收益；-50dB 和 wireless
的变化低于当前测试噪声水平。当前模型不需要为少量 Key 像素错误单独重新训练。

## 不同 GOP 的性能

> **2026-11-27 已改为干净口径**：三个 GOP 各自在修正 manifest 上重训（10k 步、全量
> 验证、全帧），增益为 **+1.675 / +0.969 / +0.203 dB**（GOP 5/10/20）。下面两张表是
> 旧混合口径（旧 manifest 训练、128 裁剪），只作历史对照；详见
> `docs/GOP_RETRAIN_2026-11-27.md`。

为评估 Key 间隔影响，工程生成了 GOP=5 和 GOP=20 的 metadata 视图，图像和
memmap 数据保持不变。Warp 在 -70dB 条件下分别独立训练 10,000 steps；N0
使用同一个已训练 checkpoint，但在每个 GOP 对应的 No-Key 测试子集上重新评估，
因此比较是配对的。

| GOP | 每 100 帧 Key 数 | No-Key 测试数 | N0 PSNR | Warp PSNR | Key 增益 | SSIM 增益 | MS-SSIM 增益 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 20 | 2,160 | 22.438 | 24.335 | **+1.897 dB** | +0.09719 | +0.06989 |
| 10 | 10 | 2,430 | 22.434 | 23.373 | +0.939 dB | +0.04961 | +0.03828 |
| 20 | 5 | 2,565 | 22.440 | 23.047 | +0.607 dB | +0.03627 | +0.02842 |

配对 PSNR bootstrap 95% 置信区间为：

```text
GOP=5：  [+1.804, +1.991] dB
GOP=10： [+0.882, +0.996] dB
GOP=20： [+0.563, +0.651] dB
```

结果说明 GOP 越小，Key 越密集，当前 Warp 越容易获得有效的前后内容补全；
GOP 越大，参考间隔和运动差异增加，收益下降，但 GOP=20 仍保持显著正收益。

对应训练目录和汇总结果：

```text
runs\warp_gop5_neg70_v1
runs\warp_gop20_neg70_v1
runs\gop_comparison_neg70.json
runs\paired_significance_gop5_neg70.json
runs\paired_significance_gop20_neg70.json
```

### -60dB 跨 GOP 直接迁移

固定使用 `runs\warp_neg70_cleankey_v2_20k\best.pt`，不重新训练，在 `-60dB`
测试集上分别使用 GOP=5、10、20 的 metadata 视图测试 Warp：

| GOP | No-Key 测试数 | 输入 PSNR | Warp PSNR | PSNR 增益 |
|---:|---:|---:|---:|---:|
| 5 | 2,160 | 19.836 | 23.977 | **+4.142 dB** |
| 10 | 2,430 | 19.840 | 23.497 | **+3.657 dB** |
| 20 | 2,565 | 19.844 | 23.168 | **+3.324 dB** |

三个 GOP 都保持明显正收益，且 GOP 越小收益越大。逐项结果和协议记录在：

```text
runs\cross_condition_transfer_neg70\warp_on_neg60_gop5.json
runs\cross_condition_transfer_neg70\warp_on_neg60_gop10.json
runs\cross_condition_transfer_neg70\warp_on_neg60_gop20.json
runs\cross_condition_transfer_neg70\warp_neg70_on_neg60_gop_comparison.json
```

### -60dB 条件匹配训练

为排除 `-70dB` 权重跨条件迁移造成的单帧基线失配，进一步在 `-60dB` 上分别
训练 N0、NAFNet 和 Warp，三者均为 10,000 steps、GOP=10、No-Key-only：

| 模型 | PSNR | SSIM | MS-SSIM | MAE |
|---|---:|---:|---:|---:|
| N0 | 26.449 | 0.81728 | 0.90407 | 0.03378 |
| NAFNet | **26.627** | **0.82388** | **0.90884** | **0.03284** |
| Warp | 26.402 | 0.81678 | 0.90371 | 0.03377 |

当前 10,000-step Warp 相对 N0 的 PSNR 差异为 `-0.0465 dB`，说明 `-60dB`
条件匹配训练下尚未观察到稳定的 Clean-Key 额外收益。完整汇总见：

```text
runs\neg60_three_model_comparison.json
runs\paired_significance_neg60_v1.json
```

从 Warp v1 的最佳 checkpoint 继续训练到 20,000 steps、学习率降为 `1e-4` 后，
Warp v2 在完整测试集上达到 26.666 dB，相对 N0 提升 `+0.217 dB`，95% CI 为
`[+0.206, +0.229] dB`。因此 `-60dB` 上的关键帧收益需要足够训练步数才能稳定出现。

```text
runs\warp_neg60_cleankey_v2_20k
runs\neg60_three_model_comparison_v2.json
runs\paired_significance_neg60_v2.json
```






