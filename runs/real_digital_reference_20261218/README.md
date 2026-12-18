# 2026-12-18 真实数字参考帧恢复与系统对照（feat/analog-v3）

任务书：[`docs/REAL_DIGITAL_REFERENCE_TASKS_20261218.md`](../../docs/REAL_DIGITAL_REFERENCE_TASKS_20261218.md)
基线：[`f9cecb9`](https://github.com/RBzhang/hybrid_compansation/tree/f9cecb93b6c0c4271701ab45b54591e34e634d1c)。
本目录是新增输出；旧权重、旧先验、旧缓存、旧结果与上游 `receivedImage` 原始数据均未改动。
原始数字数据（只读）：`C:\baidunetdiskdownload\digital_REDS\digital_*`；GT：`C:\baidunetdiskdownload\receivedImage\GT_320x240`。

## 0. 完成状态（逐项）

| 项 | 状态 | 证据 / 说明 |
|---|---|---|
| P0-A 导入真实数字源 + 源审计 | **pass** | `source_manifest.csv.gz`（189,000 BMP+JSON、SHA-256）、`audit/source_audit.json`、`audit/source_metrics_test.csv`、`audit/source_metrics_all270.csv` |
| P0-A 缓存隔离、无泄漏、槽级审计 | **pass** | `audit/slot_audit.csv.gz`、`audit/tests.log`（**12/12 PASS**）、`audit/asset_hashes.json` |
| P0-B 主条件 90 dB：att_r300_a090 + 实测 3 Mbps/90 dB，L=10 | **pass** | `full_video.csv`、`per_frame.csv.gz`、`paired_ci.csv`（§4） |
| P0-B 相同权重 L=5/20 | **pass** | §4.2、§4.5；参考数 540/270/135，非参考 2160/2430/2565 |
| 1/2 Mbps（90 dB）参考设计点（L=10） | **pass** | §4.4；不是"同速率"配对，是不同数字速率的参考设计点 |
| 4 Mbps（90 dB）压力诊断（L=10） | **pass** | §4.4、§6 |
| 真实参考相对理想参考的质量损失、Hybrid 增益、配对 CI、逐场景胜率 | **pass** | `paired_ci.csv`、§4.3 |
| 公共目标跨 L 对比 | **pass** | `common_targets.csv`、§4.5 |
| 参考质量 / 行同步诊断分层 | **pass** | `reference_quality_strata.csv`、`hybrid_strata.csv`、§4.6 |
| 图与定性（中位 / 低收益 / 同步异常 + ROI） | **pass** | `figures/F-RD1…F-RD5`、`figure_index.csv`、`figures/captions.md` |
| 85 dB 三组数字（2/3/4 Mbps，85 dB） | **部分**：只做源审计与纯数字质量（§1.2）；**未做 Hybrid**（无 85 dB 模拟条件，按任务书不得用 90/80 dB 模拟帧冒充） | `audit/source_metrics_test.csv` 的 85 dB 行 |
| P1 新采集 / 接收分析依赖（85 dB 模拟等） | **deferred**（不在本仓库实施硬件采集） | 任务书 §4 |
| P1/P2 可靠性门控 / SFP 回退 / 学习式去噪 | **deferred**：真实参考未使非参考目标 PRAF 低于 SFP（所有配对差 >0）；完整视频在 L=5 与 4 Mbps/90 低于 SFP，原因在参考槽自身像素质量，见 §6 | §6 |
| `observed_error_free_gt_proxy` | 未使用：本任务实测 90 dB 七组中与 GT 完全一致的帧为 **0**，未触发"观测无误码"条件 | `audit/tests.log` T3 |

## 1. 数据源与审计（P0-A）

### 1.1 目录与结构

`digital_REDS/digital_{1,2,3,4}Mbps_{85,90}dB`（4 Mbps/85 dB 目录名无 dB 后缀，已按实际名读取），
每个 270 场景 × 100 帧。共 189,000 个 BMP + 189,000 个 JSON；逐文件 SHA-256、路径、大小、
`bit_rate`、`frame_correlation`、`filled_rows/pixels`、`predicted_rows_n`、`row_sync_ok_false_n` 等见
`source_manifest.csv.gz`。

`audit/source_audit.json` 逐条件结果：全部 27,000 帧；**missing BMP/JSON = 0、坏 BMP 头 = 0、
尺寸错 = 0、重复 BMP 哈希 = 0**；BMP 320×240、8-bit 灰度、无压缩；JSON `width/height` 一致；
`row_sync_ok`/`row_correlations` 等行数组长度均为 240；`filled_rows` 全为 240；`crc_present=false`
（原报告口径：无 CRC，仅成功保存帧，不报告 BER/PER）；JSON 无补采/来源标记字段（全部按原始接收帧）。
各条件 `bit_rate` 与目录名一致（1/2/3/4 Mbps）；`sample_rate` = 5/10/15/20 MHz（表下）。

| 条件目录 | 标称码率 Mbps | A (dB) | 帧数 | bit_rate (Hz) | sample_rate (Hz) | 帧长 (s) |
|---|---:|---:|---:|---:|---:|---:|
| digital_1Mbps_90dB | 1 | 90 | 27,000 | 1,000,000 | 5,000,000 | 0.6144 |
| digital_2Mbps_85dB | 2 | 85 | 27,000 | 2,000,000 | 10,000,000 | 0.3072 |
| digital_2Mbps_90dB | 2 | 90 | 27,000 | 2,000,000 | 10,000,000 | 0.3072 |
| digital_3Mbps_85dB | 3 | 85 | 27,000 | 3,000,000 | 15,000,000 | 0.2048 |
| digital_3Mbps_90dB | 3 | 90 | 27,000 | 3,000,000 | 15,000,000 | 0.2048 |
| digital_4Mbps_85 | 4 | 85 | 27,000 | 4,000,000 | 20,000,000 | 0.1536 |
| digital_4Mbps_90dB | 4 | 90 | 27,000 | 4,000,000 | 20,000,000 | 0.1536 |

帧长 = 320×240×8 bit / bit_rate = 614,400 bit / bit_rate。模拟 300 kSPS 8-bit 等效载荷
2.4 Mbps、帧长 0.256 s（76,800 像素 / 300,000 像素每秒）；两者帧长/时长不同，不是等空口时长。
硬件受限的速率映射（任务书 §1.2）：100→0.8 Mbps 对 1 Mbps（+25%）、200→1.6 对 2（+25%）、
300→2.4 对 3（+25%）、400→3.2 对 4（+25%）、500→4.0 对 4（0%）。**主配对 300 kSPS ↔ 3 Mbps
（标称有效载荷速率差 +25%）**；400/500 共享同一 4 Mbps 数字图像，不视为独立采集；本轮的 4 Mbps/90
是压力诊断设计点。数值是未压缩载荷定义，不是实际空口占用、功耗或交付率。

### 1.2 测试场景（243–269）的实测数字参考质量（7×7 valid-window SSIM）

口径与上游一致（逐帧 PSNR 算术均值；7×7 valid 窗口 SSIM；比特差异 = BMP 与 GT 按位异或的差异比特比例；
行同步异常 = `row_sync_ok` 有 false 或 `predicted_rows` 非空）：

| 条件 | PSNR | SSIM(7×7) | 比特差异 % | 行同步异常 % | 上游 270 场景 PSNR / SSIM / 比特差% / 异常% |
|---|---:|---:|---:|---:|---|
| 1 Mbps / 90 dB | 29.05 | 0.8838 | 0.3588 | 0.00 | 28.98 / 0.8828 / 0.3658 / 0.0 |
| 2 Mbps / 85 dB | 43.62 | 0.9952 | 0.0138 | 0.00 | 43.45 / 0.9950 / 0.0146 / 0.0 |
| 2 Mbps / 90 dB | 19.89 | 0.4987 | 2.9703 | 1.93 | 19.85 / 0.5033 / 2.9997 / 3.22 |
| 3 Mbps / 85 dB | 34.88 | 0.9659 | 0.0994 | 0.07 | 35.08 / 0.9674 / 0.0952 / 0.033 |
| 3 Mbps / 90 dB | 17.36 | 0.3695 | 5.3318 | 13.74 | 17.51 / 0.3853 / 5.1538 / 11.28 |
| 4 Mbps / 85 dB | 26.23 | 0.7984 | 0.7144 | 0.52 | 28.42 / 0.8594 / 0.4738 / 1.16 |
| 4 Mbps / 90 dB | 15.52 | 0.2850 | 8.2243 | 77.19 | 15.53 / 0.2943 / 8.1902 / 74.47 |

（27 场景子集与上游 270 场景的差异是真实的子集差异；全 270 场景复算见
`audit/source_metrics_all270.csv`：1–4 Mbps 的 PSNR/SSIM7 与上游表一致（如 4 Mbps/85 dB 28.424/0.85936
vs 28.42/0.8594）。**本报告的 Hybrid 评测只用 27 测试场景**，不与 270 场景数字直接相减。）

## 2. 缓存隔离、无泄漏与槽级审计

新 namespace：`data/real_digital_reference_20261218/`（12.0 GB，git-ignored；summary/hash 在 `audit/`）。

```
digital/<digital_condition>.npy      (27,100,240,320) uint8：直接解码 BMP 的测试场景像素（非 GT）
digital/<digital_condition>.json     bit_rate / A / sha256 / scene_list
test_bmp_sha256.csv.gz               18,900 个测试 BMP 的 SHA-256
base/cache/clean.npy                 GT 测试场景（仅评价用）
base/cache/noisy_att_r300_a090.npy   真实模拟噪声帧（300 kSPS / 90 dB）
base/restored/restored_att_r300_a090.npy  U1 SFP raw24k 的 teacher-only 先验（test 切片）
warped_ideal/                        GT 为参考的 warped keys（L5/10/20）+ 纯模拟 neighbours
refs/<digital_condition>/clean.npy   hardlink → digital/<...>.npy（builder 参考输入，仅此用途）
warped_measured/<digital_condition>/  实测数字 BMP 为参考的 warped keys（L5/10/20） + hardlink 的纯模拟 neighbours
```

- **复用（经核验）**：U1 teacher-only 先验（`data/multi_channel_restored_u1` 的 27 场景切片；
  `teacher_only=true`）；纯模拟 neighbours 的 warp（由该先验生成；不含数字参考）。
- **从真实 BMP 重新生成**：全部数字数组；**所有**实测参考的 warped keys（含 L=5/10/20）：
  flow 由 teacher-only 先验目标到**实际数字 BMP** 的 Farneback（scale 0.5，与旧配方一致）估计，
  warp 的参考内容就是该 BMP；命中参考时刻的邻居槽由 loader 用同一 keys 替换
  （`replaced_by_digital=1`）。GT-key 的 ideal 缓存建在独立 `warped_ideal/`，实测缓存不读 GT 数组。
- **槽级审计** `audit/slot_audit.csv.gz`：114,480 行 = 14,310 个 target×8 槽
  （measured 与 ideal 两个 variant × L5/10/20）。每行：variant、ref condition、L、scene、target_frame、
  slot、offset、**source_frame、source_kind、真实 BMP SHA-256（数字槽）、flow target/source、warp 数组身份、
  key_cache SHA、valid、padded、duplicated_source、replaced_by_digital、key_index、tail_hold_last**。
  边界 clamp、邻居碰撞替换、尾部 hold-last（next_key==prev_key、valid=0）均按 loader 实际逻辑导出。

**验收测试 `audit/tests.log`（12/12 PASS）**

| 测试 | 内容 | 结果 |
|---|---|---|
| T1 | 7 条件 × 27,000 帧；missing/bad/dup=0；bit_rate 匹配 | PASS |
| T2 | 数字数组与原始 BMP 像素（42 个随机样本、7 条件）max\|diff\|=0 | PASS |
| T3 | 实测数字与 GT 逐帧均不完全一致（equal frames = 0，全部 7 条件）→ 未用 GT 代填 | PASS |
| T4 | 先验切片与 `multi_channel_restored_u1[243:270]` 逐字节相同，teacher_only=true | PASS |
| T5 | measured key 复算：farneback(prior target → **实际 BMP**) + warp，8 样本×2 keys×各(ref,L)，逐像素 exact | PASS |
| T6 | ideal key 复算（同公式、GT 参考）L5/10/20 exact | PASS |
| T7 | 所有 ref/L 的 measured keys 与 ideal GT keys 有像素差异（未复用 GT 缓存） | PASS |
| T8 | measured keys 在不同 ref 码率 / L 之间 SHA 两两不同 | PASS |
| T9 | loader 边界/尾部/邻居碰撞：frame=1 的 −3/−2/−1 槽被替换为 key[0]；tail 的 keys[0]==keys[1] | PASS |
| T10 | 错误 bit_rate、错 shape、重复哈希、缺 L 的 measured 目录（1 Mbps 无 gop5）均被拒绝 | PASS |
| T11 | **ideal 臂回归**：重算 hybrid_ideal 非参考 PRAF = 27.9084 / 26.8076 / 25.6920 dB（历史 27.908/26.808/25.692）；逐帧 join 最大差 4e-6 dB | PASS |
| T12 | ideal_digital 臂 MSE=0、SSIM=1、无有限 PSNR 均值（∞/null） | PASS |

其他证据：`audit/asset_hashes.json`（权重 SHA-256：U1 SFP `7cab8f1f…`、U1 PRAF `aa8e1c82…`；各数字数组、
base 缓存、warped 缓存 SHA-256；代码 commit）；`audit/regression.json`。
**修正记录**：首轮全帧 SFP 臂把 noisy chunk 当成了 clean GT 目标（`real_digital_evaluate.py`），
SFP 均值 20.55 而历史正确值 21.88 → `real_digital_fix_sfp.py` 以 clean GT 目标重算并覆盖 analog_sfp 行；
之后 reports/strata/tests/figures 全部重跑。hybrid/ideal/digital/raw 数值未变
（见 `audit/sfp_allframes_fix.json`）。T11 的逐帧一致与历史 dump 吻合。

## 3. 评测协议

- 权重冻结：U1 SFP raw 24k `u1_sfp_24k/best.pt`（SHA 7cab8f1f…），U1 PRAF EMA 52k
  `u1_praf_ssim/best_ema.pt`（SHA aa8e1c82…）；不重训、不改结构。
- SFP meta 固定训练 L=10；PRAF meta 用当前测试 L。6 邻居（±1..3）+2 Key、base64、既有预处理/对齐。
- 场景：仅测试 243–269（27 场景 × 100 帧 = 2,700 共同完整时刻）。L=5/10/20：参考位置 540/270/135，
  非参考目标 2,160/2,430/2,565。参考位置 = frame % L == 0（含 0）。
- 六臂：`pure_analog`（真实模拟 noisy 每时刻）、`analog_sfp`（SFP 对真实 noisy）、
  `pure_digital_measured`（同码率真实数字 BMP 每时刻）、`hybrid_measured`（参考位置=实测数字 BMP；非参考=U1 PRAF 用
  measured-ref keys）、`hybrid_ideal`（参考位置=GT；非参考=U1 PRAF 用重建 GT-key cache）、`ideal_digital`（GT 每时刻）。
- 统一度量（同一代码）：逐帧 PSNR = 10·log10(1/MSE)（[0,1] 归一化），逐帧 PSNR 均值（mean over finite）；
  **pooled PSNR = 10·log10(1 / mean MSE over all frames)**；SSIM = 项目实现
  `losses.ssim_per_sample`（11 像素 Gaussian σ1.5，data range [0,1]）——与上游数字表的 7×7 valid-window
  SSIM 不同，本文所有臂在同一代码下重算；7×7 仅用于源审计。Q25 = PSNR≥25 且 SSIM≥0.90，Q30 = ≥30 且 ≥0.95。
  GT 无损：MSE=0、SSIM=1、PSNR=∞（JSON null / CSV 空），不取普通均值；含 GT 的臂另列有限帧均值与 ∞ 帧数。
- 配对 CI：27 场景 cluster bootstrap，5,000 次，seed 20261213；逐场景先算帧均值差，再场景等权；win_rate =
  场景均值差 >0 的场景比例。同一图像在多个臂/码率映射复用不算独立样本（bootstrap 单元是场景）。

## 4. 结果

### 4.1 主条件 L=10：六臂完整视频（2,700 帧/臂；27 测试场景）

条件：模拟 att_r300_a090（300 kSPS，A=90 dB）+ 实测 3 Mbps/90 dB 数字参考。

| 臂 | mean MSE | pooled PSNR | SSIM mean | 逐帧 PSNR 有限均值 | Q25 | Q30 |
|---|---:|---:|---:|---:|---:|---:|
| Pure Analog (Raw) | 0.015369 | 18.13 | 0.3104 | 18.27 | 0 | 0 |
| Analog + SFP | 0.006881 | 21.62 | 0.5779 | 21.88 | 0 | 0 |
| Pure Digital (measured) | 0.018360 | 17.36 | 0.3695 | 17.36 | 0 | 0 |
| **Hybrid (measured ref)** | 0.006393 | **21.94** | **0.5815** | 22.57 | 0 | 0 |
| Hybrid (ideal ref) | 0.002186 | 26.60 | 0.8467 | 26.81 | 20.8% | 10.0% |
| Ideal Digital (GT) | 0 | ∞ | 1.0000 | ∞（null） | 100% | 100% |

（`full_video.csv` 同时给 `psnr_mean_finite`、`n_infinite_psnr` 列；含 GT 的 Hybrid ideal 有限均值只覆盖
非参考帧，不能与全帧均值混比。）

**非参考目标**（只评 PRAF 输出；2,160/2,430/2,565 帧）：

| L | Analog+SFP | Hybrid (measured) | Hybrid (ideal) | Hybrid measured−SFP [95% CI]，胜率 | Hybrid measured−ideal [95% CI] |
|---:|---:|---:|---:|---|---|
| 5 | 21.879 | **22.773** | 27.908 | **+0.894 [0.616, 1.155]**，0.926 | −5.135 [−5.637, −4.635] |
| 10 | 21.883 | **23.147** | 26.808 | **+1.264 [1.073, 1.444]**，1.000 | −3.661 [−4.127, −3.218] |
| 20 | 21.883 | **23.182** | 25.692 | **+1.299 [1.168, 1.440]**，1.000 | −2.510 [−2.988, −2.101] |

L=10 其他非参考配对（`paired_ci.csv`）：Hybrid measured − Pure Analog **+4.876 [4.706, 5.052]**（1.0）；
− Pure Digital **+5.784 [5.389, 6.189]**（1.0）；Hybrid ideal − SFP +4.925 [4.474, 5.403]（1.0）。
（均为逐帧 PSNR 差的场景平均，单位 dB。）

**真实参考相对理想参考的质量损失**（同 L=10）：非参考目标 26.808→23.147（**−3.661 dB**，CI 全负，
27/27 场景 measured 更差）；完整视频 pooled 26.60→21.94（**−4.66 dB**，因为参考槽用低质量实测帧而非 GT）。
所有 L 的 loss：非参考 −5.135/−3.661/−2.510；完整视频 pooled −7.35/−4.66/−2.81。

### 4.2 相同权重 L=5/10/20：完整视频 pooled PSNR / SSIM

| L | Pure Analog | Analog+SFP | Pure Digital (meas.) | **Hybrid (measured ref)** | Hybrid (ideal ref) |
|---:|---:|---:|---:|---:|---:|
| 5 | 18.13 / 0.3104 | 21.62 / 0.5779 | 17.36 / 0.3695 | **20.96 / 0.5332** | 28.32 / 0.8933 |
| 10 | 18.13 / 0.3104 | 21.62 / 0.5779 | 17.36 / 0.3695 | **21.94 / 0.5815** | 26.60 / 0.8467 |
| 20 | 18.13 / 0.3104 | 21.62 / 0.5779 | 17.36 / 0.3695 | **22.42 / 0.6059** | 25.23 / 0.7934 |

Pure Analog / Analog+SFP / Pure Digital 跨 L 完全相同（同源、同固定 SFP、同实测数字帧）。
**与 ideal 参考相反**：密集参考对 ideal 有利（28.32→26.60→25.23），但对 measured 参考，L=5 更差
（20.96），因为参考位置被低质量实测数字帧占据（每 L 参考槽越多，拉低越多）；非参考目标本身
measured 随 L 略增（22.77→23.15→23.18）。

### 4.3 真实参考的码率敏感性（L=10；均为 90 dB 数字接收）

| 数字参考 | 实测数字纯数字臂 pooled PSNR / SSIM | Hybrid measured 完整视频 pooled / SSIM | 非参考目标 PSNR 均值 | 非参考 measured−SFP [CI] |
|---|---:|---:|---:|---|
| 1 Mbps / 90 dB | 29.04 / 0.889 | **26.04 / 0.8136** | 26.335 | +4.452 [4.050, 4.879] |
| 2 Mbps / 90 dB | 19.88 / 0.504 | **23.33 / 0.6574** | 24.187 | +2.304 [2.096, 2.520] |
| 3 Mbps / 90 dB | 17.36 / 0.370 | **21.94 / 0.5815** | 23.147 | +1.264 [1.073, 1.444] |
| 4 Mbps / 90 dB | 15.51 / 0.282 | **20.86 / 0.5308** | 22.421 | +0.538 [0.353, 0.719] |

（相同 A=90 dB 下，更高码率不是更好的参考：每个码率的真实帧质量不同，4 Mbps/90 的行同步异常 77.2%、
比特差 8.22%，1 Mbps/90 是 0%/0.36%。这些是**不同数字速率的参考设计点**，不是同速率配对，也不是同
空口预算。Hybrid ideal 在所有行都是 26.60/0.8467，analog+SFP 都是 21.62/0.5779。）
**1 Mbps/90 的 Hybrid measured 低于 Pure Digital measured**：配对差 −2.718 [−3.408, −2.042]，只有
3.7% 场景更好。当数字参考本身足够好时，不应做混合，直接发送数字更优——这是本轮明确的数据结论。

### 4.4 公共目标 C（frame % 5 ≠ 0；每条件 2,160 帧）

| L | Hybrid measured PRAF（C） | Hybrid ideal PRAF（C） | Analog+SFP（C） | Pure Digital（C） |
|---:|---:|---:|---:|---:|
| 5 | 22.773 | 27.908 | 21.879 | 17.361 |
| 10 | 23.085 | 26.891 | 21.879 | 17.361 |
| 20 | 23.146 | 25.776 | 21.879 | 17.361 |

公共目标跨 L 配对差（27 场景 bootstrap）：Hybrid measured L5−L10 **−0.312 [−0.411, −0.214]**（胜率 0.148）、
L10−L20 **−0.062 [−0.151, 0.021]**（0.444）、L5−L20 **−0.373 [−0.558, −0.188]**（0.296）。
同集 Hybrid ideal：L5−L10 +1.017 [0.889, 1.135]、L10−L20 +1.115 [1.007, 1.224]、L5−L20 +2.133 [1.904, 2.347]
（胜率均 1.0）。即**实测参考下增加参考密度并不提升 PRAF 非参考目标**（甚至略降）；与 ideal 下的密度收益方向相反。
完整视频对照见 §4.2（C 只作跨 L 公共口径，不替代完整视频）。

### 4.5 参考质量 / 行同步分层（描述性）

`reference_quality_strata.csv`：3 Mbps/90 的 2,700 帧按行同步异常分：异常 371 帧（13.74%），
其纯数字 PSNR/SSIM 17.35/0.3742 vs 正常 17.37/0.3688（异常帧的 SSIM 不低——行同步 flag 与画质不是同一量）。
`hybrid_strata.csv`：非参考目标按其相邻两合法参考的均值 SSIM 四分位分（L=10）：Q1（参考最差）
hybrid measured 24.59、Q2 23.63、Q3 22.41、Q4（参考最好）21.97；hybrid ideal 28.67/28.30/24.97/25.30；
analog+SFP 也在 Q1 更高（23.84/22.45/21.04/20.22，且 SFP 根本不读参考）。
因此这些分层被**场景难度**混淆（Q1 主要是 SFP 也更容易的场景），**不能读成参考越差反而越好，也不能当因果**；
同步异常分层（L=10 正常 1836 帧 hybrid measured 23.07 vs 异常 594 帧 23.40；SFP 21.77/22.24；ideal 26.74/27.02）
同样受目标/场景差异影响。仅作描述，未用于阈值或决策。

## 5. 图与定性样例

`figure_index.csv`、`figures/captions.md`、`figures/F-RD5_qualitative_manifest.json`。
- F-RD1 六臂完整视频（L=10，3 Mbps/90 参考）。
- F-RD2 参考比例（L=5/10/20 完整视频）。
- F-RD3 参考码率（L=10，1–4 Mbps/90）。
- F-RD4 实测接收质量–衰减（数字 85/90；模拟 300 kSPS raw 0–90，统一 11px SSIM）。
- F-RD5 三张定性图（各含 64×64 ROI 局部放大，列：GT、Raw、SFP、Measured Digital、Hybrid measured、Hybrid ideal）：
  - median：scene 255 / frame 4（L=10）：hybrid measured 22.91 vs SFP 20.83；
  - **low-gain**：scene 265 / frame 31：hybrid measured 22.65 **低于** SFP 25.22（预设规则：min(hybrid_measured−analog_sfp)）；
  - sync-abnormal：scene 246 / frame 78（相邻合法参考含行同步异常）：hybrid measured 23.15 vs SFP 22.17。
  选择规则是预设的（见 manifest），不是只挑获益样本。

## 6. 失效范围与解释（P1/P2 门控未触发）

- **非参考目标**（真正由 PRAF 恢复的像素）：实测参考从未让 PRAF 低于 SFP——L5/10/20 的
  measured−SFP = +0.894/+1.264/+1.299 dB，全部 27 场景胜率 0.926/1.0/1.0（L5 24 场景更好）。
  因此任务书 §5 的"真实参考降低 PRAF 画质至 SFP 以下"的条件**未触发**（L5 为 25/27 场景更好，
  L10/L20 为 27/27），本轮**未加入可靠性门控或 SFP 回退**
  （另属 P1/P2，且阈值需验证集/独立样本，不能在测试集调参；此处如实标 deferred）。
- **完整视频**强制在 L 的参考位置输出真实数字 BMP（不能用 GT）：由于 3 Mbps/90 的实测数字帧本身只有
  17.36 dB/SSIM 0.37，**Hybrid measured 在 L=5（20.96 vs SFP 21.62）与 4 Mbps/90 L=10（20.86 vs 21.62）
  的完整视频均值低于 Analog+SFP**；L=10 3 Mbps 仅 +0.32 dB pooled（SSIM +0.004），L=20 +0.79 dB。
  这是**参考槽像素质量**造成的，不是 PRAF 非参考恢复劣于 SFP。可部署含义：当接收到的数字参考质量差时，
  简单替换参考槽会伤整体均值；需要在接收端可见信息（行同步 flag、frame_correlation、predicted_rows 等）
  上做门控/回退——本轮只确定范围，未训练或实现门控策略。
- 真实参考 vs ideal 的 loss 与非参考增益方向相反；不得把 GT/ideal 结果当实测方案性能。
- 本实验是**独立实际模拟/数字接收样本的离线组合**：不推断实时混合调度、PER、系统交付率、整体带宽或功耗；
  无 CRC，不能由"已保存"推断无误码；仅报告成功匹配图像画质。
- `observed_error_free_gt_proxy` 未使用（本任务 90 dB 七组与 GT 精确一致的帧为 0；85 dB 数字组只做纯数字质量，
  不得与 90/80 dB 模拟帧混搭成 85 dB 组合）。

## 7. 文件索引

- `source_manifest.csv.gz`：189,000 行的 BMP/JSON 路径、大小、SHA-256、bit_rate、帧同步/预测行字段。
- `audit/`：`source_audit.json`、`source_metrics_test.csv`、`source_metrics_all270.csv`、`slot_audit.csv.gz`、
  `slot_audit_summary.json`、`tests.log`、`tests_summary.json`、`regression.json`、`asset_hashes.json`、
  `sfp_allframes_fix.json`。
- 顶层表：`per_frame.csv.gz`（97,200 行 = 6 配置 × 2,700 帧 × 6 臂；含 `is_reference`、`psnr_infinite`、
  Q25/Q30）、`per_scene.csv`、`per_condition.csv`、`full_video.csv`、`common_targets.csv`、`paired_ci.csv`、
  `reference_quality_strata.csv`、`hybrid_strata.csv`、`figure_index.csv`。
- `metrics/`：`allframes_analog_sfp.csv.gz`、`digital_reference_per_frame.csv.gz`（7 条件 × 2,700 帧）、
  `_hybrid_nonref_rows.csv.gz`。
- `figures/`：F-RD1–F-RD5（PDF+PNG）、`captions.md`、`F-RD5_qualitative_manifest.json`。
- `configs/commands.md`：实际执行命令与度量定义/权重哈希。

## 8. 未完成 / 限制

- P1 新采集与接收侧分析（300 kSPS 85 dB 模拟、100/200/400/500 kSPS 90 dB、数字 82/87/92/95 dB、日志/误码统计、
  DDC/OBW 统一等）不在本仓库实施，**deferred**。
- 可靠性门控 / SFP 回退、学习式 reference-only、数字去噪、真实参考退化感知训练：**deferred**（见 §6）。
- 仅 27 测试场景、单次权重/单 seed；4 Mbps 只做 90 dB 压力诊断 L=10；85 dB 仅源审计与纯数字质量。
- SSIM 用项目 11px Gaussian（与上游数字报告 7×7 valid 不同，已在同代码下对全部臂统一重算；7×7 仅源审计）。
- 缓存 12 GB 保留本地（`data/real_digital_reference_20261218/`），哈希/结构在 `audit/asset_hashes.json` 与各 summary。
