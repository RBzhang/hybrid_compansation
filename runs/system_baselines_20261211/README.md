# 系统级对照：纯模拟 / 混合恢复 / 理想纯数字

对应要求：[`docs/SYSTEM_BASELINE_COMPARISON_20261211.md`](../../docs/SYSTEM_BASELINE_COMPARISON_20261211.md)。
基线提交 `8fab434`；仅使用本分支已有数据、权重与脚本，**未新采集、未重训、未换权重**，不涉及 wireless，
不访问其它仓库。旧的三轮结果目录原样保留。

## 1. 状态

| 项 | 状态 | 说明 |
|---|---|---|
| A-S1 五档 REDS 完整视频 | **pass** | 27 场景 × 100 帧 × 5 档 = 13,500 帧-方法记录；L=5/10/20 两套统计口径 |
| A-S2 数字比例—质量—载荷 | **pass** | SSIM、Q25/Q30、未压缩 8-bit payload；另附 L5 五档速率图 |
| A-S3 定性对照重标注 | **pass** | 沿用第一轮中位/低收益样本与 ROI，四列改为系统名 |
| A-S4 仅参考插值基线（P1） | **pass** | hold-last 与双参考线性插值，只读 GT 参考 |
| A-S5 Xiph 完整视频（P1） | **deferred** | 缺每折全帧 SFP，按规范不强行补全 |

## 2. 系统定义

| 系统 | 每个时刻的输入 | 数字载荷 |
|---|---|---|
| Pure Analog | 真实模拟接收帧（Raw） | 0 |
| Analog + SFP | 真实模拟接收帧经 24k 单帧先验（teacher-only 缓存） | 0 |
| Hybrid (L) | 当前 L 的数字参考位置用 GT；其余位置用固定权重 PRAF（含 prior 与八路参考） | N_R × 75 KiB |
| Ideal Digital | 全部时刻用 GT | N_total × 75 KiB |

关键审计（`data/audit.json`）：

- Hybrid 的 L5/L10/L20 逐帧 dump 与各自的非参考帧集合**完全一致**（missing 0、extra 0、Key 帧 0 条泄漏）。
- 参考/模拟集合互斥且并集为完整集；每档 2,700 帧，参考 540/270/135（20%/10%/5%），模拟 2,160/2,430/2,565。
- SFP 与邻居来源为 `data/paper_figures_revision_20261210/teacher`（A6 证据归档已证明为 teacher-only：
  与独立重算缓存逐位相同、与 GT 相差 75–127 灰度级）；原 `data/analog_restored` 未用于纯模拟链路。
- 唯一数字参考调度就是 Hybrid 在当前 L 的参考帧；不存在其它 GT 入口。

## 3. A-S1 完整视频结果（五档合并，13,500 帧-方法记录）

| 方法 | mean MSE | SSIM | pooled PSNR | Q25 | Q30 |
|---|---:|---:|---:|---:|---:|
| Pure Analog | 8.796e-3 | 0.5134 | 20.557 | 0.00% | 0.00% |
| Analog + SFP | 4.331e-3 | 0.6979 | 23.634 | 0.06% | 0.00% |
| **Hybrid L=5（20%）** | **8.902e-4** | **0.9328** | **30.505** | **77.09%** | **39.88%** |
| Hybrid L=10（10%） | 1.385e-3 | 0.8985 | 28.586 | 55.56% | 22.57% |
| Hybrid L=20（5%） | 1.960e-3 | 0.8586 | 27.078 | 36.82% | 12.02% |
| Ideal Digital (GT) | 0 | 1.0000 | ∞（null） | 100% | 100% |

模拟目标集合（各 L 的非参考帧；与原论文口径对应）的逐帧有限 PSNR 均值：
Raw **21.0702**、SFP **24.3178**、Hybrid L5 **30.6530**、L10 **29.3398**、L20 **28.0907** dB；
L5 与历史值 21.0702 / 24.3196 / 30.6530 相符（SFP 差 0.0018 dB，来自 teacher 缓存按单帧重算的 1 LSB 差异）。

完整视频配对（27 场景 cluster bootstrap，5,000 次，seed 20261211）：

| 对比 | ΔSSIM [95% CI] | ΔMSE [95% CI] |
|---|---|---|
| Hybrid5 − Pure Analog | **+0.4194** [0.4059, 0.4329] | −7.906e-3 [−8.835e-3, −7.017e-3] |
| Hybrid5 − Analog+SFP | **+0.2350** [0.2137, 0.2566] | −3.441e-3 [−3.906e-3, −2.979e-3] |
| Hybrid5 − Ideal Digital | −0.0672 [−0.0765, −0.0587] | +8.90e-4 [7.27e-4, 1.071e-3] |

GT 行的自身指标是精确值，不配 CI；与 GT 的差只作参照。

## 4. A-S2 数字比例—质量—载荷

| 数字帧比例 | 数字帧数/档 | payload / 100 帧 | 相对全数字减少 |
|---:|---:|---:|---:|
| 0%（Pure Analog） | 0 | 0 KiB | 100% |
| 0%（Analog + SFP） | 0 | 0 KiB | 100% |
| 5%（L=20） | 135 | 375 KiB | 95% |
| 10%（L=10） | 270 | 750 KiB | 90% |
| 20%（L=5） | 540 | 1500 KiB | 80% |
| 100%（Ideal Digital） | 2700 | 7500 KiB | 0% |

75 KiB/帧 = 320×240×8 bit；这些是按真实调度帧数计的定义值，**不是空口测量**。
五档等权合并（每档帧数相同，故合并即等权）。

## 5. A-S3 定性

`F-S3` 复用第一轮同一场景/时刻/ROI（中位收益 `262/11`、低收益 `250/99`，100 与 500 kSPS），
四列改为 Pure Analog / Analog+SFP / Hybrid / Ideal Digital；图注说明展示的是**模拟目标时刻**，
不是每个方案实际传输闭环。ROI 与来源见 `data/F-S3_manifest.json`。

## 6. A-S4 仅参考插值（P1）

只读 GT 参考、不读模拟观测，L=5、2,160 个模拟目标：

| 方法 | SSIM | pooled PSNR | Q25 | Q30 |
|---|---:|---:|---:|---:|
| hold-last reference | 0.3964 | 15.75 | 1.81% | 0.32% |
| linear two-reference | 0.4571 | 17.82 | 3.19% | 0.23% |
| Hybrid（PRAF，同参考调度，模拟目标口径） | 0.9161 | 29.54 | 71.36% | 24.85% |

（Hybrid 的逐档 Q25 从 100 kSPS 的 98.6% 降到 500 kSPS 的 40.7%；完整视频口径为 SSIM 0.9328 / pooled 30.51 dB。）

结论：**稀疏高质量参考本身不足以恢复**；当前模拟观测 + 学习式融合贡献了绝大部分质量。
这两条基线是低成本对照，不是先进 VFI 上界；且它们不发送中间模拟帧，同参考密度不等于同总传输预算。

## 7. 图（`figures/`，矢量 PDF + 300 dpi PNG）

| 图 | 图注草稿 |
|---|---|
| F-S1 | System quality vs digital-reference ratio on the full test video (5 rates pooled). (a) full-video SSIM, (b) joint Q25/Q30, (c) uncompressed 8-bit payload. The two 0% systems are separate points; Ideal Digital (100%) is an isolated marker and its metrics are exact. |
| F-S2 | L=5 full-video quality vs pixel rate for Pure Analog, Analog+SFP, Hybrid and Ideal Digital: (a) SSIM, (b) Q25, (c) mean MSE (linear axis; GT is exactly zero). |
| F-S3 | Qualitative comparison at analog-target times for the round-1 median and low-gain samples; same scene/frame/ROI, columns relabelled to the four systems. |
| F-S4 | Reference-only baselines at L=5 (hold-last, linear two-reference) against the Hybrid system; the interpolators consume only GT references, so their quality is rate-independent and the five rates are not independent samples. |

逐点数据：`data/F-S1_points.csv`、`F-S2_points.csv`、`as4_per_frame.csv`。

## 8. 限制

- 完整视频是对**同一批成功采集**的离线拼接（参考位置取 GT、其余取模型输出），
  不是实际交付视频，也没有测得的成功率。
- GT 代表理想无损数字帧，不代表实测无误码数字链路；不能据此推导吞吐、时延、
  功耗或"混合系统普遍优于压缩数字方案"。
- Hybrid 只覆盖已测的 L=5/10/20；0% 与 100% 之间没有未测策略的插值。
- A-S5（Xiph 完整视频）缺每折全帧 SFP，标为 deferred，不用插值补数。
- SFP 缓存按单帧重算与出厂缓存最多差 1 LSB，故 24.3178 与历史 24.3196 有 0.0018 dB 差异。

## 9. 复现

```text
scripts/compute_full_metrics.py   全视频 Raw / SFP 逐帧 MSE+SSIM
scripts/build_systems.py          A-S1/A-S2 表、审计、payload、配对 bootstrap
scripts/figures_system.py         F-S1 / F-S2 / F-S3
scripts/a_s4_interp.py            A-S4 仅参考基线
scripts/make_manifest.py          manifest（环境、命令、哈希）
```

`manifest.json` 记录环境、输入来源、统计定义与全部产物哈希。
