# 论文图表最终整理（第三轮）：F-A1 … F-A8 与统计修正

对应要求：[`docs/PAPER_FIGURE_FINAL_POLISH_20261210.md`](../../docs/PAPER_FIGURE_FINAL_POLISH_20261210.md)，
绘图规范：[`docs/PAPER_FIGURE_PRESENTATION_STANDARD.md`](../../docs/PAPER_FIGURE_PRESENTATION_STANDARD.md)。
基线提交 `ea69550`；前两轮目录（`runs/paper_figures_20261210/`、`runs/paper_figures_revision_20261210/`）原样保留。
仅在本分支工作，未重训、未换权重、未纳入 wireless。

## 1. 状态

| 项 | 状态 | 说明 |
|---|---|---|
| F-A1 估流对照 | **pass** | (a) 速率×参考类型、(b) 真实距离、(c) 替换范围分类 |
| F-A2 主表 + 联合门槛 | **pass**（含统计更正） | 纯 PSNR 门槛与联合 Q25/Q30 分开；见 §2.1 |
| F-A3 间隔/密度 | **pass**（含审计更正） | 原集合与公共集合分开；折等权为主口径；见 §2.2 |
| F-A4 六类退化 | **pass** | 2×3，独立数值横轴，共享图例 |
| F-A5 运动分层 | **pass**（含口径更正） | 逐帧/序列/折三种等权重算；见 §2.3 |
| F-A6 无 GT 消融 | **pass**（含证据归档） | 槽位分母修正 + 数字参考时刻抽样审计；见 §2.4 |
| F-A8 源一致退化 | **pass**（含配对统计） | deg−clean 逐帧配对 bootstrap；见 §2.5 |
| F-A7 复杂度 | **partial**（P1 延期） | 只保留参数与可信模块前向；在线复测见 §5 |

## 2. 本轮修正的统计问题

### 2.1 A2：纯 PSNR 门槛 ≠ 联合 Q25/Q30

第二轮 README 把**联合** Q25（71.4%）误填进"纯 PSNR≥25"一列，并写成 Raw/SFP 为零。逐帧重算（10,800 帧，同一批目标）：

| 方法 | PSNR | SSIM | 纯 PSNR≥25 | 纯 PSNR≥30 | 联合 Q25 | 联合 Q30 |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 21.070 | 0.513 | 4.90% | 0.00% | 0.00% | 0.00% |
| SFP 12k | 24.077 | 0.689 | 35.82% | 0.81% | 0.02% | 0.00% |
| SFP 24k+FFT | 24.320 | 0.698 | 39.26% | 1.82% | 0.07% | 0.00% |
| **PRAF** | **30.653** | **0.916** | **96.99%** | **58.37%** | **71.36%** | **24.85%** |

配对（27 场景 cluster bootstrap 5,000 次，seed 20261210）：PRAF−SFP24k **+6.3335** [5.789, 6.924]；
PRAF−Raw **+9.5829** [9.023, 10.152]。
第一轮 A2 用的就是场景 cluster bootstrap，第二轮 README 称其"逐帧 CI"是笔误，已更正。
数据：`data/a2_gates.csv`、`data/a2_summary.json`。

### 2.2 A3：fold 归属断言、原集合与公共集合分开

- 每个 dump 的每一行都断言 `fold(scene) == 文件所在 fold`，无跨折重复；六格公共集合 **69,165 帧（13,833/rate）**、32 场景、哈希一致。
- 第二轮 `matrix_own_set` 实际是"过滤后公共集"，本轮拆成：`own_set`（各格原始目标集合，含 fold×rate 计数）与 `common_set`（交集）。
- Xiph 公共矩阵以**折等权**为主口径，并注明实现是"每折帧等权后 8 折等权"：

| 训练\测试 | L20 | L10 | L5 |
|---|---|---|---|
| L20 | 29.51 | 30.00 | 30.44 |
| L10 | —（未测） | 29.87 | 30.35 |
| L5 | —（未测） | —（未测） | 30.36 |

同表另有 sequence-equal（28.24/28.78/29.24）与 frame-equal（30.18/30.62/31.04），三种口径不可混用。
REDS 公共集 30.653 / 29.439 / 28.185 dB。数据：`data/a3_audit_v2.json` 等。

### 2.3 A5：三种等权定义重算

| 密度 | frame-equal | sequence-equal | fold-equal | Spearman ρ |
|---|---:|---:|---:|---:|
| L=10 | 4.2876 | **3.7787** | 4.1946 | −0.7248 |
| L=5 | 4.7729 | **4.3191** | 4.7029 | −0.6764 |

第二轮把 frame_equal 写成了 32 序列均值（与 sequence_equal 相同），本轮按定义分开；
3.7787 / 4.3191 / ρ 作为交叉核对保持不变。L20 标为 deferred（需要新推理，本轮不补）。
匹配记录断言：L10 77,805、L5 69,165。

### 2.4 A6：分母与证据

- 槽位分母统一为 10,800×8 = 86,400：独立 Key 槽 **21,600/86,400**（25.0%）、
  全部数字派生槽 **37,800/86,400**（43.75%）、全部八槽 **86,400/86,400**（100%）。
- 复核结果不变：normal 30.653 → all-digital-off **25.0126（−5.6404 dB）**；独立槽 −5.2019；旧 raw-flow 口径 −5.8333。
- 证据归档 `data/a6_evidence.json`：SFP/PRAF 检查点与 noisy/teacher 缓存 SHA-256、
  teacher-only 生成命令、数字参考时刻（5 的倍数帧）抽样审计。
  结论：出厂 `analog_restored` 为 teacher-only（与独立重建的 teacher 缓存**逐位相同**，
  与 GT 相差 75–127 灰度级）；单帧重算与缓存最多差 1 LSB（batch 差异，非泄漏）。
- 逐场景配对差 `data/a6_per_scene.csv`，目标 ID 哈希在 evidence 中。

### 2.5 A8：配对 bootstrap，不拿两个 CI 相减

同一 `(rate, scene, frame)` 上 `deg_flow − clean_flow`：

| 条件 | 配对均值 | 95% CI | 胜率 |
|---|---:|---|---:|
| 30 dB 噪声 | −0.0057 | [−0.0080, −0.0033] | 42.0% |
| 20 dB 噪声 | **+0.0002** | [−0.0122, +0.0147] | 45.0% |
| 30% 块丢失 | **−0.9444** | [−1.0594, −0.8398] | 0.03% |

20 dB 噪声的区间跨零：**未观察到明确差异**，不宣称"等效"或"噪声免疫"；
块丢失的负效应明确。源一致性：每档 540 个 Key 源、单源最多复用 12 次（`data/a8_source_audit.json`）。

## 3. 图与图注

统一配色/标记：Raw `#586779` 方/虚线，SFP `#087E83` 三角/虚线，Gated-Fusion `#2458A6` 菱形/点划，
PRAF `#7052A0` 圆/实线，PRAF-DA `#B66B18` 方/点划，GT oracle 绿色点线（独立语义组）。
全部图为矢量 PDF + 300 dpi PNG，按单栏 3.5 in 检查过字号与裁切。

| 图 | 文件 | 图注草稿 |
|---|---|---|
| F-A1 | `figures/F-A1_flow_source.pdf` | Flow-target ablation at L=10 (2,430 frames/rate, fixed PRAF weights). (a) aligned reference PSNR vs pixel rate, solid = digital Key slots, dashed = analogue neighbour slots; GT flow is rate-independent by construction for clean digital sources. (b) Key-slot PSNR vs true temporal distance. (c) PSNR gain vs the shipped SFP flow for each replacement scope; error bars are 27-scene cluster-bootstrap 95% CIs. |
| F-A2 | `figures/F-A2_main.pdf` | Main L=5 comparison on the same 2,160 frames/rate. (a) PSNR, (b) SSIM, (c) PRAF − matched 24k SFP with 27-scene 95% CI. Raw is the received frame; SFP 12k/24k are single-frame priors. |
| F-A2g | `figures/F-A2_gates.pdf` | Joint acceptance gates, Q25 = PSNR≥25 dB and SSIM≥0.90, Q30 = PSNR≥30 dB and SSIM≥0.95 (solid/dotted). Pure-PSNR thresholds are reported separately in the CSV, not as Q-gates. |
| F-A3 | `figures/F-A3_density.pdf` | (a) REDS PSNR vs reference-frame ratio (5/10/20% ↔ L=20/10/5) on common frames, five rates plus mean. (b) Xiph 8-fold train×test matrix, fold-equal weighting; never-measured cells are blank. (c) L20-model per-scene deltas on common frames. |
| F-A4 | `figures/F-A4_degradation.pdf` | Six independent degradation families; x is the physical severity (Reference SNR decreases to the right), y is PSNR loss against each model's own clean-Key baseline. Independent-slot perturbation only, 400 frames/rate, seed 1234. |
| F-A5 | `figures/F-A5_motion.pdf` | Xiph matched-prior gain vs GT motion proxy and by motion tercile. L=5 uses the L10-trained model evaluated at L=5; priors are matched per frame. |
| F-A6 | `figures/F-A6_gt_free.pdf` | GT-free references at L=5, fixed weights: Key slots off vs all digital-derived slots off; the hatched bar is the old all-analog raw-flow scope and is not directly comparable. Error bars: 27-scene 95% CI. |
| F-A7 | `figures/F-A7_complexity.pdf` | Parameters (SFP 1.68 M, PRAF 6.59 M) and module-level forward latency (batch 1, 320×240, fp16). Module numbers are not an end-to-end pipeline measurement. |
| F-A8 | `figures/F-A8_absolute.pdf` | Absolute PSNR with digital-Key sources degraded (clean-flow diagnostic vs degraded-flow deployable), one panel per physical degradation. |
| F-A8b | `figures/F-A8_paired.pdf` | Paired deg-flow − clean-flow difference per frame, 27-scene bootstrap 95% CI; the zero line marks no flow-path effect. |

逐点数据：`data/F-A*_points.csv`（物理横轴、方法、均值、CI 上下界、样本数、统计单位）。

## 4. 与绘图规范的一致性

- 自变量（速率/距离/参考比例/SNR/比特/百分比/像素/角度）全部在横轴，数值间距按真实取值；
  分类变量（替换范围、运动三分位、方法）才用柱状。
- 噪声与量化分面把"退化更重"放在右侧（40→20 dB、8→3 bit），横轴反转已在图注说明。
- 误差棒全部为 `[mean−lower, upper−mean]` 的非对称形式，场景级 CI；折间 SD 未冒称 CI。
- 均值/CI 的统计单位与重采样方式写在 CSV 与图注；没有虚构未测格或未做过的 CI。
- 旧图未被覆盖：第三轮产物全部在 `runs/paper_figures_final_20261210/`，`figure_index.csv` 记录旧→新路径。

## 5. 限制与延期

- **A7 在线计时延期（P1）**：第二轮的 73–75 ms 在线数字无效（只用了 6 个邻居、参考已预对齐、
  新 warp 未真正进入融合），本轮已从图中移除，只保留参数量与模块前向时间。
  若后续要做，必须按规范加载真实未对齐源、用当前 SFP 输出估流并重新 warp、同帧质量比对。
- F-A7 的模块时延是一次测量，p95 约为 p50 的 2 倍（笔记本功耗/调度），跨机器不可比。
- A6/A8 仍是固定权重分布外消融；A5 的 L20 预先是 deferred。
- 没有重训、没有重新选权重、没有改动前两轮目录中的任何实验数字。

## 6. 复现

```text
scripts/figstyle.py           统一配色/版式
scripts/stats_a2.py           A2 联合/纯 PSNR 门槛与配对统计
scripts/stats_a3.py           A3 fold 断言与公共集审计（audit_v2）
scripts/stats_a5.py           A5 三种等权重算
scripts/stats_a8.py           A8 逐帧配对 bootstrap
scripts/evidence_a6.py        A6 检查点/缓存哈希与数字参考时刻审计
scripts/figures_part1.py      F-A1 / F-A2 / F-A3
scripts/figures_part2.py      F-A4 / F-A5 / F-A6 / F-A7 / F-A8
```

输出全部落在本目录的 `data/` 与 `figures/`；`manifest.json` 记录环境、命令与产物哈希。
