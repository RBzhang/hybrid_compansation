# 2026-12-14 第二轮修订：P0 修复与补充实验

来源任务书：[docs/ATTENUATION_300KSPS_REVISION_TASKS_20261214.md](../../../docs/ATTENUATION_300KSPS_REVISION_TASKS_20261214.md)。
基线：`385061c`。旧文件一律不覆盖；本目录是新增输出。

## 1. 状态一览

| 项 | 状态 | 产物 |
|---|---|---|
| P0-A1 报告数值/术语修正 + 自动核对 | 见 `audit/report_numbers.json` | `revision_check_numbers.py` |
| P0-A2 固定 SFP 元数据 | done | `audit/sfp_metadata_audit.json`、`audit/regression.json` |
| P0-A3 缓存增量合并/槽位/溯源 | done（+单元测试 10/10） | `audit/cache_manifest_v2.json`、`audit/slot_audit.csv.gz`、`audit/provenance_reconciliation.json`、`audit/builder_tests.log` |
| P0-B1 U1 十条件 L5/10/20 密度与完整视频 | 见 §3 | `metrics/u1_per_frame_l*.csv.gz`、`metrics/u1_per_condition.csv`、`metrics/u1_full_video.csv`、`metrics/u1_common_targets.csv`、`metrics/u1_density_paired_ci.csv` |
| P0-B2 补采敏感性 T/C/W/W-all | done | `metrics/retransmission_sensitivity*.csv` |
| P1-A 模拟源贡献 M0–M3 | 见 §4 | `metrics/source_ablation*.csv`、`audit/source_ablation_manifest.json` |
| P1-B D2 全测试 / D3 距离 | 见 §5 | `metrics/error_structure*.csv`、`metrics/alignment_by_distance.csv` |
| §8 统计补验 | done | `metrics/heldout_vs_a1_paired_ci.csv`、`metrics/d1_specialist_paired_ci.csv` |

## 2. 实际命令

见 `../configs/commands.md` §9。所有命令的 --help 与实际参数一致。

## 3. 主要结果

### 3.1 SFP 元数据修正（P0-A2）

A1 L5/L20、U1 L5/L20、R0 L10 的 SFP 臂用**训练 gop 固定 meta** 重算；PRAF 行逐字节不变。
U1 L10 / G1 L10 / G2 L10 的 SFP 与旧 dump 逐帧一致（max|ΔPSNR|=0）。
`audit/regression.json` 记录 A1 L5 24.6798→24.6797、A1 L20 24.5917→24.6803、
R0 L10 22.2799→22.4358（条件等权 SFP）；`audit/sfp_metadata_audit.json` 为 8 个 SFP 的
「固定 meta 下输出与测试 L 无关」证据（跨 L 最大差 0，量化与保存先验 0 LSB）。

### 3.2 U1 十条件参考密度（P0-B1）

冻结 U1 SFP raw 24k + PRAF EMA 52k，固定 SFP meta L10，测试 27 场景，L=5/10/20：

| L | 每条件帧数 | 新五档 PRAF | 旧五档 PRAF | 十条件等权 | SFP | PRAF−SFP |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2,160 | 31.2096 | 30.6508 | 30.9302 | 24.4251 | 6.5051 |
| 10 | 2,430 | 29.7737 | 29.3248 | 29.5493 | 24.4252 | 5.1241 |
| 20 | 2,565 | 28.4114 | 28.0558 | 28.2336 | 24.4268 | 3.8068 |

公共目标 C（frame%5≠0，每条件 2,160）配对差：L5−L10 +1.2761 [1.1558,1.3961]、
L10−L20 +1.3205 [1.2151,1.4269]、L5−L20 +2.5966 [2.3798,2.8111]。
完整视频 Hybrid pooled PSNR 30.74 / 28.79 / 27.25（SSIM 0.9375 / 0.9043 / 0.8654）；
Pure Analog 20.35 / Analog+SFP 23.78 跨 L 相同；参考-only 线性插值 19.00 / 17.33 / 15.84 dB。
U1 L10 重建与历史 dump 逐帧完全一致（27,000 身份，max|Δ|=0）。
逐场景均值：`metrics/u1_per_scene.csv`；参考-only 逐帧/逐场景：`metrics/reference_only_l{5,10,20}.csv.gz`
与 `metrics/reference_only_l{5,10,20}_scenes.csv`（与条件无关，只读 GT 参考）。

### 3.3 补采敏感性 T/C/W/W-all（P0-B2，A1，L=10）

26 条测试补采源、16 场景。每档 2,430 目标下的排除：T 23、C 23、W 143、W_all 197。
条件等权 PRAF：主 29.848、T 29.848、C 29.847、W 29.843、W_all 29.878；
PRAF−SFP 差 5.167（W）～5.175（W_all），与主表 5.169 一致。结论：补采对结论无可测影响。

### 3.4 §8 统计补验

- G1−A1（70 dB 留出档）−0.1588 dB，场景 CI [−0.1868, −0.1315]；全五档 −0.0275 [−0.0388, −0.0165]。
- G2−A1（90 dB 留出档）−2.7465 dB，场景 CI [−2.9814, −2.5276]；全五档 −0.3915 [−0.4428, −0.3438]。
- D1 专用 SFP − 共享 SFP：0 dB +0.0026 [−0.0181, +0.0201]；80 dB −0.0328 [−0.0491, −0.0169]；
  90 dB +0.1004 [+0.0768, +0.1289]。
（来源 `metrics/heldout_vs_a1_paired_ci.csv`、`metrics/d1_specialist_paired_ci.csv`。）

## 4. P1-A 源消融（U1 固定权重，L=10，0/80/90 dB，27 测试场景）

代理 = L=10 合法 GT 参考的双向线性插值（尾部 hold-last），代理 prior = 冻结 U1 SFP 作用于代理；
flow 由代理 prior 目标估计，数字参考全程 GT。条件等权 PRAF：

| 变体 | 目标模拟输入 | 六邻居来源 | PRAF | PRAF−M0 [95% CI] |
|---|---|---|---:|---:|
| M0 | 真实 noisy | 真实 teacher prior | 29.08 | — |
| M1 | 代理帧 | 真实 teacher prior（代理 flow） | 17.27 | −11.81 [−12.68, −10.80] |
| M2 | 真实 noisy | 代理 prior（代理 flow） | 24.15 | −4.93 [−5.37, −4.48] |
| M3 | 代理帧 | 代理 prior（代理 flow） | 16.51 | −12.58 [−13.27, −11.78] |

逐档（0/80/90）：M0 30.96/29.47/26.81；M1 17.32/17.30/17.20；M2 26.21/24.37/21.88；M3 16.51 三档。
**真实当前观测贡献约 11.8 dB，六邻居模拟内容约 4.9 dB；M3（无真实模拟输入）退化到代理以下，
是分布外输入，不是参考-only 上限。** 学习式参考-only 基线本轮未做（任务书可选/有价值项）。

## 5. P1-B

- **D2**：U1，27 测试场景 × 五档 × 90 非参考帧（2,430 目标/档；时间对 = 同场景且 frame+1
  两帧都在该 L 的非参考集合内，不使用跨参考缺口），低高频 5×5 box、灰度分箱、横/纵 lag1、
  行均值 SD、时间差；逐场景均值 + 27 场景联合 bootstrap。结果（0/80/90 dB，Raw→SFP→PRAF）：
  行均值 SD 2.77→0.86→0.50 / 3.37→1.96→0.73 / 6.39→4.76→1.23；高频 RMSE 16.47→12.76→7.40 /
  17.28→14.12→8.43 / 23.64→15.60→10.70；条件等权 Raw→SFP 的 lag1-V **升高** +0.124 [+0.108,+0.140]，
  融合后 −0.141 [−0.163,−0.120]（不能笼统说相关性都下降）；224–255 亮部分箱在测试集为空，记 missing。
  来源 `metrics/error_structure_u1.json`、`error_structure.csv`、`error_structure_scenes.csv`、
  `error_structure_ci.csv`。
- **D3**：从 `metrics/alignment_a1.json` 提取每距离曲线（1–9 帧，每距离 76 对/档，684 对/档），
  写入 `metrics/alignment_by_distance.csv` 与 `figures/D3_aligned_key_psnr_by_distance.{png,pdf}`；
  FB 为两分量绝对值的元素均值，>1 px 比例为 |fx|+|fy|>1 的像素占比，不是标准 L2 端点误差。
- **图**：`figures/F-REV1_u1_density.*`、`F-REV2_source_ablation.*`、`D3_*`、`F-AT5_qualitative_low_gain.*`；
  图注见 `figures/captions.md`。
- **未做**：学习式 reference-only 基线、GT-flow 的 U1 诊断（旧 A1 已做）、27 场景 D3 全量补算
  （任务书标注为可选；现有 4 场景 684 对已足够描述性曲线）。

## 6. 限制

- 只支持已测的两个留出条件（70/90 dB），不外推到 80 dB。
- U1 与 A1 的差是 −0.07～−0.20 dB，不是正增益，也不构成统计等效证明。
- 缓存数组在清理后无法重新读取验收；归档 summary 的 SHA 与重建命令是唯一凭据。
- 训练运行的旧 provenance 记录了默认 A1 路径（G1/G2/U1 PRAF）；已追加纠正，未回填历史证据。
- **存储**：本轮为固定权重重测新建的两棵缓存树（`data/multi_channel_u1_test` 27.2 GiB、
  `data/multi_channel_source_ablation` 11.0 GiB）在其评测完成后已归档 summary 并删除
  （`audit/deleted_caches_20261214_revision.json`、`audit/cache_summaries/`），可用
  `revision_prepare_u1_test_cache.py` 与 `revision_source_ablation.py --build` 重建；
  原有图像缓存与 teacher-only 先验保留。C: 剩余约 392 GiB。
- 未完成（任务书可选/不阻塞交付）：学习式 reference-only 基线训练、80 dB 留出（G3）、
  严格匹配配方的专用 SFP、GT-flow 的 U1 诊断、27 场景 D3 全量补算（现有 4 场景 684 对已足够）。

- **补采协议跨模型**（`metrics/retransmission_sensitivity_models*.csv`）：U1 L5/10/20 与 G1/G2 L10
  的 T/C/W/W-all 与各自主表差均 ≤0.03 dB。
