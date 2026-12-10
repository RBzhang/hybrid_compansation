# 七档论文图表第二轮修订（2026-12-10）

依据 [docs/PAPER_FIGURE_EXPERIMENT_REVISION_20261210.md](../../docs/PAPER_FIGURE_EXPERIMENT_REVISION_20261210.md)
执行。只在本仓库 `main` 分支工作；没有重训、没有换权重、没有改 condition ID/归一化，
没有访问或通知论文主仓库，也没有使用第一轮 `external/` 之外的新外部文件。
评估范围仍是七档 0/−10/−20/−40/−50/−60/−70 dB（不含 wireless），320×180、GOP 10、
2,430 帧/档、共 17,010 帧。

- 修订基线：`2546ffc`（第二轮要求提交 `354b072`）
- 代码：`paper_figures_wired7_revision.py`（复用第一轮 `paper_figures_wired7.py`）
- 固定 seed：`20261210`；bootstrap：5,000 次
- 第一轮产物：`runs/paper_figures_wired7_20261210/`（保留，未覆盖）

## 状态总表

| ID | 任务 | 状态 | 说明 |
|---|---|---|---|
| W3-R | 场景级统计独立复算 + 完整身份审计 | **pass** | 7×2,430=17,010；27 场景×90 帧；重复 0、缺失 0 |
| W1-R | 三联图改用场景级 CI | **pass** | PSNR/增益/Q25 三子图；帧级 CI 另图并列 |
| W2-R | 四组定性图验收与 2×2 版式 | **pass** | 无重推理；分位/PSNR/SSIM 已核对 |
| W4-R | 参考错配组合图 | **pass** | 正号损失；4 px 平移与整组错配；Q25 |
| W5-R | 扩大真实帧计时 | **pass**（含环境告警） | 216 帧×3 轮；质量核对通过；绝对值受功耗状态影响 |
| W6-R | 场景收益分布（可选） | **pass** | 0/−50/−60/−70；描述性相关，不作因果 |

没有 `failed` 或 `deferred` 项；W5-R 的绝对耗时不可与第一轮直接比较，理由见下。

## W3-R / W1-R：身份审计与场景级统计

- 逐帧身份键：`(condition, sequence_id, frame)`；先数原始行、再用 `Counter` 检测重复，
  最后才建索引，避免"读取覆盖重复 ID 后误报无重复"。
- 7 档 × 3 来源（NAFNet 老师 / 专用 v3 / PRAF-S）共 21 份原始 dump 全部重读：
  每份 2,430 行、2,430 唯一键、0 重复、27 场景、每场景 90 帧；四路帧集合一致。
- `frames.csv`：17,011 行（含表头）、17,010 条记录、17,010 唯一键、0 重复、0 缺失。
- 联合目标 ID 哈希：`15d66a9530df545367a80fc2351cc001f5ad944a1e133358648aecb709b9529a`。
- Q25 严格按 `PSNR>=25 dB AND SSIM>=0.90`；纯 PSNR>=25 的比例单独记录在
  `w3r_scene_stats/audit.json`，未混作 Q25。
- 独立场景 bootstrap（seed=20261210）：七档联合等权
  **1.736 dB，95% 场景 CI [1.5225, 1.9732]**，与第一轮差 ≤4×10⁻⁵ dB。
- 逐档场景 CI 与帧级 CI 见 `w3r_scene_stats/per_condition.csv`；
  `scene_stats.csv` 为 189 行（7×27）。

W1-R 三联图（`w1r_psnr_gain_q25/fig_w1r_three_panel.pdf`）：
(a) Raw/SFP/Specialist/PRAF-S 绝对 PSNR；(b) PRAF-S−SFP 增益，误差棒为 **场景级 95% CI**；
(c) 三种方法 Q25。帧级 CI 保留在 `data.csv` 和 `fig_w1r_ci_compare` 中，不与场景 CI 混称。
七档等权：Specialist **31.4317**、PRAF-S **31.3522**、增益 **1.736 dB**、SSIM **0.9208**、Q25 **77.81%**。

## W2-R：四组定性图

| 组 | 序列/帧 | ΔPSNR | ΔSSIM | 实际分位 |
|---|---|---:|---:|---:|
| 0 dB median | 268/54 | +1.4408 | +0.0063 | 0.5002 |
| −50 dB median | 269/84 | +1.6898 | +0.0356 | 0.5002 |
| −60 dB high | 249/42 | +4.6895 | +0.1053 | 0.9502 |
| −60 dB low | 259/63 | +0.0038 | −0.0152 | 0.0198 |

- 2×2 版式宽 7.16 in（双栏通栏），列顺序 input / SFP / PRAF-S / clean，下排 64 px、5× 最近邻。
- 原有 0/−60 manifest 未记录 ROI 数值中心；按 `make_final_figures.py` 的规则
  （PRAF-S 最大误差像素）说明来源，不猜测坐标。
- −60 low 的 ΔPSNR≈0，图中标注为"近零收益"，没有称为失败（失败未定义）。
- 额外给出 −50 high/low 两张补充图，不取代预注册的 median。

## W4-R：参考错配

所有损失统一为 `diagnostic clean − variant`（正号=退化），没有与正式 W1 clean 混算：

- 单个 Key 空间平移（`(4,4)` px，`evaluate_v3_robustness.py` 源码确认）：**0.087–0.222 dB**；
- 整组参考来自另一序列：**1.048–1.887 dB**；
- −60 dB Q25：**53.3% → 10.0%**。
- 诊断 clean 与正式表最大差 **0.0064 dB**（−40），逐档记录，不可混用。
- 专用模型只报告已核验的 0/−40/−60 dB（1.089/1.269/2.093 dB），不外推七档。
- occlusion 只作关联性描述（0/−60 的 Q1→Q4 失败率），不作因果解释。

## W5-R：扩大计时（216 帧 × 3 轮）

同一设备、batch=1、FP16、固定 PRAF-S；每档 27 场景 × 8 帧 = 216 个目标，
预热 20 帧不计入，3 轮重复同一帧清单。首触 20 帧单独记录。

| 档 | 模式 | 帧数 | p50 | p95 | p99 |
|---|---|---:|---:|---:|---:|
| 0 dB | online-align | 648 | 780.8 ms | 858.3 ms | 949.7 ms |
| 0 dB | precomputed | 648 | 235.4 ms | 279.8 ms | 319.8 ms |
| −60 dB | online-align | 648 | 798.2 ms | 890.6 ms | 1038.7 ms |
| −60 dB | precomputed | 648 | 244.0 ms | 288.8 ms | 334.2 ms |

- 目标与邻居 SFP 都来自 `restored.npy`；online 模式只重算 6 路 Farneback（逐帧记录调用数=6）
  与融合；precomputed 直接读 `warped_neighbors/keys.npy`。
- 0 dB 额外单独测 NAFNet SFP：p50 **230.2 ms**；−60 dB 的 restored 缓存由
  `warp_neg60_cleankey_v2_20k` 生成，该 checkpoint 已不在本地，因此 −60 的 SFP 只能 cache-only。
- 质量核对：与同帧原评估相比，最大 |ΔPSNR| **0.00066 dB**、最大 |ΔSSIM| **1.3×10⁻⁵**；
  online 与 precomputed 输出逐像素最大差 **0**；判定 **pass**。
- **异常（保留、未剔除）**：0 dB online 第 1 轮 p50 97.5 ms / p95 797.7 ms，呈双峰；
  第 2–3 轮稳定在 ~790 ms。稳定轮次之间的 p50 重复性在 1% 以内。
- **与第一轮 W5 的 114/117 ms 相差约 7×**：本机当前为"平衡"电源方案，GPU 记录到
  SW power cap；代码路径未变，因此两轮绝对值不可直接比较。第一轮 333.5 ms 也不是硬上界。
- 不含网络传输、未来参考等待或 OS 级冷缓存清空；不能据此推导无线实时性。

## W6-R：场景分布（可选）

0/−50/−60/−70 dB，每档 27 场景：
场景平均增益范围 0.91–5.73 dB；场景 Q25 范围 0–100%；
场景增益与场景 Q25 的 Pearson 相关为 0.061 / 0.346 / 0.717 / 0.867（0/−50/−60/−70）。
这只是描述性相关，未做事后分组，也不解释为因果。

## 目录与文件

| 目录 | 内容 |
|---|---|
| `w3r_scene_stats/` | `scene_stats.csv`（189 行）、`per_condition.csv`、`audit.json`、`summary.json`、bootstrap 图 |
| `w1r_psnr_gain_q25/` | `data.csv`、三联图、帧 vs 场景 CI 对照图、`audit.json`、`summary.json` |
| `w2r_qualitative_four_groups/` | 四组 2×2、−50 high/low 补充、`data.csv`、`audit.json`、`summary.json` |
| `w4r_mismatch/` | 正号损失图、Q25、模式热图、`data.csv`、`audit.json`、`summary.json` |
| `w5r_timing/` | 逐帧/轮次/阶段/质量/SFP 表、计时图、`audit.json`、`summary.json` |
| `w6r_scene_distribution/` | 场景散点与通过率图、`data.csv`、`audit.json`、`summary.json` |

每个任务目录都含 `README.md`、`summary.json`、`audit.json`、`manifest.json`、
`command.txt` 和 PDF+PNG；W3-R 的场景表是 `scene_stats.csv`。

## 复现

```powershell
$py = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'
& $py .\paper_figures_wired7_revision.py --task all      # 完整（W5-R 约 20–30 分钟）
& $py .\paper_figures_wired7_revision.py --task w3r      # 单任务
& $py .\paper_figures_wired7_revision.py --task root     # 只重建根 manifest
```

W1-R/W2-R/W3-R/W4-R/W6-R 为纯 CPU；W5-R 用 GPU + CPU Farneback。

## 固定信息

- 修订基线：`2546ffc2b21f34e6ed284c1051e197bc60fad22b`
- PRAF-S checkpoint SHA256：`ff571dda64fa9e4cc5f24d77a76a785b9f564aa550c142b2f4066b7676b9e34d`
- 全部 checkpoint 哈希：`checkpoint_sha256.json`
- 环境：Windows 11 / Python 3.12.13 / numpy 2.4.4 / matplotlib 3.11.1 /
  torch 2.11.0+cu128 / RTX 5070 Ti Laptop（32 CPU 线程）
- 原始八条件结果与第一轮七档产物均未覆盖。

## 限制与未做

- W5-R 只有 0/−60 dB；绝对耗时受当前电源/功耗状态影响，不能与第一轮或其它设备直接比较；
  −60 的 SFP 源 checkpoint 已删除，SFP 只能 cache-only。
- W2-R 未重推理；原有 0/−60 面板的 ROI 数值中心不在 manifest 中，因此只记录生成规则。
- W4-R 为描述性结果，不声称严格单调或因果；专用模型只核验了 0/−40/−60。
- W6-R 的相关性不是因果；没有新增衰减档。
- 不含 wireless；没有向其它分支或论文仓库推送、提交或发通知。
