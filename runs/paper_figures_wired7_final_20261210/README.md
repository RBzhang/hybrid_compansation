# 七档论文图表第三轮：统一正值衰减横轴（2026-12-10）

按 [docs/PAPER_FIGURE_FINAL_POLISH_20261210.md](../../docs/PAPER_FIGURE_FINAL_POLISH_20261210.md)
和 [docs/PAPER_FIGURE_PRESENTATION_STANDARD.md](../../docs/PAPER_FIGURE_PRESENTATION_STANDARD.md)
重绘。只使用本分支第二轮已保存的 CSV/JSON/图片；**没有重跑模型、没有换权重、没有改
condition ID/元数据/归一化、没有 wireless、没有访问其它仓库**。前两轮目录保持不变。

- 基线：`4b13932`；要求提交：`c787a43`
- 代码：`paper_figures_wired7_final.py`
- 输出：`runs/paper_figures_wired7_final_20261210/`
- 固定 seed：`20261210`

## 统一横轴

所有定量图的自变量改为**正值衰减** `A=[0,10,20,40,50,60,70] dB`，对应原
condition `0,-10,-20,-40,-50,-60,-70 dB`；原 condition 字段保留在
`source_data/` 和 `figure_index.csv` 中。横轴从左到右数值增大，30 dB 没有观测点，
不补点、不插值、不把七档等距化；连线仅作观测点视觉指引。误差棒按
`yerr=[mean-lower, upper-mean]` 绘制，不把非对称 CI 对称化。

## 图表清单

| ID | 文件 | 横轴 / 纵轴 | 说明 |
|---|---|---|---|
| F1 | `fig_w1_final_three_panel.pdf` | Attenuation (dB) / PSNR, gain, Q25 | W1 三联图；场景级 CI 为主 |
| F2 | `fig_w1_final_gain.pdf` | Attenuation (dB) / PSNR gain (dB) | 单独增益图 |
| F3 | `fig_w1_final_ci_compare.pdf` | Attenuation (dB) / PSNR gain (dB) | 帧级细棒 vs 场景级粗棒，横向轻微错位 |
| F4 | `fig_w3_final_joint_interval.pdf` | joint gain (dB) / bootstrap draws | 分布图，保留增益横轴 |
| F5 | `fig_w2_final_four_groups.pdf` | image / image | 2×2 真实样本；A=0/50/60 标注 |
| F6 | `fig_w2_final_neg50_extra.pdf` | image / image | −50 high/low 补充，不取代 median |
| F7 | `fig_w4_final_mismatch.pdf` | Attenuation (dB) / loss (dB), Q25 (%) | 单参考 (4,4) px 与整组错配独立曲线 |
| F8 | `fig_w4_final_heatmap.pdf` | Attenuation (dB) / mode | 可选附图；正号损失 |
| F9 | `fig_w6_final_scene_gain.pdf` | Attenuation (dB) / scene mean gain (dB) | 逐场景箱线+散点+均值 95% CI |
| F10 | `fig_w6_final_correlation.pdf` | scene gain (dB) / Q25 (%) | 按衰减分面；描述性相关 |
| F11 | `fig_w6_final_rho.pdf` | Attenuation (dB) / Pearson r | 相关指标，非因果 |
| F12 | `fig_w6_final_ecdf.pdf` | scene gain (dB) / cumulative probability | ECDF |
| F13 | `fig_w5_final_diagnostic.pdf` | Attenuation (dB) / latency (ms), cache (GiB) | 仅诊断；不是论文核心时延图 |

每张图都有矢量 PDF 和 300 dpi PNG；`figure_index.csv` 记录旧/新路径、轴标签、单位、
统计量、来源和验收状态。

## 关键数值（用于验收）

- 七档等权：Specialist **31.4317**、PRAF-S **31.3522**、配对增益 **1.736 dB**、
  SSIM **0.9208**、Q25 **77.81%**。
- 七档联合：点估计 **1.736020 dB**（由更高精度原值给出；用四位小数场景表重算为
  1.736014，差 6×10⁻⁶ dB），95% 场景 CI **[1.5225, 1.9732]**；27 个共同场景联合重采样、等权。
- 189/189 个场景×条件组合的均值增益均为正；场景均值范围 **0.7093–5.7309 dB**；
  总样本 **17,010**。
- Q25 严格为 `PSNR≥25 dB AND SSIM≥0.90`；−60 dB 的 SFP 约 **0.16%**、PRAF-S
  **53.33%**、整组错配约 **9.96%**。
- W4 正号损失：单 Key (4,4) px 平移 **0.087–0.222 dB**；整组错配 **1.048–1.887 dB**；
  −60 dB Q25 **53.3→10.0%**。

## W5 计时事实修正

第二轮 `summary.json` 中 `power_scheme` 与 `cpu_load` 实际为 `unavailable`，
因此**撤回**“约 7 倍差异来自平衡电源方案 / GPU SW power cap / 后台负载”的归因；
原因未确认，且运行状态与计时范围不同，绝对值不可直接横向比较。修正后的说明见
`w5r_timing_corrected.json`。

保留的可靠证据：

- 216 个真实目标/档 × 3 轮；在线模式重建 6 个参考并融合；目标与邻居 SFP 均来自
  `restored.npy` 缓存，**第二轮总时延不含 SFP 重新推理**。
- same cached prior 下，online 与 cache 输出最大像素差 **0**；相对原评估最大
  |ΔPSNR| **0.00066 dB**、最大 |ΔSSIM| **1.3×10⁻⁵**。
- 0 dB 单独 NAFNet SFP p50 **230.16 ms**；−60 dB 的匹配先验 checkpoint
  （`warp_neg60_cleankey_v2_20k`）已缺失，SFP 只能 cache-only。
- 完整缓存实际字节数：每档 restored **1,555,200,128 B**（1.45 GiB）、
  warped **9,331,200,256 B**（8.69 GiB），合计 **10.14 GiB**；这是完整缓存，
  不是单帧开销。
- 0 像素差只在同一缓存先验、同一参考集下成立，**不能**当作“重算 SFP 路径也一致”的证据。

**P1（受控重测功耗/频率/线程时间序列）未执行，标记 deferred**；不影响 P0 图表交付。

## 目录

```
source_data/                      第二轮源 CSV 快照
figure_index.csv                  逐图清单（轴/单位/统计/来源/验收）
fig_w1_final_*.pdf/.png           W1 三联、增益、CI 对照
fig_w3_final_joint_interval.*     W3 联合 bootstrap
fig_w2_final_*.pdf/.png           W2 四组与 −50 补充
fig_w4_final_*.pdf/.png           W4 错配与热图
fig_w6_final_*.pdf/.png           W6 场景增益、相关、rho、ECDF
fig_w5_final_diagnostic.*         W5 诊断
w5r_timing_corrected.json         W5 事实修正
audit.json                        轴/数值/文件/图像尺寸检查
manifest.json                     基线、源哈希、checkpoint 哈希、环境
```

## 复现

```powershell
$py = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'
& $py .\paper_figures_wired7_final.py
```

纯 CPU，约数秒；不加载模型、不读大缓存。

## 限制

- W5 只作为诊断；不同电源/线程/后台负载下不可横向比较；P1 未执行。
- W2 不重推理；原有 0/−60 面板的 ROI 数值中心不在 manifest 中，只保留生成规则。
- W4 为描述性；不声称因果或严格单调；专用模型只核验 0/−40/−60。
- W6 相关性不是因果；没有新增衰减档。
- 没有 wireless；没有向其它分支或论文仓库推送/提交/通知。
