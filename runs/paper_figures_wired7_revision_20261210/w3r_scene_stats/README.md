# W3-R：场景级统计独立复算与完整身份审计

- 状态：**pass**
- 输入：第一轮 W1 `data.csv`、W3 `frames.csv`/`scenes.csv`/`summary.json`，以及 7 档 × 3 来源（NAFNet 老师 / 专用 v3 / PRAF-S）原始逐帧 dump。
- 身份键：`(condition, sequence_id, frame)`；先按原始行计数检测重复，再建索引。
- 总量：7 档 × 2,430 帧 = **17,010**；每档 27 场景 × 90 帧；重复 0、缺失 0。
- Q25 定义：`PSNR >= 25 dB AND SSIM >= 0.90`（联合门槛）。
- 场景 bootstrap：5,000 次，seed=20261210；七档对共同 27 场景联合重采样、等权。
- 独立复算：点估计 **1.736 dB**，95% 场景 CI **[1.523, 1.973]**；与第一轮差 `{'point': 1e-05, 'ci_low': 4e-05, 'ci_high': 3e-05}`（frames.csv 四位小数舍入，随机序列相同）。
- 逐档场景统计：`scene_stats.csv`（189 行）。
- 审计：`audit.json`（含每档每来源的行数/唯一键/重复/场景数/哈希、W1 快照与 external 本地快照比对、Q25 联合/纯 PSNR 对照）。

## 文件

`scene_stats.csv`, `per_condition.csv`, `summary.json`, `audit.json`, `fig_w3r_bootstrap.pdf/.png`, `manifest.json`, `command.txt`
