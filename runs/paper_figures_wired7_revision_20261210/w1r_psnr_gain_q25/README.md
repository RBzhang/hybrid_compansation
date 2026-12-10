# W1-R：三联图（场景级 CI 为主）

- 状态：**pass**
- 七档等权：Specialist **31.432**、PRAF-S **31.352**、增益 **1.736 dB**、SSIM **0.9208**、Q25 **77.81%**。
- (a) Raw/SFP/Specialist/PRAF-S 绝对 PSNR；(b) PRAF-S 相对 SFP 的增益，误差棒为 27 场景 cluster bootstrap 95% CI；(c) 三种方法的 Q25。
- 帧级 CI 保留在 `data.csv`，并另出 `fig_w1r_ci_compare`，不与场景级 CI 混称。
- 配色与线型固定；共享图例；Q25 柱使用不同 hatch 以兼容黑白打印。

## 文件

`data.csv`, `summary.json`, `audit.json`, `fig_w1r_three_panel.pdf/.png`, `fig_w1r_ci_compare.pdf/.png`, `manifest.json`, `command.txt`
