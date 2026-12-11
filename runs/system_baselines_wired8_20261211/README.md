# 八档四系统完整视频对照（2026-12-11）

按 `docs/SYSTEM_BASELINE_COMPARISON_20261211.md` 扩展为八档有线衰减
（0/10/20/30/40/50/60/70 dB），沿用七个已通过的系统定义：

* Pure Analog：所有时刻真实 `noisy`（含参考位置）
* Analog + SFP：NAFNet 从真实 `noisy` 恢复，含参考位置，不读 GT/Key
* Hybrid：真实数字参考位置用 GT；其余 2,430 帧用固定 PRAF-S dump
* Ideal Digital：全 GT（无损上界假设）

完整视频 2,700 帧/档、八档 **21,600**；模拟目标 2,430/档、八档 **19,440**；
参考 270/档、共 **2,160**；27 共同场景。

## Full-video Hybrid

| A (dB) | Hybrid SSIM | Hybrid MSE | Hybrid pooled PSNR | Hybrid Q25 |
|---:|---:|---:|---:|---:|
| 0 | 0.9639 | 0.000559 | 32.528 | 98.2% |
| 10 | 0.9614 | 0.000599 | 32.2226 | 97.3% |
| 20 | 0.9608 | 0.000601 | 32.21 | 97.5% |
| 30 | 0.9270 | 0.001384 | 28.5879 | 89.0% |
| 40 | 0.9580 | 0.000645 | 31.904 | 97.6% |
| 50 | 0.9436 | 0.000767 | 31.1519 | 95.4% |
| 60 | 0.9056 | 0.001174 | 29.3051 | 58.0% |
| 70 | 0.8076 | 0.003148 | 25.0202 | 16.2% |

GT：MSE=0、SSIM=1、Q25/Q30=100%、PSNR=∞（JSON null，CSV inf）。
完整视频 Raw/SFP/GT 的全部数值见 `per_condition.csv`；逐帧见 `frames_full.csv`；
逐场景见 `per_scene.csv`。

## 数字 payload

单帧 56.25 KiB；每 100 帧 Hybrid 562.5 KiB、Ideal 5,625 KiB；L10 参考使未压缩
数字 payload 相对全数字减少 **90%**。不代表 PHY 速率/带宽/功耗/交付率。

## 定性

`fig_ws3_wired8_selected.pdf`：原代表样本（0/50/60 dB），明确 selected；
`fig_ws3_wired8_neg30.png`：真实 −30 dB 中位样本（seq 262/frame 68）。

## 限制

- GT 是理想数字参考假设，不是实测数字链路；完整视频是离线拼接。
- 不含 wireless；不推导实际吞吐、时延、能量或可靠性。
- W-S4 插值基线未执行。
