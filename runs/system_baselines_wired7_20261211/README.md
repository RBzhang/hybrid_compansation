# 七档系统级对照：Pure Analog / Hybrid / Ideal Digital（2026-12-11）

按 [docs/SYSTEM_BASELINE_COMPARISON_20261211.md](../../docs/SYSTEM_BASELINE_COMPARISON_20261211.md)
执行。基线 `7faa8d7`；仅本分支、仅 320×180 七档受控有线衰减；不重训、不换权重、
不展示 wireless。**这是同一批成功采集视频上的离线系统对照，不是实际数字 PHY 链路测量。**

## 系统定义

| 方法 | 定义 | 数字参考 |
|---|---|---|
| Pure Analog | 所有时刻使用真实模拟接收 `noisy`（含参考位置） | 0 |
| Analog + SFP | 每个时刻由真实模拟 `noisy` 经匹配 NAFNet 恢复，含参考位置；**不读 GT/Key** | 0 |
| Proposed Hybrid | 真实数字参考位置用 GT；其余 2,430 个位置用最终无 FiLM PRAF-S 的原逐帧 dump（原匹配先验/邻居/warp） | 270/2700 |
| Ideal Digital (GT) | 所有位置用 GT，作为无损上界假设 | 2700/2700 |

- 两个统计口径：**完整视频** 2,700 帧/档（18900 总）、**模拟目标** 2,430 帧/档（17010 总）。
  完整视频是同一批成功采集的离线拼接，不代表实际交付视频或成功率。
- 30 dB 未测，不补点；无 wireless。
- 历史非参考均值仅作身份检查：Raw **21.507**、Analog+SFP **29.616**、Hybrid **31.352 dB**、
  Q25 **77.81%**、配对增益 **1.736020 dB**；本轮重算差 ≤1.5×10⁻⁴ dB。

## 完整视频指标

`MSE` 为 [0,1] 归一化；`pooled PSNR = 10log10(1/mean MSE)`，与逐帧 PSNR 均值分开。
GT 的 MSE=0、SSIM=1、Q25/Q30=100%；PSNR 为 ∞（JSON `null` + `is_lossless`，CSV `inf`），
不设 60/100 dB 截断，也不参与有限均值。

| A (dB) | Raw SSIM | SFP SSIM | Hybrid SSIM | Hybrid MSE | Hybrid pooled PSNR | Hybrid Q25 | Ideal SSIM / MSE / Q25 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.6927 | 0.9459 | **0.9639** | 0.000559 | 32.528 | 98.22% | 1 / 0 / 100% |
| 10 | 0.6926 | 0.9432 | **0.9614** | 0.000599 | 32.223 | 97.33% | 1 / 0 / 100% |
| 20 | 0.6997 | 0.9433 | **0.9608** | 0.000601 | 32.210 | 97.52% | 1 / 0 / 100% |
| 40 | 0.6909 | 0.9373 | **0.9580** | 0.000645 | 31.904 | 97.56% | 1 / 0 / 100% |
| 50 | 0.6284 | 0.9048 | **0.9436** | 0.000767 | 31.152 | 95.37% | 1 / 0 / 100% |
| 60 | 0.4089 | 0.8206 | **0.9056** | 0.001174 | 29.305 | 58.00% | 1 / 0 / 100% |
| 70 | 0.1932 | 0.6585 | **0.8076** | 0.003148 | 25.020 | 16.19% | 1 / 0 / 100% |

- 完整视频中 Hybrid 的 SSIM 按 `(sum_A SSIM + N_R)/N_total` 计算；参考位置按 GT 计入 SSIM=1、MSE=0。
- 模拟目标的四方法数值、逐场景统计、逐帧值分别在 `per_condition.csv`、`per_scene.csv`、
  `frames_full.csv` 中；完整视频的 Raw/SFP 均值也在 `per_condition.csv`。
- 完整视频与模拟目标数值不同是参考位置计入造成的，不能把两者拼成同一均值。

![W-S2](fig_ws2_full_video_metrics.png)

## 数字有效载荷（未压缩 8-bit 灰度）

- 单帧 320×180×8 = **57,600 B = 56.25 KiB**。
- 每 100 帧：Pure Analog / Analog+SFP **0**；L10 Hybrid **562.5 KiB**；
  Ideal Digital **5,625 KiB**。
- 完整 2,700 帧：Hybrid **15,187.5 KiB**，Ideal **151,875 KiB**；相对全数字减少 **90%**。
- 这是**未压缩数字 payload**，按真实参考帧身份计数；不是空口时间/带宽、压缩率、PER、
  重传、功耗或交付率结论。详见 `payload.csv`。

## GT 泄漏审计

- 既有 `restored_*` 缓存由 `build_restored_cache.py` 以 `output[:] = clean` 初始化并跳过 Key，
  因此 **7/7 档的 270 个参考位置全部等于 GT**（`gt_leak_fraction=1.0`）。这些缓存**没有**
  用于 Analog+SFP。
- 本轮 Analog+SFP 重新用 NAFNet 对 **2,700 帧/档**逐帧推理，输入只有真实 `noisy`，
  不使用 Key/clean；在 270 个参考位置上与 GT 完全相等的帧数为 **0/270**（7 档均如此）。
- 参考集合与模拟目标集合互斥，并集为完整集合；每档 2,700 帧、27 场景×100 帧；
  重复/缺失均为 0；Hybrid dump 的 2,430 个非参考键与模拟集合完全一致。
- PRAF dump 的 PSNR 与 `(rmse_255/255)^2` 反算 PSNR 最大差 **6×10⁻⁶ dB**。

## W-S3 定性对照

复用 F-W2 的四组（0 dB median、50 dB median、60 dB high、60 dB low），不改 scene/frame/ROI，
只把四列标注为 **Pure Analog (input) / Analog + SFP / Hybrid (PRAF-S) / Ideal Digital (GT)**。
这些是模拟目标时刻的理想数字上界对照，不是实际数字解码结果；参考位置的 Hybrid 用 GT。

![W-S3](fig_ws3_qualitative.png)

## W-S4（可选）

仅数字参考插帧（hold-last / 双参考线性插值）未执行，标记 **deferred**；不影响 P0 三系统对照。

## 文件

```
summary.json              完整/模拟两套聚合、GT 审计、历史检查
per_condition.csv         7 档 × 2 口径 × 4 方法
per_scene.csv             189 行（7×27）完整/模拟逐场景指标
frames_full.csv           18,900 行逐帧四种方法指标（GT 为 inf）
payload.csv               七档数字 payload 与 90% 减少量
fig_ws2_full_video_metrics.pdf/.png
fig_ws3_qualitative.pdf/.png
audit.json               身份、GT 泄漏、权重/缓存/数据哈希、覆盖
manifest.json             基线、权重 SHA256、环境、输出
figure_index.csv          逐图轴/单位/来源/验收
```

## 复现

```powershell
$py = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'
& $py .\system_baselines_wired7.py
```

只有 Analog+SFP 做新推理（7×2,700 帧，约 4 分钟）；其余为已有 dump/GT 的聚合。

## 限制

- Ideal Digital 是“GT 即无损数字帧”的假设上界，不代表实际数字链路抗衰减能力；
  无数字 PHY/压缩/PER/功耗证据，不推导吞吐、时延、能量或可靠性。
- 完整视频是同一成功采集样本的离线拼接，不代表实际交付视频或成功率。
- 不展示 wireless；30 dB 未测；不把帧当独立场景，场景统计按 27 个共同场景联合。
- W-S4 未执行；没有重训、换权重或跨仓库操作。
