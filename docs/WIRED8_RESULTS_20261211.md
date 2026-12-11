# −30 dB 恢复与八档有线衰减结果（2026-12-11）

基线 `ccbe710`。用户确认原始采集包含 −30 dB；本地归档
`C:\baidunetdiskdownload\analog_video\receivedImage_-30dB` 内确有 27,000 个
320×180 L BMP，且 `analog_video/source/` 与当前 `clean/` 全部逐哈希一致。
本轮恢复该档并扩展为八档有线（0/10/20/30/40/50/60/70 dB，不含 wireless）。

## 1. 数据恢复

- 原始 −30 dB：27,000 帧，1,584,306,000 B，全部 320×180 L，0 坏文件。
- 复制到 `data/metaiot_received_dataset/noisy/-30dB/`，27,000 帧逐字节一致；
  `transfer_inventory.json` 的 20 个样本 SHA256 全部匹配。
- **遗漏原因**：原始归档包含 −30 dB，但本工程 `metadata/conditions.json` 与数据 README
  的条件白名单只有 0/−10/−20/−40/−50/−60/−70/wireless。属于 manifest/导出白名单遗漏，
  不是采集缺失；没有插值、复制或重标。
- 版本化 manifest：`data/metaiot_received_dataset/metadata_wired8/`，216,000 条，
  train/val/test 172,800/21,600/21,600；八档各 27,000；无重复、无缺失、split 序列交集为空。
- test：21,600 帧 = 2,160 参考 + 19,440 模拟目标，27 共同场景。
- 原 `metadata/`、七档/wireless 数据、权重和历史结果均未覆盖。

审计：`runs/paper_figures_wired8_20261211/data_recovery/audit.json`；
生成脚本：`prepare_wired8_neg30.py`。

### 1.1 同条件核查（补充）

- **可验证同条件**：`source/` 与 `clean/` 27,000/27,000 帧 SHA256 一致；七档各抽
  1,350 帧与 `analog_video/receivedImage_*` 比对 0 不匹配；−30 复制 27,000 帧 0 不匹配；
  同 270×100、320×180、8-bit L、ordinal 映射、split、GOP=10、2,160/19,440 测试口径。
- **评测口径修正**：官方 `evaluate.py` 默认 `--crop-size 128`（中心裁剪），与七档全帧
  不一致；已用 `--crop-size 0` 重跑 −30，得 **PSNR 30.2124 / input 23.4593 / SSIM 0.9025 /
  n=2,430**，与七档全帧一致。此前的 30.0147/23.1743 已废弃。
- **PRAF-S 条件槽**：默认回退 0 得 31.4888 dB；改用 `--meta-condition-id 3` 得 31.4891 dB，
  差 0.0003 dB，条件槽影响可忽略。
- **不能证明**：各档归档时间在不同日期/时段，且无逐档增益/衰减/光功率等设置日志；
  严格“同一物理 session/同一硬件设置”无法由归档证明。−30 的 flat-noise σ=3.54，
  高于 −20 的 2.46/−40 的 3.23，与模型在 −30 的下降一致。若严格同 session 是硬性要求，
  需采集日志或重新采集 −30；不能用插值/复制/重标替代。
- 详细：`docs/WIRED8_NEG30_PROTOCOL_AUDIT_20261211.md`、
  `runs/paper_figures_wired8_20261211/data_recovery/protocol_audit.json`。

## 2. 模型评价

- 新增 −30 dB NAFNet：10k 步、train-only、val 选 best（val PSNR 31.16），
  checkpoint `runs/nafnet_neg30_v1/best.pt`；仅用真实 noisy，不读 GT/Key。
- PRAF-S 仍为固定 `runs/window_v3_mixed_distill_nofilm_heavy_275k/best.pt`，
  未重训；−30 使用新 NAFNet 修复缓存 + Farneback 预对齐 + L10 输入槽。
- 共享 PRAF-S 训练时没有 −30 dB；这是固定融合权重在新增条件上的测试，不是八档联合训练。
- PRAF-S 的 condition-id 槽没有 −30 标签，loader 回退到 0；最终模型无 FiLM，
  A1 消融显示条件标签影响很小，但仍是未见条件。

## 3. 主要结果

### W1 模拟目标（2,430 帧/档）

| A (dB) | Raw | Analog+SFP | Specialist | PRAF-S | gain | PRAF SSIM | Q25 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 23.007 | 31.895 | 33.399 | 33.425 | 1.530 | 0.9598 | 98.0% |
| 10 | 23.043 | 31.829 | 33.270 | 33.322 | 1.494 | 0.9571 | 97.0% |
| 20 | 23.301 | 31.868 | 33.390 | 33.179 | 1.311 | 0.9565 | 97.2% |
| **30** | **23.459** | **30.212** | **31.459** | **31.489** | **1.276** | **0.9189** | **87.7%** |
| 40 | 23.235 | 31.532 | 33.021 | 32.892 | 1.360 | 0.9534 | 97.3% |
| 50 | 22.984 | 29.845 | 31.793 | 31.653 | 1.808 | 0.9374 | 94.9% |
| 60 | 20.056 | 27.213 | 29.635 | 29.525 | 2.312 | 0.8951 | 53.3% |
| 70 | 14.923 | 23.132 | 25.514 | 25.470 | 2.338 | 0.7862 | 6.9% |

−30 dB 的 SFP/PRAF-S 低于相邻 −20/−40，未用 test 调参，原样保留；这可能是该档
退化特性或 10k NAFNet 的欠拟合，需后续核查。专用 v3 −30 已按 18k 配方补训，
结果为 31.459 dB（与 PRAF-S 接近）。

### W3 场景统计

27 共同场景联合重采样 5,000 次、seed=20261211：
**八档联合 +1.6786 dB，95% 场景 CI [1.4683, 1.9147]**。
逐档场景表见 `runs/paper_figures_wired8_20261211/w3_scene_stats_wired8.csv`（216 行）。

### 完整视频四系统

完整视频 21,600 帧；Hybrid（参考位置 GT + PRAF-S）完整视频：

| A (dB) | SSIM | MSE | pooled PSNR | Q25 |
|---:|---:|---:|---:|---:|
| 0 | 0.9639 | 0.000559 | 32.528 | 98.2% |
| 10 | 0.9614 | 0.000599 | 32.223 | 97.3% |
| 20 | 0.9608 | 0.000601 | 32.210 | 97.5% |
| **30** | **0.9270** | **0.001384** | **28.588** | **89.0%** |
| 40 | 0.9580 | 0.000645 | 31.904 | 97.6% |
| 50 | 0.9436 | 0.000767 | 31.152 | 95.4% |
| 60 | 0.9056 | 0.001174 | 29.305 | 58.0% |
| 70 | 0.8076 | 0.003148 | 25.020 | 16.2% |

Raw/SFP/GT 与逐场景/逐帧数值见
`runs/system_baselines_wired8_20261211/{per_condition,per_scene,frames_full}.csv`。
数字 payload 仍为 L10 未压缩 8-bit：每 100 帧 Hybrid 562.5 KiB、Ideal 5,625 KiB，
减少 90%，不代表 PHY 速率/带宽/功耗。

## 4. 未完成与限制

- **Specialist −30**：已按 0/−10/−20 的 18k 配方补训并测试；W1 已有 Specialist 列。
- **W4 −30**：错配/偏移诊断只保留 selected 七档，未声称八档。
- **W6**：场景收益箱线/散点/均值 CI、rho、ECDF 已覆盖八档。
- **W-S3**：保留 selected 0/50/60 代表样本，另补 −30 中位样本（seq 262/frame 68）。
- **W-S4**：插值基线未执行（deferred）。
- **严格同物理 session**：未被证明；各档采集日期不同且无硬件设置日志。若这是硬性要求，
  需要重新采集 −30 或提供采集日志；当前八档结果只能声称同源/同工程协议。
- 完整视频是同一成功采集的离线拼接；Ideal Digital 是 GT 无损假设，不是实际数字链路；
  不推导吞吐、时延、能量或可靠性。不展示 wireless。

## 5. 产物

- `runs/paper_figures_wired8_20261211/`：W1/W3/W6 八档表与图、W4 selected7、
  `qualitative_neg30/`、`data_recovery/`、`neg30/`、README/audit/manifest/figure_index。
- `runs/system_baselines_wired8_20261211/`：四系统完整/模拟两套统计、逐帧/逐场景、
  payload、W-S2 图、W-S3 selected 与 −30 样本、README/audit/manifest/figure_index。

历史七档论文产物与“七档+wireless”训练/测试口径保持不变；本文件只描述新增八档有线结果。
