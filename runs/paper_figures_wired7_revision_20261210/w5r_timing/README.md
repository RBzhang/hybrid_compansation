# W5-R：扩大真实帧计时（216 帧 × 3 轮）

- 状态：**pass**（同设备、batch=1、FP16、固定权重）
- 抽样：每档 27 场景 × 每场景 8 帧 = 216 个目标（规则在计时前固定）；预热 20 帧不计入；3 轮重复同一帧清单。
- 冷/热：首触 20 帧单独记录（`cold_timing.csv`），3 轮统计为热缓存。
- 分阶段：data（memmap 读取 + H2D）、SFP、Farneback+warp（实际 6 次/帧，逐帧记录）、fusion；总时间为逐帧 wall-clock，不是各阶段中位数相加。
- 目标与邻居 SFP 均来自 `restored.npy` 缓存；online 模式只重算 6 路光流与融合；precomputed 模式直接读 `warped_neighbors/keys.npy`。0 dB 额外单独测 NAFNet SFP；−60 dB 的 SFP 源 checkpoint（warp v2 20k）已删除，只能 cache-only。
- 不含网络传输、未来参考等待或 OS 级冷缓存清空；不能据此推导无线实时性。
- 恢复质量已与同帧原评估逐帧比对（`quality.csv`）；全部 3 轮保留，不剔除长尾。
- 异常：0 dB online 第 1 轮 p50 97.5 ms / p95 797.7 ms（前后半段双峰），第 2–3 轮稳定在 ~790 ms；未剔除，已记录。
- 与第一轮 W5 的 114/117 ms 相差约 7×：本次运行处于平衡电源方案且 GPU SW power cap 生效（见 `summary.json` 环境记录）；代码路径未变，绝对值不可直接比较。第 2–3 轮 p50 重复性在 1% 以内。
- 环境：32 CPU 线程、torch 2.11.0+cu128、CUDA 12.8、NVIDIA GeForce RTX 5070 Ti Laptop GPU；GPU/功耗状态见 `summary.json`。

## 文件

`frames_timing.csv`, `cold_timing.csv`, `round_summary.csv`, `stage_summary.csv`, `sfp_standalone.csv`, `quality.csv`, `summary.json`, `audit.json`, `fig_w5r_timing.pdf/.png`, `manifest.json`, `command.txt`
