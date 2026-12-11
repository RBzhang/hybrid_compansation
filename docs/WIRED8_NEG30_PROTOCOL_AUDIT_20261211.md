# −30 dB 同条件核查与重新测试（2026-12-11）

本次补充回应“−30 dB 必须与其他档位在相同条件下取得”。结论分两层：

1. **数据内容/工程协议**：可验证为同一来源、同一几何/帧身份、同一 split/key 规则、同一训练/测试口径。
2. **物理采集的同一 session/同一硬件设置**：归档中没有逐档采集日志；且所有档位本身就是在不同日期、不同时段采集的。严格意义上的“同一 session”无法由现有归档证明。若这是硬性要求，需要采集日志或重新采集 −30 dB。

## 1. 可验证的同条件

- `analog_video/source/` 与当前 `clean/`：**27,000/27,000 帧 SHA256 一致**。
- 当前七档 `noisy` 与 `analog_video/receivedImage_*`：每档抽 1,350 帧（每序列 5 帧），**0 不匹配**。
- −30 dB 从归档复制到 `data/.../noisy/-30dB/`：**27,000/27,000 帧逐字节一致，0 不匹配**。
- 全部档位：270 序列 × 100 帧、320×180、8-bit L、同一 ordinal/本地帧号映射；同一 216/27/27 split、GOP=10、尾键 90。
- `transfer_inventory.json` 中 −30 dB 的 20 个样本 SHA256 全部匹配。
- 归档自带审计 `results/integrity/integrity_check.md` 为 PASS：243,000 行、0 重复、0 pairing issue、0 缺失、全部 320×180；−30 dB 包含在该审计中。

## 2. 不能证明的部分

归档文件的修改时间显示各档在不同日期/时段采集，例如：

| 档位 | 归档文件时间范围 |
|---|---|
| 0 dB | 2026-07-25 21:48 .. 07-26 02:59 |
| −10 dB | 2026-07-21 22:06 .. 07-22 03:12 |
| −20 dB | 2026-07-21 06:24 .. 11:31 |
| **−30 dB** | **2026-07-15 04:44 .. 09:52** |
| −40 dB | 2026-07-20 04:09 .. 09:16 |
| −50 dB | 2026-07-17 04:23 .. 09:30 |
| −60 dB | 2026-07-19 22:29 .. 07-20 03:37 |
| −70 dB | 2026-07-16 18:17 .. 23:24 |

这些是归档时间，不等于采集时间；但足以说明“所有档位同一 session”不成立。归档中没有逐档的增益、衰减器型号、光功率、温度、曝光等设置日志，因此**无法独立证明 −30 dB 的硬件设置与其余档完全一致**。

另外，归档自带审计显示 −30 dB 的 flat-noise MAD σ 为 **3.544**，高于 −20 dB 的 **2.464** 和 −40 dB 的 **3.234**。这与训练/测试中 −30 dB 的 SFP/PRAF-S 低于相邻档一致，说明该档噪声确实偏高；它可能是真实物理特性，也可能包含采集漂移，不能仅凭这一点判定是“不同条件”。

## 3. 已执行的训练/测试补充

### 3.1 NAFNet 的官方全帧测试

此前用 `evaluate.py` 复核时使用了默认 `--crop-size 128`（中心裁剪），而七档历史 SFP 指标是 **320×180 全帧、2,430 个非参考测试帧**。这是一个评测口径偏差，已修正：

```powershell
python evaluate.py --data-root data/metaiot_received_dataset `
  --metadata-dir data/metaiot_received_dataset/metadata_wired8 `
  --condition=-30dB --model nafnet --base 32 --crop-size 0 `
  --checkpoint runs/nafnet_neg30_v1/best.pt `
  --array-cache-root data/array_cache_wired8_neg30 `
  --non-key-only --batch-size 16 `
  --per-sample-out runs/nafnet_neg30_v1/test_best.samples.jsonl `
  --out runs/nafnet_neg30_v1/test_best.json
```

结果：**PSNR 30.2124、input PSNR 23.4593、SSIM 0.9025、n=2,430**，与七档全帧口径一致。
之前的 30.0147/23.1743 只是中心裁剪结果，已废弃。

### 3.2 训练协议对比

- −30 NAFNet：10,000 步、batch 16、crop 128、AdamW lr=2e-4、seed=1234、non-key only、全 val 选 best。
- 0/−10/−20：同 steps/batch/crop/seed/val_batches=0。
- −40/−50：同 steps/batch/crop/seed，但历史配置 `val_batches=32`。
- 因此 −30 与 0/−10/−20 的训练协议一致；没有在 test 上调参或选权重。

### 3.3 PRAF-S 条件槽敏感性

PRAF-S 的 `CONDITION_TO_ID` 没有 −30 标签，loader 回退到 0；最终模型无 FiLM。为验证该槽不是结果驱动因素，用 `--meta-condition-id 3`（−40 槽）重跑：

| 条件槽 | PSNR |
|---|---:|
| 0（默认/中性） | 31.4888 |
| 3（−40 槽） | 31.4891 |

差 **0.0003 dB**，条件槽影响可忽略；−30 仍是固定权重的**新增条件测试**，不是训练过的档位。

## 4. 结论与所需补充

- **可以确认**：−30 dB 是真实归档、与七档同源同几何同预处理；NAFNet 全帧测试已按同口径重跑；PRAF-S 条件槽差异可忽略。
- **不能确认**：−30 dB 与七档是否在同一物理 session/完全相同的硬件设置下采集；归档没有设置日志，且各档日期本就不同。
- 若“相同条件”是严格的**同一 session/同一硬件设置**要求，则当前归档不足以满足；需要提供采集日志或重新采集 −30 dB。不能用 −20/−40 插值/复制/重标替代。
- 在当前可验证范围内，八档结果保留，但 −30 相关结论应标注“同源同协议、物理 session 未证明”。

审计文件：`runs/paper_figures_wired8_20261211/data_recovery/protocol_audit.json`
