# 300 kSPS 五档受控衰减：共享 SFP / PRAF 训练与测试

对应任务书：[`docs/ATTENUATION_300KSPS_TRAINING_TEST_PLAN_20261213.md`](../../docs/ATTENUATION_300KSPS_TRAINING_TEST_PLAN_20261213.md)
（上游证据：[hybrid_receive @58a2025](https://github.com/RBzhang/hybrid_receive/tree/58a2025f2412ab2204bc31b920502340f212da26)）。
本目录是**新的运行目录**，不覆盖任何历史结果；仅使用 320×240、8-bit 灰度、蛇形扫描的新采集，
不引入历史 320×180 顺序扫描数据，也不使用 main 分支的 PRAF-S 权重。

## 1. 状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| P0 数据身份 / 补采 / 缓存审计（§2） | **pass** | 270,000 条 manifest、567,000 文件 SHA-256、Raw PSNR 复现上游 0.0005 dB 内、GT 与旧缓存逐位一致 |
| 多通道图像缓存（§3） | **pass** | `data/multi_channel_cache`：clean + 5 档衰减 uint8 memmap，12.4 GiB |
| A1 SFP 训练（§4.1） | **pass** | 12k@2e-4 + 12k@1e-4(FFT 0.05) = 24k；val 条件等权 25.48，曲线 14k 后平台故不续 36k/48k |
| A1 teacher-only 先验缓存（§4.2） | **pass** | 五档各 27,000 帧，coverage 满，抽样复算 max 1 LSB、>1 LSB 帧 0 |
| A1 预对齐缓存（§4.2） | **pass** | L=10 六邻居 + Key；L=5/20 Key（同权重密度消融用） |
| A1 PRAF 训练（§4.3） | **pass** | base64、48k + 4k SSIM、EMA；val 29.78（EMA） |
| A1 测试矩阵（§5.1–5.2） | **pass** | L=5/10/20 同帧结果 + 配对 CI + 完整系统 + 参考-only + 补采敏感性 |
| R0 固定权重对照 | **pass** | 历史 SFP/PRAF 在新域自建缓存：PRAF 26.85（A1 29.85，−3.00），跨信道迁移不足 |
| U1 十条件统一模型 | **pass** | 新五档 29.77（A1 29.85，−0.0748）、旧五档 29.33（上轮单族 29.34，−0.01）；十条件 PRAF−SFP **+5.12** |
| 2026-12-14 第二轮修订 | **pass（P0）/ 进行中（P1）** | 见 [`revision_20261214/README.md`](revision_20261214/README.md)：P0-A1 数值修正与自动核对、P0-A2 固定 SFP 元数据重算、P0-A3 缓存/槽位/溯源、P0-B1 U1 十条件全密度、P0-B2 补采敏感性 T/C/W/W-all；P1-A M0–M3、P1-B 见该 README |
| P1-G2 留出 90 dB | **pass** | 90 dB 档 PRAF 23.96（A1 26.70，−2.74、Q25 归零）；其余四档 +0.06~+0.27 |
| P1-G1 留出 70 dB | **pass** | 70 dB 档 PRAF 30.65（A1 30.81，−0.16）；其余档 −0.05~+0.09，等权 −0.03 |
| P1-D2 误差结构 | **pass** | `metrics/error_structure_a1.{json,csv}`（Raw/SFP/PRAF 三臂） |
| P1-D3 估流可靠性 | **pass** | `metrics/alignment_a1.{json,csv}`、`metrics/a1_oracleflow_l10.json`（oracle 仅 +0.33 dB） |
| P1-D1 专用 SFP | **pass** | 0/80/90 专用 12k SFP vs 共享：+0.002 / −0.033 / +0.10 dB（`metrics/d1_specialist_*.json`） |
| P1-G3 / D4 / D5 | deferred | 见结果文档 §12.5（D4 前置条件不满足） |

## 2. 数据身份（P0 硬门槛，`audit/dataset_audit.json`）

| 项 | 结果 |
|---|---|
| 条件数 | 10（5 历史速率 `orig_r100…r500` + 5 新衰减 `att_r300_a000/a060/a070/a080/a090`） |
| 每条件 | 270 场景 × 100 帧 = 27,000 BMP + 27,000 JSON，缺失/重复 0 |
| GT | `receivedImage/GT_320x240`，27,000 张 8-bit 灰度 PNG，缺失 0 |
| 帧头 / JSON | 320×240 / 8-bit；`pixel_rate_hz` 逐档匹配（新档全部 300,000）；`frame_byte_slots=100000`；`scan_order=serpentine`；问题 0 |
| 划分 | train 000–215 / val 216–242 / test 243–269，三者交集为空，十个条件共享 |
| 哈希 | 567,000 个文件的 SHA-256（图像 + 逐帧 JSON）；索引哈希见 §7 |
| 90 dB 补采 | 275 条（V1 273 / V2 2），目标帧全部存在；按 split：train 220 / val 29 / test 26 |
| 旧缓存桥接 | `data/analog_cache` 的 clean 与 5 档 noisy 与原始 BMP/PNG **逐位相同**（13.8 万帧全查，mismatch 0） |

**Raw PSNR 交叉核对**（全部 27,000 帧/档，复算上游表）：

| 条件 | 本目录 per-frame 均值 | 上游 | 差 | pooled PSNR |
|---|---:|---:|---:|---:|
| 0 dB | 21.0428 | 21.043 | −0.0002 | 20.5139 |
| 60 dB | 21.0379 | 21.038 | −0.0001 | 20.5090 |
| 70 dB | 20.9988 | 20.999 | −0.0002 | 20.4798 |
| 80 dB | 20.5995 | 20.600 | −0.0005 | 20.1639 |
| 90 dB | 18.0830 | 18.083 | 0.0000 | 17.8954 |

> 上游表用的是**逐帧 PSNR 再平均**；`−10·log10(mean MSE)`（pooled）在本数据上低 0.19–0.53 dB。
> 两者都记录，交叉核对只比同口径。后续报告按 §5.3 分开写，不混用。

## 3. 与任务书假设的差异（以本机实际为准）

| 项 | 任务书假设 | 本机实际 |
|---|---|---|
| 数据根 | `receivedImage/newsample/...` | `C:\baidunetdiskdownload\newsample\300KSPS_<A>dB`（与 `receivedImage` 同级），GT 在 `receivedImage\GT_320x240` |
| 旧五档速率 | `receivedImage/receive_REDS` | 一致（`<rate>KSPS/<scene>/<frame>.bmp+.json`） |
| 90 dB 补采源 | `receivedImage/V1`、`V2` | 本机 `V1` 只剩 7 个样本；补采结果已落在 `newsample/300KSPS_90dB` 的目标路径上，来源清单用于标记身份而非逐位比对 |
| 新 0 dB 与旧 300 kSPS | 不自动视为同一采集 | 实测不是同一批（同帧最大差 39 灰阶），`capture_id` 已分开 |
| IQ 目录 | `new_IQ_REDS_select` / `new_IQ_test` | 存在（各 5 档 × 3 次重复）；P0 训练不使用，仅按 §2.3 记录排除规则 |

## 4. 配置与命令（可复跑）

环境：`C:\Users\ZY\.conda\envs\kun\python.exe`（Python 3.12.13 / torch 2.11.0+cu128 / cv2 5.0.0）。

```powershell
$py = 'C:\Users\ZY\.conda\envs\kun\python.exe'

# P0 审计（结构 + 567k 文件哈希 + Raw PSNR + 旧缓存桥接）
& $py build_multi_channel_manifest.py --out runs/attenuation_300ksps_20261213 `
  --retransmission-csv runs/attenuation_300ksps_20261213/audit/300KSPS_90dB_retransmission_sources.csv `
  --hash full --raw-psnr full --workers 4

# 图像缓存（clean + 5 档衰减）
& $py build_multi_channel_cache.py --out data/multi_channel_cache `
  --manifest runs/attenuation_300ksps_20261213/manifest.csv.gz --include-clean --workers 4

# A1 SFP 阶段 1（12k，lr 2e-4，全 100 帧训练）
& $py train_analog.py --dataset multi_channel --arch nafnet --base 32 `
  --conditions att_r300_a000,att_r300_a060,att_r300_a070,att_r300_a080,att_r300_a090 `
  --cache-root data/multi_channel_cache --gop 10 --include-keys `
  --steps 12000 --batch-size 16 --crop-size 128 --lr 2e-4 --weight-decay 1e-4 `
  --hf-weight 0.1 --fft-weight 0 --seed 1234 --eval-every 3000 `
  --val-subset-per-condition 400 --val-batch-size 8 --val-crop-size 0 `
  --out runs/attenuation_300ksps_20261213/a1_sfp
```

## 5. 主要结果（L=10，测试集，每档 2,430 非参考帧）

| A (dB) | Raw | SFP | **PRAF** | PRAF−SFP | SSIM（PRAF） | Q25 | A1−R0（PRAF） |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 21.31 | 26.01 | **31.16** | +5.15 | 0.929 | 80.3% | +3.50 |
| 60 | 21.31 | 25.94 | **31.13** | +5.19 | 0.928 | 80.0% | +3.44 |
| 70 | 21.27 | 25.51 | **30.81** | +5.30 | 0.922 | 76.2% | +2.92 |
| 80 | 20.88 | 24.09 | **29.43** | +5.35 | 0.895 | 54.1% | +0.32 |
| 90 | 18.27 | 21.84 | **26.70** | +4.86 | 0.826 | 11.0% | +4.81 |
| **等权** | 20.61 | 24.68 | **29.85** | **+5.17** | — | — | **+3.00** |

密度（同一权重）：L=5/10/20 → **31.2792 / 29.8484 / 28.4904**（等权）。完整视频 SSIM：Hybrid
0.9411 / 0.9097 / 0.8726，Pure Analog 0.5191，Analog+SFP 0.7273，Ideal Digital 1.0。

**U1 十条件统一模型**（`metrics/u1_*`、`u1/`）：新五档 **29.77**（A1 29.85，−0.0748）、旧五档 **29.33**
（上一轮单族模型 29.34，−0.01），十条件 PRAF−SFP **+5.12 [+4.53, +5.80]**、逐帧 PRAF>SFP 比例
100 kSPS 99.9588%、其余九档 100%（270/270 指场景–条件平均增益为正）；
密度 L=5/10/20 = 31.21 / 29.77 / 28.41（U1 − A1 = −0.0696 / −0.0748 / −0.0789，**不是正增益**）。
**一个模型覆盖十个条件，代价约 −0.07～−0.08 dB（新五档）；0 dB 单档差约 −0.203 dB，不能说全部在 ±0.14 dB 内。**

完整表格、CI、图与定性面板见 `metrics/*.csv|json`、`u1/` 与 `figures/`；分析见
[`docs/ATTENUATION_300KSPS_TRAINING_RESULTS.md`](../../docs/ATTENUATION_300KSPS_TRAINING_RESULTS.md)。

## 6. 存储状态（2026-12-14 清理后）

评测已全部完成，按"只留生成代码与结果、中间缓存可删"的原则清理：

| 已删除（参考缓存） | 大小 | 删除记录 / 摘要归档 |
|---|---:|---|
| `data/multi_channel_warped`（A1，L5/10/20） | 77.2 GiB | `audit/cache_summaries/multi_channel_warped.summary.json` |
| `data/multi_channel_warped_g1` | 77.2 GiB | `audit/cache_summaries/multi_channel_warped_g1.summary.json` |
| `data/multi_channel_warped_g2` | 77.2 GiB | `audit/cache_summaries/multi_channel_warped_g2.summary.json` |
| `data/analog_warped`（上一轮历史基线） | 115.9 GiB | `audit/cache_summaries/analog_warped.summary.json` |
| `data/multi_channel_warped_u1`（更早） | 193.1 GiB | `audit/cache_summaries/multi_channel_warped_u1.summary.json` |

共释放约 **540 GiB**，删除清单与逐条重建命令在 `audit/deleted_caches_{u1,p1,20261214}.json`，
`audit/cache_provenance.json` 的 `reference_caches_status` 标注了每个已删缓存的归档摘要。

**保留**（重建输入，约 93 GiB）：`data/multi_channel_cache`（clean + 5 档衰减 11.6 GiB）、
`data/multi_channel_restored{,_g1,_g2,_u1}`（teacher-only 先验 48.4 GiB）、`data/analog_cache` 与
`data/analog_restored`（21.3 GiB）、`data/xiph_cache`/`xiph_restored`（13.6 GiB）、
`data/paper_figures_revision_20261210`（1.0 GiB）。所有 `runs/` 结果、逐帧 dump、图与权重未动。

重建任一参考缓存只需其先验（约 15 分钟/5 条件/单 L）：
`python build_multi_channel_warped_cache.py --restored-root data/multi_channel_restored --out data/multi_channel_warped --gops 10 "--offsets=-3,-2,-1,1,2,3" --workers 6`
（G1/G2 换对应 `_g1`/`_g2` 根目录）。若连先验也要删，可由检查点重建（约 37 分钟/五条件）：
`python build_multi_channel_restored_cache.py --checkpoint <run>/best.pt --arch nafnet --base 32 --gop 10 --conditions <五档> --out data/multi_channel_restored`
（G1/G2/U1 换对应输出根目录；U1 是十档，需加 `--allow-orig`。）

## 7. 产物哈希（可复现索引）

| 文件 | SHA-256 |
|---|---|
| `manifest.csv.gz` | `4a932f03920d7efd02881315af824ba49044f6fbad4618b428c8c0260feb89b6` |
| `audit/file_hashes.csv.gz`（本地保留，24.8 MB） | `1df488c54d580b01bf479ba9c75469fbb0fd2d968dea87440bc388f45668925f` |
| `audit/300KSPS_90dB_retransmission_sources.csv` | `6fc0d0a9040c3ead…`（完整值见 `dataset_audit.json`） |
| `data/multi_channel_cache/summary.json` | 见该文件的 `arrays[*].sha256` |

## 8. 需要固定下来的协议细节

- **先验与 L 无关**：SFP 的 12 维元数据里含 GOP 派生字段（Key 距离、`gop/10`），训练时固定
  `gop=10`；`build_multi_channel_restored_cache.py` 推理时也固定同一 gop。单帧先验因此是
  `f(noisy, rate, 固定 meta)`，与评测用的 L=5/10/20 无关，不存在"换 L 就要重建先验"的问题。
  这一点在 §4.1 要求审计的正是"NAFNet 是否真的用到 GOP 字段"——`AnalogNAFNet` 通过 FiLM 用到
  全部 12 维，所以固定为训练值，而不是按 L 重建。
- **A（衰减标签）不是输入**：五个新档的 `pixel_rate_ksps` 都是 300，`attenuation_db` 只用于
  采样/报告/选 checkpoint，不进入网络。
- **teacher-only**：先验缓存对 Key 位置也存 teacher 输出；当前 L 的 clean Key 在 loader 里替换
  邻居槽，L=5 的参考不会写进 L=10 的模拟位置。




