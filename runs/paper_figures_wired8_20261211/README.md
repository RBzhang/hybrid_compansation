# 八档有线衰减论文结果（2026-12-11）

在原有七档有线结果上恢复并加入真实 **−30 dB** 条件。原始数据来自
`C:\baidunetdiskdownload\analog_video\receivedImage_-30dB`（27,000 个 320×180 L BMP），
`analog_video/source/` 与当前 `clean/` 全部逐哈希一致；`metadata_wired8/` 为八档有线、
216,000 条的版本化 manifest。原七档与 wireless 数据/文档/权重均未覆盖。

- 基线：`ccbe710`；数据恢复审计：`data_recovery/audit.json`
- 新 NAFNet：`runs/nafnet_neg30_v1/best.pt`，10k 步、train-only、val 选 best（val PSNR 31.16）
- PRAF-S：固定 `runs/window_v3_mixed_distill_nofilm_heavy_275k/best.pt`，未重训
- 八档：0/10/20/30/40/50/60/70 dB；不含 wireless

## 数据恢复与身份

- 原始 −30 dB 共 **27,000** 帧、1,584,306,000 B；全部 320×180 L；0 个坏文件。
- 复制到 `data/metaiot_received_dataset/noisy/-30dB/`，27,000 帧逐字节一致；
  transfer_inventory 的 20 个样本 SHA256 全部匹配。
- 此前遗漏原因：原始归档有 −30 dB，但本工程 `metadata/conditions.json` 与数据 README
  的条件白名单只列了 0/−10/−20/−40/−50/−60/−70/wireless；属于 manifest/导出白名单遗漏，
  不是采集缺失。原 `metadata/` 未修改。
- `metadata_wired8`：216,000 条，train/val/test 172,800/21,600/21,600；八档各 27,000；
  重复 0、缺失 0、split 序列交集为空；test 21,600 帧（2,160 参考 + 19,440 模拟）。

## 同条件核查（2026-12-11 补充）

- 同源/同几何/同 split：`source/` 与 `clean/` 27,000/27,000 帧 SHA256 一致；七档各抽
  1,350 帧与 `analog_video/receivedImage_*` 比对 0 不匹配；−30 的 27,000 帧复制 0 不匹配；
  全部 270×100、320×180、8-bit L、同一 ordinal 映射、GOP=10、2,160 参考/19,440 模拟。
- **评测口径修正**：此前官方 `evaluate.py` 复核误用了默认 `--crop-size 128`；
  七档历史 SFP 是全帧 320×180。已用 `--crop-size 0` 重跑 −30，得到
  **PSNR 30.2124 / input 23.4593 / SSIM 0.9025 / n=2,430**，与七档全帧一致。
- **训练协议**：−30 NAFNet 10k、batch16、crop128、lr2e-4、seed1234、全 val 选 best，
  与 0/−10/−20 一致；−40/−50 历史配置为 `val_batches=32`。
- **PRAF-S 条件槽**：loader 对 −30 回退到 0；改用 `--meta-condition-id 3` 重跑为
  31.4891 dB，与默认 31.4888 dB 差 0.0003 dB，条件槽影响可忽略。
- **仍不能证明**：归档各档在不同日期/时段采集，且没有逐档硬件设置日志；严格“同一物理
  session/完全同一设置”无法由现有数据证明。−30 的 flat-noise σ=3.54，高于 −20 的 2.46/
  −40 的 3.23，与模型在 −30 的下降一致。若要求严格同 session，需要采集日志或重新采集
  −30；不能用插值/复制/重标替代。
- 详细审计：[docs/WIRED8_NEG30_PROTOCOL_AUDIT_20261211.md](../../docs/WIRED8_NEG30_PROTOCOL_AUDIT_20261211.md)、
  `data_recovery/protocol_audit.json`。

## W1：八档模拟目标

| A (dB) | Raw | Analog+SFP | PRAF-S | gain | PRAF SSIM | Q25 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 23.007 | 31.895 | 33.425 | 1.530 | 0.9598 | 98.0% |
| 10 | 23.043 | 31.829 | 33.322 | 1.494 | 0.9571 | 97.0% |
| 20 | 23.301 | 31.868 | 33.179 | 1.311 | 0.9565 | 97.2% |
| 30 | 23.459 | 30.212 | 31.489 | 1.276 | 0.9189 | 87.7% |
| 40 | 23.235 | 31.532 | 32.892 | 1.360 | 0.9534 | 97.3% |
| 50 | 22.984 | 29.845 | 31.653 | 1.808 | 0.9374 | 94.9% |
| 60 | 20.056 | 27.213 | 29.525 | 2.312 | 0.8951 | 53.3% |
| 70 | 14.923 | 23.132 | 25.470 | 2.338 | 0.7862 | 6.9% |

- −30 dB 的 Specialist 没有可核验的专用权重，本轮**未补训专用模型**，因此 W1 图与表中
  Specialist 在 −30 留空；图只画 Raw/Analog+SFP/PRAF-S。不能用相邻档专用模型冒充 −30。
- PRAF-S 未见过 −30 dB；这是固定融合权重在新增衰减条件上的测试，不是八档联合训练。

![W1](fig_w1_wired8_panel.png)

## W3：八档场景统计

七档 + −30（新）共八档、每档 27 场景 × 90 模拟帧 = 19,440 帧。
27 个共同场景联合重采样 5,000 次，seed=20261211：

**八档联合增益 1.6786 dB，95% 场景 CI
[1.4683, 1.9147]**。

| A (dB) | frame ΔPSNR | frame 95% CI | scene 95% CI | win rate |
|---:|---:|---|---|---:|
| 0 | 1.530 | [1.5012, 1.56] | [1.3539, 1.7198] | 98.7% |
| 10 | 1.494 | [1.4627, 1.5248] | [1.3121, 1.6946] | 97.7% |
| 20 | 1.311 | [1.2828, 1.3396] | [1.1458, 1.4919] | 98.6% |
| 30 | 1.276 | [1.2418, 1.312] | [1.1042, 1.4646] | 89.8% |
| 40 | 1.360 | [1.3299, 1.3905] | [1.1843, 1.5539] | 97.5% |
| 50 | 1.808 | [1.7719, 1.8446] | [1.6039, 2.0335] | 98.1% |
| 60 | 2.312 | [2.2616, 2.3615] | [2.0299, 2.6101] | 98.0% |
| 70 | 2.338 | [2.2578, 2.4183] | [1.9367, 2.8028] | 92.0% |

![W3](fig_w3_wired8_joint.png)

## W6：八档场景收益

`w3_scene_stats_wired8.csv` 为 216 行（8×27）。箱线/散点/均值 CI、rho、ECDF
均覆盖八档；30 dB 有 27 个真实散点。

![W6 scene](fig_w6_wired8_scene_gain.png)

![W6 ECDF](fig_w6_wired8_ecdf.png)

## W4 与定性

- W4 错配/偏移诊断只完成了七档（`w4_selected7/`），−30 dB **未执行**；引用时必须写
  “selected seven-condition”，不能声称八档。
- −30 dB 定性中位样本：`qualitative_neg30/neg30dB_median.png`
  （seq 262/frame 68，ΔPSNR +1.22 dB；high +2.86，low −0.26）。

## 文件

`w1_wired8.csv`、`w3_scene_stats_wired8.csv`、`w3_per_condition.csv`、
`summary.json`、`audit.json`、`manifest.json`、`figure_index.csv`、
`fig_w1_wired8_panel.*`、`fig_w3_wired8_joint.*`、`fig_w6_wired8_*.*`、
`w4_selected7/`、`qualitative_neg30/`、`data_recovery/`（含 `protocol_audit.json`）、
`neg30/`（含官方全帧 `official_nafnet_test_fullframe.json` 与 `praf_cid3_test.json`）。

## 复现

```powershell
# 数据恢复审计（不复制时可加 --verify-only）
$py .\prepare_wired8_neg30.py --verify-only
# NAFNet -30（10k，train-only，val 选 best）
$py .\train.py --data-root data/metaiot_received_dataset --metadata-dir data/metaiot_received_dataset/metadata_wired8 --condition=-30dB --model nafnet --steps 10000 --batch-size 16 --crop-size 128 --workers 0 --lr 0.0002 --eval-every 1000 --val-batches 0 --key-source noisy --non-key-only --array-cache-root data/array_cache_wired8_neg30 --preload-arrays --seed 1234 --out runs/nafnet_neg30_v1
# 官方全帧 SFP 测试（必须 --crop-size 0，与七档一致）
$py .\evaluate.py --data-root data/metaiot_received_dataset --metadata-dir data/metaiot_received_dataset/metadata_wired8 --condition=-30dB --model nafnet --base 32 --crop-size 0 --checkpoint runs/nafnet_neg30_v1/best.pt --array-cache-root data/array_cache_wired8_neg30 --non-key-only --batch-size 16 --per-sample-out runs/nafnet_neg30_v1/test_best.samples.jsonl --out runs/nafnet_neg30_v1/test_best.json
# 修复/预对齐缓存与 PRAF-S 评测见 README 的命令记录
$py .\evaluate_wired8_neg30.py
$py .\build_wired8_results.py
```

## 限制

- −30 Specialist/W4 未补齐；不把七档对照均值与 −30 拼成八档均值，也不声称八档全部训练覆盖。
- PRAF-S 的 condition-id 槽没有 −30 标签，loader 回退到 0；最终模型无 FiLM，A1 消融显示
  条件标签影响很小，但 −30 仍是未见条件测试。
- NAFNet −30 为 10k 协议；−30 的 SFP/PRAF 数值低于相邻 −20/−40，可能是该档采集/退化
  特性，未用 test 调参，原样报告。
- 严格“同一物理 session/同一硬件设置”未被归档证明；各档采集日期不同且无设置日志。
  若该条件是硬性要求，需要重新采集 −30 或提供采集日志；当前结果只能声称同源/同协议。
