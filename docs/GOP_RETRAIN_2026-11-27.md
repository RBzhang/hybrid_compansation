# GOP 正式重训：GOP=5/10/20 在修正 manifest 上的单变量消融（2026-11-27）

本文补上此前唯一一处混合口径结果：GOP=5/20 的 Warp checkpoint 曾是"旧 manifest 训练、
修正 manifest 评测"。现在三个 GOP 各自在**自己的修正 metadata 视图**上重训（GOP=10 用
默认 manifest），N0 在同一 No-Key 帧集上重评，因此这一轮只变 GOP 一个变量。

## 1. 原问题

旧 `build_gop_metadata.py` 把"未来 Key"钳到 `frame 99`（帧索引，而非最后一个真实 Key）：

```python
next_frame = min(((frame + gop - 1) // gop) * gop, 99)   # 旧规则
```

受影响的非 Key 帧占比随 GOP 增大：GOP=5 是 4/80（5%）、GOP=10 是 9/90（10%）、
GOP=20 是 19/95（20%）。这些帧在**训练期**拿到的是一个 0–19 帧之外的近邻非 Key 帧作为
"未来参考"；帧 99 更是拿到了自身干净图。此前只用修正视图**重评**旧 checkpoint，
所以 11/7–11/9 的 GOP 表是混合口径：训练含泄漏、评测不含。

## 2. 协议

```text
模型/条件：ReferenceWarpNet，−70 dB，Clean-Key，non-key-only
训练：10,000 步，batch 16，crop 128，AdamW 恒定 lr 2e-4，seed 1234，
      全量验证（--val-batches 0 = 整个 val 划分），按 val 逐帧 PSNR 选 best
元数据：GOP=5 → data/gop_metadata/gop5_fix/metadata
        GOP=10 → 默认（已修正）manifest
        GOP=20 → data/gop_metadata/gop20_fix/metadata
N0：同一 checkpoint（runs/n0_neg70_nonkey_v1/best.pt）在每个 GOP 的 No-Key 子集上重评
评测：全帧 320×180，只统计 is_key=false；配对 bootstrap 5,000 次，逐帧胜率
```

## 3. 结果（干净口径，全帧）

| GOP | 帧数 | 输入 | N0 PSNR | Warp PSNR | **增益** | 95% CI | 胜率 | 中位数 | ΔSSIM | ΔMS-SSIM(std) |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 5 | 2,160 | 14.926 | 23.055 | **24.730** | **+1.675** | [+1.598, +1.753] | 86.2% | +1.232 | +0.0851 | +0.0408 |
| 10 | 2,430 | 14.923 | 23.051 | **24.020** | **+0.969** | [+0.922, +1.018] | 86.7% | +0.608 | +0.0548 | +0.0275 |
| 20 | 2,565 | 14.923 | 23.055 | **23.257** | **+0.203** | [+0.168, +0.237] | 57.4% | +0.075 | +0.0094 | +0.0067 |

SSIM / MS-SSIM 的配对胜率为：GOP=5 93.4% / 89.8%，GOP=10 95.5% / 92.7%，
GOP=20 69.2% / 60.4%。

单调性成立且比旧口径更陡：**1.675 → 0.969 → 0.203 dB**。GOP=5 与 GOP=10 的 N0 只差
0.004 dB（子集不同但难度一致），Warp 却差 0.710 dB —— 差额全部来自参考密度：Key 越密，
可供 warp 补全的内容越多，这与"参考净余量"的解释一致。

## 4. 与旧混合口径对照

旧 checkpoint 只有 128 裁剪的修正视图评测；为同口径比较，本轮补做了旧 checkpoint 的
**全帧**评测（`runs/reaudit_2026_11_27/legacy_warp_gop{5,20}_full.json`）：

| GOP | 旧训练+旧评测（裁剪） | 旧训练+新评测（全帧） | **新训练+新评测（全帧）** | 新 − 旧（全帧） |
|---:|---:|---:|---:|---:|
| 5 | +1.770 | +1.719（24.774） | **+1.675**（24.730） | −0.044 |
| 10 | +0.852 | +0.862（23.913） | **+0.969**（24.020） | +0.107 |
| 20 | +0.517 | +0.519（23.574） | **+0.203**（23.257） | −0.317 |

三点结论：

1. **GOP=5/10 的旧数字基本可信**：全帧差 −0.04 / +0.11 dB，量级与训练-评测口径差相当。
2. **GOP=20 的旧数字高估了约 0.3 dB**：干净口径下只有 **+0.203 dB**（95% CI
   [+0.168, +0.237]，中位数 +0.075，胜率 57.4%）。此前"+0.517 dB、GOP=20 仍保持
   显著正收益"的说法应修正为"仍显著但实际意义有限"——与 0 dB 上 N1 属于同一类：
   全帧 +0.162 dB、裁剪 +0.021 dB、逐帧获益率只有 37.9%，即均值由少数帧拉动，
   典型帧几乎没有变化。
3. **差值符号不一致**（−0.04 / +0.11 / −0.32），因此不能把差异全部归因于训练期泄漏：
   旧 run 同时用了 512 帧顺序子集做验证（`--val-batches 32`，见
   `docs/WINDOW_PROTOTYPE_V2_2026-11-26.md` §4.1），checkpoint 选择本身就能造成
   这个量级的波动。本轮只换训练/验证协议，无法把两个原因分离——这也不影响干净
   口径的数字。

## 5. 对既有结论的影响

| 原表述 | 修正后 |
|---|---|
| GOP 5/10/20 增益 +1.770 / +0.852 / +0.517（混合口径） | **+1.675 / +0.969 / +0.203**（干净口径，全帧） |
| "GOP=20 仍保持显著正收益" | 成立但很弱：+0.20 dB，中位数 +0.07，胜率 57% |
| "GOP 越小收益越大" | 成立，且差距比旧表更大（5 与 20 相差 1.47 dB） |

## 6. 本轮顺带修掉的两个工程缺陷

这一轮起跑和汇总时各暴露一个真实缺陷，均已修复：

1. **`train.py --val-batches 0` 等于"跳过验证"**（val 指标全 0.0，best.pt 按 0 分
   选择）。已与 `train_window.py` 统一为"≤0 = 全量 val"，默认值改为 0；
   `docs/WINDOW_PROTOTYPE_V2_2026-11-26.md` §4.1 已加更正。
2. **`paired_significance.py` 只算旧 3 尺度算术 MS-SSIM**，而 `evaluate.py` 报的是
   标准 5 尺度（`ms_ssim_std`）。本轮在汇总时发现两处数字不一致（+0.0663 vs
   +0.0408），已在配对脚本中补上 `ms_ssim_std` 并重跑三个 GOP 的配对检验；表 3 的
   ΔMS-SSIM 与 CI 均为标准口径。

## 7. 局限

- 只有 −70 dB 与 10k 步预算；window v2 没有做 GOP 消融（其 GOP=10 的 24.818 dB 不可
  与本表直接比较，参考邻居数不同）；
- 每个 GOP 只训一个 seed（−70 dB 的种子方差此前测得 0.005–0.011 dB，远小于本轮
  GOP 间差异，但 GOP=20 的 0.20 dB 只有该噪声的 20–40 倍，仍建议补一个 seed）；
- GOP=20 的尾部帧占 20%，其"无未来 Key"的协议差异在论文中必须单独写明。

## 8. 复现

```powershell
$py = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'

# 训练 + N0/Warp 全帧评测 + 配对检验 + 汇总（可断点续跑）
.\run_gop_fix_training.ps1

# 只重算汇总
& $py .\summarize_gop_fix.py `
  --out 'runs/gop_fix_comparison_neg70.json' `
  --markdown 'runs/gop_fix_comparison_neg70.md'

# 旧 checkpoint 的同口径全帧评测（本轮的对照）
foreach ($gop in 5, 20) {
  & $py .\evaluate.py --data-root 'data/metaiot_received_dataset' `
    --checkpoint "runs/warp_gop${gop}_neg70_v1/best.pt" --model warp `
    --split test --condition=-70dB --crop-size 0 --batch-size 16 --workers 0 `
    --array-cache-root '.\data\array_cache_severe' --key-source clean --non-key-only `
    --preload-arrays --metadata-dir "data/gop_metadata/gop${gop}_fix/metadata" `
    --out "runs/reaudit_2026_11_27/legacy_warp_gop${gop}_full.json"
}
```

## 9. 文件

```text
run_gop_fix_training.ps1                              # 重训 + 评测 + 配对 + 汇总（可续跑）
summarize_gop_fix.py                                  # 汇总表生成
runs/warp_gop{5,10,20}fix_neg70_v1/                   # 新 checkpoint + test_best.json
runs/n0_neg70_gop{5,10,20}fix/                        # 同一 N0 checkpoint 的逐 GOP 评测
runs/paired_significance_gop{5,10,20}fix_neg70.json   # 配对 bootstrap（含标准 MS-SSIM）
runs/gop_fix_comparison_neg70.{json,md}               # 汇总表
runs/reaudit_2026_11_27/legacy_warp_gop{5,20}_full.json  # 旧 checkpoint 全帧对照
```
