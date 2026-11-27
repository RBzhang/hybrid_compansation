# 协议修正：尾部 Key 截断与标签泄漏（2026-11-25）

本文件记录 2026-11-25 对 manifest 尾部 Key 规则的修正、修正的量化影响，以及在
修正后的 manifest 上重做的全部主结果。所有旧数字仍可用
`data/metaiot_received_dataset/metadata_legacy` 复现。

## 1. 问题

旧版 `build_gop_metadata.py` 用下面的规则生成未来 Key 索引：

```python
prev_frame = (frame // gop) * gop
next_frame = min(((frame + gop - 1) // gop) * gop, 99)   # 旧规则
```

`99` 是序列的最后一个**帧**索引，而不是最后一个**Key**索引（GOP=10 时为 90）。
后果有两个：

1. **自引用**：`frame 99` 的 `next_key_index` 等于 99，而 99 本身
   `is_key=false`。在 `key_source=clean` 下，Dataset 会按
   `clean/<sequence>/00000099.png` 读取"未来 Key"，**这张图就是该样本的监督目标**。
2. **非 Key 帧当参考**：`frame 91..98` 的 `next_key_index` 全部是 99，即用一个
   `is_key=false` 的帧当"未来 Key"；它对目标帧只有 1–8 帧的时序距离，比真正的
   Key（间隔 10 帧）近得多，等价于给尾部帧发了一个比正常帧好得多的参考。

同时 `next_key_valid` 恒为 1，元数据门控无法知道"未来 Key 不存在"。

旧的 `analyze_condition_reference.py` 结果也受此影响：它报告的
`best_key_psnr = 18.97 dB` 实际上包含了这些"近距离伪 Key"，修正后为 17.47 dB。

## 2. 修正

`build_gop_metadata.py` 现在的规则：

```python
last_key = ((frames_per_sequence - 1) // gop) * gop          # GOP=10 -> 90
prev_frame = (frame // gop) * gop
if is_key:
    next_frame, next_valid = frame, 1
else:
    next_frame = min(((frame + gop - 1) // gop) * gop, last_key)
    next_valid = int(next_frame > prev_frame)                 # 尾部帧为 0
relative_time = 0.0 if is_key else (frame - prev_frame) / gop  # 尾部也单调
```

尾部帧因此得到 `next_key_index = prev_key_index = 90`、
`next_key_valid = 0`，模型仍然拿到形状合法的张量，但门控能通过元数据的
`next_key_valid` 维度知道"没有未来参考"。`relative_time` 改用标称 GOP 归一化，
保持尾部帧的取值单调（旧规则下尾部帧的 `relative_time` 全为 0）。

修正只改动尾部帧的 4 个字段，其余 14 万个训练记录逐字段一致：

| split | 记录数 | 受影响记录 | 变化字段 |
|---|---:|---:|---|
| train | 172,800 | 15,552 | `next_key_index` / `next_key_path` / `next_key_valid` / `relative_time` |
| val | 21,600 | 1,944 | 同上 |
| test | 21,600 | 1,944 | 同上 |

## 3. 修正后的校验

`validate_manifest.py` 新增泄漏与一致性检查，现在对修正后的 manifest 通过、对旧
manifest 明确报错（退出码 1）：

| 指标 | 旧 manifest | 新 manifest |
|---|---:|---:|
| `non_key_self_reference`（非 Key 帧的 next_key 指向自身） | **2,160** | **0** |
| `key_index_off_gop_grid`（Key 索引不在 GOP 网格上） | 19,440 | 0 |
| `non_key_without_future_key`（尾部无未来 Key，`valid=0`） | 0 | 19,440 |
| 文件缺失 / 序列划分交集 | 0 / 0 | 0 / 0 |

## 4. 量化影响

### 4.1 逐 run 影响（128×128 中心裁剪，测试集 No-Key）

| 条件 | run | 旧 PSNR | 新 PSNR | 变化 |
|---|---|---:|---:|---:|
| −70 dB | Warp v2（20k） | 23.8021 | **23.6933** | **−0.1088** |
| −70 dB | Warp v1（10k） | 23.3730 | **23.2860** | **−0.0870** |
| −60 dB | Warp v2（20k） | 26.6663 | 26.6663 | −0.0000 |
| −60 dB | Warp v1（10k） | 26.4024 | 26.4022 | −0.0002 |
| wireless | Warp v1 | 27.6039 | 27.6004 | −0.0036 |
| −50 dB | Warp v1 | 29.1416 | 29.1418 | +0.0002 |
| 0 dB | N1（Clean-Key） | 31.1736 | 31.1695 | −0.0040 |
| 所有条件 | N0 / NAFNet | — | — | **±0.0000** |

纯 No-Key 模型（N0、NAFNet）完全不受影响（它们根本不读 Key），这是修正只作用于
Key 分支的直接证据。影响集中在 **−70 dB 的 Warp**，也就是唯一"参考确实有用"的
条件。

### 4.2 逐帧影响（−70 dB Warp v2）

只有 `next_key_valid=0` 的 243 个尾部帧发生变化，其余 2,187 帧逐帧差值恒为 0：

| 帧号 | n | 平均 ΔPSNR | 中位数 |
|---|---:|---:|---:|
| 91 | 27 | −0.10 | −0.04 |
| 92 | 27 | −0.13 | −0.02 |
| 93 | 27 | −0.23 | −0.19 |
| 94 | 27 | −0.24 | −0.27 |
| 95 | 27 | −0.48 | −0.54 |
| 96 | 27 | −0.48 | −0.39 |
| 97 | 27 | −1.08 | −1.11 |
| 98 | 27 | −1.80 | −1.82 |
| 99 | 27 | **−5.25** | **−5.30** |

涨幅随"伪参考与目标的距离"单调变小直至归零：帧 99 的"未来 Key"就是它自己的
干净图，去掉后平均掉 5.25 dB；帧 91 只差 0.10 dB。这种形状只能由"模型学会了在
尾部帧复制近邻干净参考"来解释。

### 4.3 对 GOP 结论的影响（−70 dB）

GOP=5/20 的两个旧 checkpoint 在对应的修正 GOP 视图上重评，N0 完全不变：

| GOP | No-Key 数 | N0 | Warp（旧） | Warp（新） | 增益（旧） | 增益（新） |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2,160 | 22.438 | 24.335 | 24.208 | +1.897 | **+1.770** |
| 10 | 2,430 | 22.434 | 23.373 | 23.286 | +0.939 | **+0.852** |
| 20 | 2,565 | 22.440 | 23.047 | 22.957 | +0.607 | **+0.517** |

三个 GOP 各掉约 0.09 dB，**单调趋势与全部结论不变**：Key 越密，收益越大。

> **2026-11-27 更新**：本节仍是"旧 manifest 训练 + 修正 manifest 评测"的混合口径。
> 三个 GOP 已在各自的修正视图上重训（10k 步、全量验证、全帧），干净口径为
> **+1.675 / +0.969 / +0.203 dB**；其中 GOP=20 的旧值高估约 0.3 dB。详见
> `docs/GOP_RETRAIN_2026-11-27.md`。

## 5. 修正后的主结果（128×128 中心裁剪）

| 条件 | 输入 | N0 | NAFNet | Warp v1 | Warp v2 | Warp v2 − N0 |
|---|---:|---:|---:|---:|---:|---:|
| 0 dB | 22.667 | 31.148 | — | — | — | （N1：31.170，+0.021） |
| −50 dB | 22.699 | 29.107 | — | 29.142 | — | +0.035 |
| −60 dB | 19.840 | 26.449 | 26.627 | 26.402 | **26.666** | **+0.217** |
| −70 dB | 14.797 | 22.434 | 22.425 | 23.286 | **23.693** | **+1.259** |
| wireless | 19.931 | 27.412 | — | 27.600 | — | +0.188 |

−70 dB 的 Key 增益由 +1.368 dB 调整为 **+1.259 dB**；其余条件的结论不变。

## 6. 复现方式

```powershell
$py = 'C:\Users\ZY\Documents\Codex\2026-07-18\qin\kun\python.exe'

# 修正后的 manifest 已是默认：data/metaiot_received_dataset/metadata
& $py .\validate_manifest.py --data-root 'data/metaiot_received_dataset'

# 复现旧数字（对照）
& $py .\validate_manifest.py --data-root 'data/metaiot_received_dataset' `
  --metadata-dir 'data/metaiot_received_dataset/metadata_legacy'

& $py .\evaluate.py --data-root 'data/metaiot_received_dataset' `
  --metadata-dir 'data/metaiot_received_dataset/metadata_legacy' `
  --checkpoint '.\runs\warp_neg70_cleankey_v2_20k\best.pt' --model warp `
  --split test --condition=-70dB --crop-size 128 --batch-size 16 --workers 0 `
  --array-cache-root '.\data\array_cache_severe' --key-source clean --non-key-only `
  --out '.\runs\audit_protocol_fix\warp_neg70_legacy_crop128.json'

# 生成修正后的 GOP 视图
& $py .\build_gop_metadata.py --output-root 'data/gop_metadata/gop5_fix'  --gop 5
& $py .\build_gop_metadata.py --output-root 'data/gop_metadata/gop20_fix' --gop 20
```

对照结果文件：

```text
runs/audit_protocol_fix/warp_neg70_manifest_fix_impact.json   # 逐帧/逐帧号影响
runs/audit_protocol_fix/warp_neg70_{legacy,fixed}_crop128.json
runs/reaudit_2026_11_25/summary_crop128.json                  # 修正后主表
runs/reaudit_2026_11_25/gop_fixed/                            # 修正后 GOP 重评
```

## 7. 仍未处理的相关问题

- ~~**GOP=5/20 的模型是用旧 manifest 训练、在新 manifest 上评测的。**~~ **已于
  2026-11-27 解决**：三个 GOP 都在各自的修正 metadata 视图上重训 10k 步（GOP=10 用
  默认 manifest，全量验证、全帧评测），干净口径为 **+1.675 / +0.969 / +0.203 dB**。
  旧值（混合口径）中 GOP=20 的 +0.517 高估约 0.3 dB。见
  `docs/GOP_RETRAIN_2026-11-27.md`。
- 尾部帧占比与 GOP 成反比：GOP=20 时有 19/95（20%）的非 Key 帧没有未来 Key。
  论文中应当把这一点写进协议说明，而不是只报一个平均增益。
- 序列末端的 Key 本身（帧 90）仍然同时充当"前 Key"和"目标"的邻居，这属于数据
  切分语义问题，不影响当前结论，但值得在数据集文档中注明。
