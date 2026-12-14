# 工程统一目录布局（2026-12-06 更新）

当前工程的代码、数据、缓存、实验配置和文档统一以本目录作为根目录：

```text
C:\baidunetdiskdownload\kfm_restore_baseline
```

> 本文件在 2026-12-06 按当前磁盘实际内容重写。旧版本描述的是 MetaIoT 数据线
> （`metaiot_received_dataset`、`array_cache_*`、`array_cache_warped_*`），该数据
> 与缓存已不在本地；旧线的代码与结论保留，见 `docs/PROJECT_SUMMARY.md`。
>
> **2026-12-14 更新**：下文列出的 `data/analog_warped`（115.9 GB）以及本轮新增的
> `data/multi_channel_warped*` 参考缓存都已删除（评测完成，重建命令见
> [`runs/attenuation_300ksps_20261213/README.md`](../runs/attenuation_300ksps_20261213/README.md) §6
> 与 `runs/attenuation_300ksps_20261213/audit/deleted_caches_*.json`）。保留的是 teacher-only
> 先验（`data/analog_restored`、`data/multi_channel_restored*`）与图像源缓存
> （`data/analog_cache`、`data/multi_channel_cache`、`data/xiph_*`）作为重建输入。

## 1. 当前目录树

```text
kfm_restore_baseline/
├─ data/                                   # 本地数据缓存（不进 Git，约 152 GB，2026-12-13 清理后）
│  ├─ analog_cache/                        # 11.6 GB：clean + 5 档接收帧 memmap
│  │  ├─ clean.npy                         #   (270,100,240,320) uint8，GT
│  │  └─ noisy_{100..500}.npy              #   (270,100,240,320) uint8，实测接收帧
│  ├─ analog_restored/                     # 9.7 GB：24k 老师先验缓存（teacher-only）
│  │  └─ restored_{100..500}.npy           #   Key 帧也存老师输出
│  ├─ analog_warped/                       # 115.9 GB：Farneback 预对齐参考缓存
│  │  ├─ warped_neighbors_<rate>_6ref.npy  #   (270,100,6,240,320)，t±1/±2/±3
│  │  └─ warped_keys_<rate>_gop{5,10,20}.npy  # (270,100,2,240,320)，前/后 Key
│  ├─ xiph_cache/                          # 7.4 GB：Xiph 源数据（扁平索引 + splits/folds）
│  ├─ xiph_restored/                       # 6.2 GB：Xiph 单 split 的 teacher 先验
│  ├─ paper_figures_revision_20261210/     # 1.0 GB：仅 teacher/（A-S1 的 SFP 源与重建输入）
│  └─ gop_metadata/                        # GOP=5/20 的旧 metadata 视图（仅 README/summary）
├─ docs/                                   # 项目文档与论文图
├─ runs/                                   # 训练配置、指标 JSON、保留的 checkpoint（1.2 GB）
├─ configs/                                # 早期 B0/B1/B2 配置示例
├─ 根目录 *.py                             # 数据/模型/训练/评测/分析入口
└─ run_*.ps1                               # 历史批量流水线与收尾脚本
```

`data/` 下**不再有** `metaiot_received_dataset/`、`array_cache_*/`、
`array_cache_restored_*/`、`array_cache_warped_*/`。

## 2. 当前主线的数据流

```text
C:\baidunetdiskdownload\receivedImage          # 实测模拟源数据（BMP + 逐帧解码 JSON）
        │ build_analog_cache.py
        ▼
data/analog_cache                              # clean + 5 档接收帧 memmap
        │ train_analog.py --arch nafnet
        ▼
runs/analog_nafnet_24k_fft_v1                  # 单帧老师（24k 步 + 频谱损失）
        │ build_analog_restored_cache.py
        ▼
data/analog_restored                           # 全量先验（teacher-only）
        │ build_analog_warped_cache.py
        ▼
data/analog_warped                             # 6 路邻居 + GOP 5/10/20 的 Key 预对齐
        │ train_analog.py --arch burstk --neighbors -3,-2,-1,1,2,3
        ▼
runs/analog_burstk6_base64_48k{,_ssim}_v1      # 主模型（6.59 M，48k + EMA + 4k SSIM）
        │ evaluate_analog.py / evaluate_analog_key_robustness.py
        ▼
runs/*/test_best*.json、runs/key_robustness_gop*.json
```

外部数据源（只读，不参与 Git）：

```text
C:\baidunetdiskdownload\receivedImage          # 270 场景 × 100 帧 × 5 档速率
C:\baidunetdiskdownload\hybrid_receive         # 数据特性分析报告与原始 IQ 窗口
```

## 3. `runs/` 里保留了什么

当前磁盘保留约 1.2 GB；主模型与对照权重见 `docs/CLEANUP_2026-12-06.md` §3。

| 类别 | 目录/文件 |
|---|---|
| 主模型权重 | `analog_burstk6_base64_48k{,_ssim}_v1`、`..._seed2024{,_ssim}_v1` |
| Key 退化感知（§6.22） | `analog_burstk6_base64_48k_deg_v1`、`analog_burstk6_base64_48k_deg_ssim_v1` |
| 主模型对照 | `analog_burstk6_base48_30k{,_ssim}_v1`、`analog_burstk6_gop10{,_ssim}_v1` |
| 单帧基线 | `analog_nafnet_24k_fft_v1`（老师）、`analog_nafnet_v1`、`analog_nafnet_vanilla_v1`、`analog_b0_v1` |
| 已放弃路线 | 35 个实验目录**只删了 `.pt`**，`config.json`、`metrics.jsonl`、`test_best.json`、逐帧 dump 与配对 JSON 全部保留 |
| 旧 MetaIoT 线 | `b0_*`/`n0_*`/`warp_*`/`window_*` 等目录的配置与指标保留 |
| 汇总 JSON | `runs/key_robustness_gop{5,10}{,_base,_deg,_compare}.json`（§6.21/§6.22）、`runs/analog_burstk6_deg_compare.json`、`runs/analog_ensemble_seeds_gop*.json` 等 |

## 4. Git 边界

Git 保存代码、文档、实验配置、小型指标 JSON 和可复现说明；以下内容留在本地并由
`.gitignore` 排除：

```text
data/                      # 全部数据缓存（约 137 GB）
runs/**/*.pt               # checkpoint
runs/**/metrics.jsonl      # 高频训练日志
runs/**/*.samples.jsonl    # 逐帧指标 dump
array_cache_*/
__pycache__/
```

`.sandbox_acl_recovery/` 是本机沙箱的权限修复记录（2026-12-06），不进入 Git。

## 5. 历史记录

旧线（MetaIoT 320×180、8 个衰减条件）的目录布局与数据完整性校验（243,006 个文件、
13,738,646,892 字节、216,000 条 manifest、缺失 0）留在
`docs/PROJECT_SUMMARY.md` §2 与 `docs/PROTOCOL_FIX_2026-11-25.md` 中。
