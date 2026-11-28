# 工程统一目录布局

当前工程的代码、数据、缓存、实验配置和文档统一以本目录作为根目录：

```text
C:\baidunetdiskdownload\kfm_restore_baseline
```

目录结构：

```text
kfm_restore_baseline/
├─ data/
│  ├─ metaiot_received_dataset/   # 原始 MetaIoT 数据副本，约 13.7 GB
│  │  ├─ metadata/                # 当前默认（修正尾部 Key 后）manifest
│  │  └─ metadata_legacy/         # 旧 manifest，用于复现 2026-11-07～11-09 数字
│  ├─ array_cache_0dB/            # 0 dB 训练 memmap
│  ├─ array_cache_mild/           # -40 dB 训练 memmap
│  ├─ array_cache_severe/         # -50/-70 dB、wireless 训练 memmap
│  ├─ array_cache_neg60_transfer/ # -60 dB 训练 memmap
│  ├─ array_cache_restored_<cond>/ # 两遍推理的修复邻居缓存（0/-40/-50/-60/-70/wireless）
│  ├─ array_cache_warped_<cond>/   # 预对齐参考缓存（v3，Farneback warp，每条件约 8.7 GiB）
│  └─ gop_metadata/               # gop5/gop20（旧）与 gop5_fix/gop20_fix（修正）
├─ docs/                          # 项目总结、实验说明和论文图
├─ runs/                          # 训练配置、指标和本地 checkpoint
│  ├─ audit_protocol_fix/         # 旧/新 manifest 的 A/B 评测
│  ├─ reaudit_2026_11_25/         # 修正 manifest 上的全量重评与分析
│  ├─ seed_variance_2026_11_25/   # 随机种子方差训练
│  ├─ fidelity_2026_11_25/        # 保真度评测与三口径判定
│  └─ window_2026_11_25/          # 多帧窗口模型结果汇总
├─ configs/                       # 早期实验配置
├─ data.py / models.py / nafnet.py
├─ train.py / evaluate.py
└─ 其他验证、分析和可视化脚本
```

## 数据完整性

外部数据源：

```text
C:\baidunetdiskdownload\datakun\metaiot_received_dataset
```

已复制到：

```text
data/metaiot_received_dataset
```

复制后校验结果：

```text
文件数：243,006
总字节数：13,738,646,892
manifest 记录数：216,000
缺失文件：0
```

工程内的数据路径是后续训练、验证和测试的规范路径。外部目录保留为源数据
备份，不参与工程运行依赖。

## Git 边界

Git 保存代码、文档、实验配置、小型指标 JSON 和可复现的 metadata 说明；
原始图像、NumPy memmap、训练 checkpoint 和高频日志保留在本地并由
`.gitignore` 排除。

