# 配置目录说明

这里保存早期模型结构的最小配置示例：

| 文件 | 模型 |
|---|---|
| `b0.json` | 当前退化帧单帧恢复 |
| `b1.json` | 当前帧与前后 Key 拼接 |
| `b2.json` | 双向 Key memory |

正式实验的完整参数保存在 `runs/*/config.json`，因为正式运行还需要记录数据
条件、Key 来源、No-Key 过滤、array cache 和训练步数。
