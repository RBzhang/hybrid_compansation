# W4-R：参考错配与 Q25 失效范围

- 状态：**pass**（复用原七档诊断，无重跑）
- 损失定义：`diagnostic clean − variant`，正号=退化；全部相对同一诊断 clean。
- 单个 Key 空间平移（(4,4) px）：**0.087–0.222 dB**。
- 整组参考来自另一序列：**1.048–1.887 dB**。
- −60 dB Q25：**53.3% → 10.0%**。
- 诊断 clean 与正式表最大差见 `summary.json`，两者不混算。
- 专用模型仅列已核验的 0/−40/−60 dB，不外推七档；occlusion 只作关联性描述，不作因果。

## 文件

`data.csv`, `summary.json`, `audit.json`, `fig_w4r_mismatch.pdf/.png`, `manifest.json`, `command.txt`
