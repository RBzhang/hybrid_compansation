# W2-R：四组定性图验收

- 状态：**pass**（复用已有图片，无重推理）
- 四组：0 dB median（268/54）、−50 dB median（269/84）、−60 dB high（249/42）、−60 dB low（259/63）。没有因为 −50 dB 暗部 ROI 或 −60 dB 低收益而删样本。
- 2×2 版式为双栏通栏宽度 7.16 in；列顺序 input / SFP / PRAF-S / clean；下排 64 px、5× 最近邻放大，位置规则为 PRAF-S 最大误差像素。
- 原有 0/−60 manifest 未记录 ROI 数值中心，因此不猜测坐标，只记录生成规则与来源。
- −60 low 的 ΔPSNR≈0，图中明确标注为近零收益，不称为失败（失败未定义）。
- 额外给出 −50 high/low 两张补充图，不取代预注册的 median。

## 文件

`data.csv`, `summary.json`, `audit.json`, `fig_w2r_four_groups.pdf/.png`, `fig_w2r_neg50_extra.pdf/.png`, `manifest.json`, `command.txt`
