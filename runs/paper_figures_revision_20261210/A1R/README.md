# A1R: 严格保持参考源不变的估流目标消融

只切换估流目标（raw / SFP / GT-oracle），参考源严格按 dataset 的源映射表（数字 Key 与命中 Key 的邻居槽都用 clean Key 源）。

## 关键数字

基线复现：29.3398 dB （目标 29.34，差 0.0002）
- raw_independent: 28.896 dB，Δ=-0.444 CI[-0.646,-0.284]
- raw_digital_derived: 28.609 dB，Δ=-0.731 CI[-0.996,-0.516]
- raw_all: 27.429 dB，Δ=-1.911 CI[-2.420,-1.477]
- gt_all: 29.504 dB，Δ=+0.165 CI[+0.123,+0.206]

## 产物

- `figures\a1r_flow_source.pdf`
- `figures\a1r_flow_source.png`
- `praf_gt_all.json`
- `praf_raw_all.json`
- `praf_raw_digital_derived.json`
- `praf_raw_independent.json`
- `ref_quality.csv`
- `summary.json`
- `verification.json`
