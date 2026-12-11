# 七档场景收益图完整条件修订要求（2026-12-11）

适用分支：main；基线 9aaaa941596803d9839d37f695c0c4d1c47a793a。本轮仅重绘与审计，不重训、不重新推理、不新增采集，不改任何原始数值及condition映射，不展示wireless。只在本仓库main提交并push；不访问、修改、同步或通知其他仓库。

## 1. 问题与数据依据

paper_figures_wired7_final.py 的 plot_w6() 第320行 focus = ["0dB", "-50dB", "-60dB", "-70dB"]，导致论文场景收益箱线/散点图遗漏10、20、40 dB。已核查 runs/paper_figures_wired7_final_20261210/source_data/w3r_scene_stats.csv：189行，七档各27个唯一场景，数据完整。原W3R逐档场景CI见 runs/paper_figures_wired7_revision_20261210/w3r_scene_stats/summary.json 的 per_condition。

## 2. 必做：全七档场景收益图

- 在 plot_w6 中区分 all_conditions = list(COLD) 与 focus（仅用于明确标注的代表性相关性分面）。fig_w6_final_scene_gain 必须迭代 all_conditions，而非 focus。衰减横轴为0、10、20、40、50、60、70 dB真实数值坐标，保留20到40的间距；30 dB未测，不补数据点。
- 每档27个场景均显示：箱线为分布，散点为逐场景平均配对PSNR增益（固定随机种子的轻微横向jitter），菱形为均值，纵向非对称误差棒为已有场景级95% CI。保持方法颜色、标记、黑白可辨性；不重新估计已有区间或删除离群点。箱线不重复显示离群标记，所有189个真实散点仍需展示。
- 采用真正适配IEEE双栏单栏宽约3.5英寸的画布（建议3.5×2.2英寸，实际字号至少7–8pt，按渲染效果调整）；缩短坐标标签为 Scene mean PSNR gain (dB) 和 Attenuation (dB)。删除顶部长说明及重复标题，箱线/散点/菱形含义写入独立图注草稿。确保首尾箱线、jitter、误差棒不被xlim裁切：原[-2,72]需适当放宽，如[-4,74]。七档刻度均可读，不减少数据点来腾空间。
- 图注建议：“七档受控有线衰减下27个共同测试场景的恢复收益分布（189个场景–条件组合）。箱线和散点表示逐场景平均配对PSNR增益，菱形及纵向误差棒表示均值及场景聚类95%置信区间。30 dB未测。”
- 保留旧图的历史版本；新产物放入 runs/paper_figures_wired7_full_conditions_20261211/，输出 fig_w6_final_scene_gain.pdf 及300dpi PNG，逐点CSV、逐档均值及CI、生成脚本和README/manifest。直接引用已有W3R数据，不需要模型权重或GPU。

## 3. 同一函数的其他图表核查

plot_w6 的同一 focus 还用于相关性散点分面、rho曲线及ECDF。不要简单把focus替换为COLD而保持原2×2分面（zip将静默截掉三档）。
- fig_w6_final_rho：按七档全量计算Pearson rho，真实衰减数值横轴，rho纵轴；说明增益与Q25有指标耦合，不作因果推断。
- fig_w6_final_ecdf：展示七档真实场景收益ECDF，横轴增益、纵轴累计概率，图例清晰；若单栏拥挤可用通栏或补充图，不删除档位。
- fig_w6_final_correlation：可保留原0/50/60/70 dB代表性2×2分面，但明确标注“selected conditions”，且与全七档rho和ECDF区分；若改为全部七档，采用2×4或4×2布局并隐藏剩余空面板，核查每档27点。计算rho_values时必须先遍历全部七档，不能依赖仅四档的分面循环。
- 复查W1/W3/W4等主图是否继续覆盖七档；明确物理原因或展示目的的代表性定性图、0/60 dB计时诊断不要求补齐未执行实验，不虚构数据。

## 4. 验收与交付

断言条件集合等于COLD、每档27个唯一sequence_id、七档场景ID集合相同、共189条且所有值有限；核查箱线和散点逐档数据及CI与源CSV/JSON一致，保持七档联合增益1.736020 dB、189/189场景–条件正收益（不是189个独立视频）。实际渲染PDF/PNG确认七组均出现、轴不裁切、字号与单栏排版可读。更新新目录figure_index.csv及README，记录原提交/数据来源及图注、覆盖条件、源文件哈希、生成命令与验收结果。无须重新执行其他实验，无须改动历史结果。正常commit并仅push origin main，禁止force push；本分支提交即完成，不要求任何跨仓库操作。
