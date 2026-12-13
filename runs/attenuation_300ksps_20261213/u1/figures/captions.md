# Figure captions (draft) -- U1 ten-condition unified model

F-AT1 | Restored PSNR vs the positive attenuation label A (0/60/70/80/90 dB, all at 300 kSPS) for the U1 model, L=10, 2,430 non-reference frames per condition. The x axis is broken between 0 and 55 dB so the measured 60-90 dB range stays readable; inside each segment the spacing is the true A spacing. Error bars: 27-scene cluster-bootstrap 95% CIs.

F-AT2 | Joint acceptance gates vs A for U1 (L=10). Q25 = PSNR>=25 dB and SSIM>=0.90, Q30 = PSNR>=30 dB and SSIM>=0.95, evaluated per frame; the gates are joint, not pure-PSNR thresholds.

F-AT3 | U1 fixed-weight reference-density sweep on the five attenuations: L=5/10/20 (20/10/5% digital reference slots). No model is retrained per density; only the Key density changes. Error bars: 27-scene 95% CI.

F-AT4 | Full-video SSIM of the systems vs A for U1 (L=10, 2,700 frames per condition). Hybrid = GT at the L digital reference slots + PRAF elsewhere; Pure Analog and Analog+SFP are 0%-digital systems; Ideal Digital is exact (GT).

Tables: metrics/per_condition.csv (10 conditions), metrics/family_summary.csv (per capture family), metrics/paired_ci.csv, metrics/full_video.csv, metrics/per_scene.csv.
