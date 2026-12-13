# Figure captions (draft)

F-AT1 | Restored PSNR vs the positive attenuation label A (0/60/70/80/90 dB, all at 300 kSPS), L=10, 2,430 non-reference frames per condition. Solid = A1 (retrained on the new attenuations), dashed = R0 (historical weights, own priors). The x axis is broken between 0 and 55 dB so the measured 60-90 dB range stays readable; inside each segment the spacing is the true A spacing. Error bars: 27-scene cluster-bootstrap 95% CIs.

F-AT2 | Joint acceptance gates vs A (L=10). Q25 = PSNR≥25 dB and SSIM≥0.90, Q30 = PSNR≥30 dB and SSIM≥0.95, evaluated per frame; the gates are joint, not pure-PSNR thresholds.

F-AT3 | Fixed-weight reference-density sweep: the L=10-trained model evaluated at L in {5, 10, 20} (20/10/5% digital reference slots). No model is retrained per density; only the Key density changes. Error bars: 27-scene 95% CI.

F-AT4 | Full-video SSIM of the systems vs A (2,700 frames per condition). Hybrid = GT at the L digital reference slots + PRAF elsewhere, so its quality depends on L; Pure Analog and Analog+SFP are 0%-digital systems; Ideal Digital is exact (GT).


F-AT5a | Qualitative panel at the pre-registered median PRAF case (0 dB, L=10): the same scene/frame shown for all five attenuation conditions, columns Raw / SFP / PRAF / GT. Numbers are per-frame PSNR (scene 264, frame 36).

F-AT5b | Qualitative panel at the pre-registered low-gain (5th percentile) PRAF case, same layout and selection rule (scene 258, frame 65).

