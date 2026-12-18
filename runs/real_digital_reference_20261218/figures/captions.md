# 2026-12-18 real-digital-reference round — figure captions

All numbers: analog condition `att_r300_a090` (300 kSPS, A=90 dB), U1 SFP raw24k + U1 PRAF EMA 52k
(frozen), test scenes 243–269 (27 scenes × 100 frames = 2,700 per configuration). SSIM is the existing
project implementation (11-pixel Gaussian, σ1.5, data range [0,1]); the 7×7 valid-window SSIM of the
upstream digital report is only used in the source audit table. Full-video "pooled PSNR" = 10·log10(1/mean MSE)
over all 2,700 frames; GT slots count as MSE=0, SSIM=1 and are never given a finite PSNR.

F-RD1_full_video_six_arms | Six arms at L=10 with the measured 3 Mbps/90 dB digital reference
(pure analog 18.13 dB pooled / SSIM 0.3104; analog+SFP 21.62 / 0.5779; pure digital measured 17.36 /
0.3695; Hybrid measured ref 21.94 / 0.5815; Hybrid ideal ref 26.60 / 0.8467; ideal digital ∞ / 1).
Source: full_video.csv.

F-RD2_reference_ratio | Full-video pooled PSNR (left) and SSIM (right) vs L = 5/10/20 frames for
Hybrid (measured 3 Mbps/90 dB ref), Hybrid (ideal GT ref), analog+SFP and pure digital measured.
Sparse references hurt the ideal-reference hybrid more (28.31 → 26.60 → 25.23) but for the measured
reference hybrid the measured digital frames at the reference slots are themselves low quality
(17.36 dB pooled) so L=5 is the worst full-video point (20.96 vs 21.62 for analog+SFP): see README "failure range".
Source: full_video.csv.

F-RD3_reference_bitrate | L=10: full-video pooled PSNR/SSIM of Hybrid (measured ref) vs reference
rate 1/2/3/4 Mbps at A=90 dB (26.04 / 23.33 / 21.94 / 20.86 dB), with pure digital measured
(29.04 / 19.88 / 17.36 / 15.51) and the shared lines Hybrid ideal (26.60) and analog+SFP (21.62).
A higher digital rate at the same attenuation is not a better reference here (more bit errors at 3/4 Mbps/90 dB).
Source: full_video.csv.

F-RD4_quality_vs_attenuation | Measured receive quality vs positive attenuation label A: real digital
BMP (1–4 Mbps at 85 and 90 dB) and analog 300 kSPS raw (A=0..90, 27 test scenes; same metric code).
Per-frame PSNR mean and SSIM mean (11px Gaussian). All 27-scene subset values; not the 270-scene
upstream table. Source: metrics/digital_reference_per_frame.csv.gz and
runs/attenuation_300ksps_20261213/metrics/a1_test_l10.json (raw arms).

F-RD5_qualitative_{median,low_gain,sync_abnormal} | Three panels (full frame + 64×64 zoom ROI) at
L=10, measured 3 Mbps/90 dB reference, U1 weights. Columns: GT, Raw, SFP, Measured digital,
Hybrid (measured ref), Hybrid (ideal ref). Selection rules are preset and recorded in
F-RD5_qualitative_manifest.json: median = median hybrid_measured PSNR among non-reference frames
(scene 255/frame 4); low_gain = minimum (hybrid_measured − analog_sfp) PSNR among non-reference frames
(scene 265/frame 31, where SFP 25.22 beats hybrid 22.65); sync_abnormal = median hybrid_measured PSNR
among non-reference targets whose adjacent legal reference is row-sync abnormal (scene 246/frame 78).
ROI = 64×64 window with the largest absolute error of the measured digital frame vs GT (recorded).
Numbers shown are per-frame PSNR (GT = ∞) and SSIM; the selected frames are not cherry-picked winners.
Source: per_frame.csv.gz, figures/F-RD5_qualitative_manifest.json.
