## F-RR1_full_video_main

Complete-video PSNR and SSIM for frozen-model arms; I0 uses GT reference (oracle).

Data: `full_video.csv`

## F-RR2_ablation_by_set

H0-H6/B3 decomposed into K reference slots, A PRAF targets and complete-video pooled metrics.

Data: `full_video.csv; reference_only.csv; nonreference_only.csv`

## F-RR3_negative_gain_tail

Per-frame PSNR gain vs B1 SFP for original/gated D and restored-reference PRAF targets.

Data: `per_frame.csv.gz; nonreference_only.csv`

## F-RR4_rate_density_generalization

Complete-video pooled PSNR across 1-4 Mbps/90 at L10 and L5/10/20 at 3 Mbps/90; fixed weights/val-frozen gates.

Data: `full_video.csv`

## F-RR5_receiver_diagnostics_gate

Left: reference-slot quality grouped by measured frame_correlation quintile (descriptive, confounded). Right: gate alpha distribution.

Data: `receiver_metadata/3M_L10_test.csv; per_frame.csv.gz; reference_only.csv`

## F-RR6_runtime_inference_cost

Measured seconds/frame from archived inference receipts; wall-clock estimates and look-ahead are in runtime.csv.

Data: `runtime.csv`

## F-RR7_1_median_H4_gain

median H4-vs-H0 PSNR gain; scene 248 frame 72; GT shown for evaluation only.

Data: `per_frame.csv.gz; figures/F-RR7_qualitative_manifest.json`

## F-RR7_2_worst_H4_gain

minimum H4-vs-H0 PSNR gain; scene 247 frame 98; GT shown for evaluation only.

Data: `per_frame.csv.gz; figures/F-RR7_qualitative_manifest.json`

## F-RR7_3_sync_abnormal

maximum received row-sync/predicted-row diagnostics at adjacent refs; scene 268 frame 61; GT shown for evaluation only.

Data: `per_frame.csv.gz; figures/F-RR7_qualitative_manifest.json`

## F-RR7_4_high_quality_ref

lowest mean D-vs-GT MSE at adjacent refs (display selection only); scene 269 frame 81; GT shown for evaluation only.

Data: `per_frame.csv.gz; figures/F-RR7_qualitative_manifest.json`

## F-RR7_5_boundary_single_sided

first A frame: boundary, only the future A1 legal; scene 243 frame 1; GT shown for evaluation only.

Data: `per_frame.csv.gz; figures/F-RR7_qualitative_manifest.json`

## F-RR7_6_low_temporal_confidence

lowest mean temporal-prior FB confidence (occlusion/motion proxy, not GT occlusion); scene 266 frame 61; GT shown for evaluation only.

Data: `per_frame.csv.gz; figures/F-RR7_qualitative_manifest.json`

## F-FIX1_temporal_midpoint_comparison

Predefined post-hoc display: K slot with largest corrected-vs-average MSE reduction. T uses only legal A neighbours' SFP; legacy wrong-sign is diagnostic and excluded.

Data: `restoration_ablation.csv; configs/val_calibration.json`

## F-FIX2_digital_selector_summary

Pure-digital test PSNR for raw, median3, and val-frozen D-select B4. 1M uses frame-adaptive beta; 2/3/4M use fixed median3.

Data: `digital_select_test.csv`

## F-FIX2b_beta_distribution

Receiver-visible val-fitted beta distribution for 1 Mbps; test uses the frozen model, no test-label tuning.

Data: `configs/digital_select.json; digital_select_test.csv`

## F-FIX3_digital_worst_failure

Predefined post-hoc worst B4-vs-raw per-frame PSNR change on 1 Mbps test; shows raw/median/B4 and error maps. B4 wins pooled overall but loses some frames.

Data: `digital_select_test.csv; per_frame.csv.gz`
