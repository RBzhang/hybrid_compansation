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
