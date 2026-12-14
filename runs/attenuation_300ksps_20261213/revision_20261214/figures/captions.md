# 2026-12-14 revision figure captions

F-REV1_u1_density | U1 fixed weights (SFP raw 24k, PRAF EMA 52k), L in {5, 10, 20}, 27 test scenes,
per-condition non-reference targets. PRAF per-frame PSNR mean, condition-equal over the new five
(0/60/70/80/90 dB), the old five (100-500 kSPS) and all ten. Source: `metrics/u1_per_condition.csv`
(2,160 / 2,430 / 2,565 targets per condition at L=5/10/20). The SFP metadata is fixed at its
training L=10, so SFP is L-independent.

F-REV2_source_ablation | P1-A source ablation (U1, L=10, 27 test scenes, 3 conditions 0/80/90).
Bars are the condition-mean PRAF PSNR for M0 (normal), M1 (target replaced by the reference-only
proxy), M2 (six analogue neighbours replaced by the proxy), M3 (all analogue sources proxy). Digital
references stay GT in every variant and all flows are estimated from the proxy prior target.
Source: `metrics/source_ablation.csv`, paired 27-scene bootstrap in
`metrics/source_ablation_paired_ci.csv`.

F-AT5_qualitative_low_gain (in this folder) | Low-gain qualitative panel selected by the 5th
percentile of per-frame gain PRAF - matched SFP at 0 dB (scene 251 / frame 63) under the A1
weights; the previous `figures/F-AT5_qualitative_low` panel is the 5th percentile of absolute
PRAF PSNR (low quality, not low gain). See `F-AT5_low_gain_manifest.json`.

D3_aligned_key_psnr_by_distance | Descriptive by-distance curve from `metrics/alignment_a1.json`
(4-scene subset; 76 reference pairs per distance per condition, 684 pairs; A1 L=10). FB error is
the element mean of the two component absolute values; the >1 px fraction is the pixel fraction
with |fx|+|fy|>1, not the standard L2 endpoint error. The GT-target Farneback flow is not a
perfect flow; the cross-condition GT curve is identical because it is the same source.
