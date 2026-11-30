# Registered evaluation protocol (written before any test-set model inference)

Registered: 2026-10-18, before running any model on the test split. Test-set results are produced once,
after the checkpoint is selected on VALIDATION data. Nothing below is changed after seeing test results.

**Test set.** All 2,756 samples in `data/planetary_computer/manifests/test.jsonl` (study areas 01 Punjab and
02 Flevoland; 154 distinct target dates). No subsampling. Test data was not used for any gradient update,
threshold, normalisation constant, context rule, or checkpoint choice. (The SCL/haze thresholds were fixed during
dataset extraction, before any model existed; the only test-area images viewed then were the Punjab pilot
contact sheet used to set the 0.03 haze threshold - disclosed as a limitation.)

**Task.** For each sample: given context dates (the K=6 context dates nearest in |time| to the target, drawn
from the manifest `context_indices`, which exclude the target date) and the linear-interpolation baseline computed
from all manifest context dates, predict the 4-band reflectance of the 128x128 target patch.

**Methods scored on identical samples and identical valid-pixel support (target `clear_eroded` pixels).**
1. Linear temporal interpolation (per-pixel, valid context pixels only; one-sided = hold nearest side).
2. Persistence / nearest-observation (nearest-in-time context frame; invalid pixels filled from 1).
3. SpatioTempDiff v2 - diffusion: single sample (member 0) and ensemble mean of S=6 DDIM-25 samples.
4. SpatioTempDiff v2 - regression ablation (same network, deterministic, L1), if trained.

**Units.** Reflectance (DN-1000)/10000, clipped to [0, 0.4] via model range; PSNR peak = 0.4; SSIM data range 0.4
(invalid pixels copied from the target before SSIM).

**Primary metric.** Masked MAE (mean over valid pixels and 4 bands). Primary comparison: model (ensemble mean)
vs linear interpolation, paired per sample.
**Uncertainty.** 95% CI by cluster bootstrap over (area, target date) clusters (10,000 resamples), because
patches from the same date/area are correlated. Win-rate and Wilcoxon-free paired difference reported.
**Secondary.** RMSE, PSNR, SSIM, per-band MAE, single-sample MAE, CRPS (ensemble), 90% Gaussian-interval
coverage and mean spread (calibration), per area, per gap bin (nearest context <=5, 5-15, >15 days), per season,
runtime and peak memory.
**Decision rule.** The new model is reported as "improved" only if the 95% cluster-bootstrap CI of
(linear MAE - model MAE) on the full test set lies entirely above zero; per-area results are shown regardless.
Otherwise it is reported as not improving. Checkpoint = best validation MAE of the EMA weights (192 fixed validation
samples, single DDIM-20 sample), chosen before test inference.
