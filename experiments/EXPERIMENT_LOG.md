# Experiment log (follow-up research phase)

Conventions. Held-out registered test sites (study_area_01 Punjab, study_area_02 Flevoland) are **not used for any development
decision below**. All development uses the six non-test sites: train {03 Balaton, 04 Berlin, 06 Landes, 07 Nile delta, 08 Pampas} +
validation {05 Phoenix}. "LOSO" = leave-one-site-out over these six sites (train on 5, evaluate on the 6th). Every entry is written
**before** the corresponding run starts; results are appended afterwards. Commands are in `experiments/logs/commands.log`.

Test-set disclosure (carried into every later report): the registered test results (2,756 samples) were produced once, on 2026-10-18/19,
and the task description for this phase quotes them. They therefore *have* been seen by the people deciding what to try next. No
hyper-parameter, architecture, subgroup or threshold below is chosen using them; however, the *choice of research questions* (e.g. "why
do learned models lose on MAE?") is obviously informed by them. Any new test-like number reported on sites 01/02 is therefore **not
confirmatory**. A confirmatory evaluation would need fresh geographic areas (see EXP-F).

---
## Phase A (audit) — results so far (no hypotheses; verification only)
* Manifest sha256 equal to those recorded in the training configs; checkpoint and protocol sha256 equal to `runs/CHECKPOINT_HASHES.txt` / `docs/evaluation_protocol.sha256`.
* Cached targets equal the archive targets (max abs diff 4.4e-4 = float16 storage); an independent re-implementation of the linear
  interpolation (argmax-based) matches the cached baseline (mean abs diff on valid pixels ≤3.3e-5, max 4.8e-4 = float16 storage); a third
  re-derivation inside the new feature cache also matches (max 4.9e-4).
* All reported test metrics are exactly reproduced from `runs/eval/test_final/per_sample.csv` (A2) and, for the first 160 test samples, from a
  fresh run of the registered inference with the registered seed (A3: per-sample MAE identical to 1e-9; ensemble mean verified to be the mean of the 6 members).
* Convention finding: the reported PSNR is the **mean of per-sample PSNRs** (linear 27.13 dB). PSNR computed from the pooled MSE (the quantity consistent with the
  reported RMSE) is 23.32 dB for linear, 24.18 dB regression, 24.22 dB diffusion mean, i.e. the *ranking flips*. Both are legitimate; the per-sample mean is dominated by easy samples.
  MAE is likewise a mean of per-sample MAEs; pixel-weighted MAE differs by <3e-6 (valid fractions are 0.95–1.0).
* Dataset facts relevant to interpretation: nearest-context gap median is 2 d (validation Phoenix, 98.6 % ≤5 d) vs ≈5 d (test, 87 % ≤5 d) ; train has 490 (area,date)
  clusters (Nile delta 224 of them / 44 % of samples); 25 patches share each date; NIR is clipped at 0.4 for 6 % (Flevoland) to 8 % (Phoenix) of pixels in the evaluation scale.

---
## EXP-1  LOSO of the registered stage-1 regression recipe (variant v0)
* **Question.** Does the correction that the existing network learns generalise to an unseen site? Validation (Phoenix only) showed −19 % MAE, test showed +13 % MAE.
* **Hypothesis H1.** The learned correction is largely a site/orbit-specific, date-level radiometric offset (B2: 20-47 % of linear MAE is a patch-level per-band offset, 65-95 % of the offset variance is shared by the 25 patches of a date)
  that does not transfer. Prediction: under LOSO the held-out-site MAE ratio (model/linear) is ≥1 for most sites, with in-sample (train-site) ratios of 0.55–0.79 (B1).
  Alternative H1': a transferable component exists (ratio <1 on most sites) and the test failure is specific to farmland / 5-day-gap sites.
* **Data.** Train on five dev sites, evaluate on the sixth; six folds. 2,000 steps per fold (registered run reached ~its best val MAE by 500–3500 steps).
* **Changed variables.** None relative to the registered recipe, except steps 5000→2000 and the validation-based checkpoint selection replaced by a fixed final EMA (no selection).
* **Metrics.** Held-out MAE/RMSE of linear vs model per site (+ cluster-bootstrap CI over (site,date) clusters), and the oracle-free optimal shrinkage α* (pred = lin + α·correction) per site.
* **Success / failure.** "Transferable signal" if pooled LOSO MAE ratio <1 with CI excluding 1 AND ≥4/6 sites <1. Otherwise "no reliable transfer".

### Interim findings (exploratory, dev sites only) logged while EXP-1 runs
* B1 (existing regression, dev): in-sample (train sites) MAE ratio model/linear 0.55–0.79, out-of-sample Phoenix 0.81. Correction magnitude ≈0.010–0.017 (comparable to the linear error itself); 59–77 % of the correction energy is a patch-mean per-band offset.
* B2 oracle: removing the per-band patch-mean offset from linear would cut MAE by 20–47 % per site; 51–95 % of that offset's variance is shared by the 25 patches of one date -> the dominant linear error is an acquisition-level radiometric offset, not local land change.
* B3 ablation (registered regression, inference-time input permutation): shuffling the target calendar date (year+phase) across samples removes ~80 % of the Phoenix gain (0.0169 -> 0.0204, linear 0.0211) and makes several train sites worse than linear; constant date: ~87 % lost. Shuffling ctx_dt or ctx_phase: ~50 % lost. Zeroing contexts: much worse than linear. -> the network's gain is largely a function of the absolute date, i.e. a candidate shortcut (date lookup of an acquisition-level offset), not a purely temporal-interpolation skill.
* B4: target/neighbour platform (S2A/S2B) explains little of the date-level offset (R² ≤0.14, coefficients inconsistent in sign across sites; B02 shows S2B−S2A ≈ +5e-3 at 4 of 6 sites). Orbit structure differs strongly across sites (2 relative orbits at 02,04,05,07; 1 at 01,03,06,08) -> the sample mix of "adjacent-orbit" interpolations differs between train/validation and test.
* Hypothesis (untested, motivates EXP-2): the stage-2 diffusion model is trained on residuals w.r.t. the *in-sample* stage-1 predictions (train-site MAE ratio 0.55–0.79 vs 0.81 out of sample), so the learned spread is too small -> under-coverage (53.6 %) is expected from this alone (to be checked in EXP-5).

---
## EXP-2  Remove absolute-date inputs (variant v1a, "relative-time-only")
* **Hypothesis H2.** If the gain is driven by memorising/looking up absolute-date offsets, a network that only sees relative time (ctx_dt, |ctx_dt|, ctx clear fraction) will lose most of the *in-sample* gain, but its LOSO held-out performance relative to linear will be no worse (it cannot over-fit date identity), possibly better.
  If the network instead extracts transferable evidence from the context frames, v1a ≈ v0 on held-out sites.
* **Motivation.** B3 ablation. DiffusionSat-style absolute metadata is useful with 10⁶ images; with 5 sites × ~100 dates it identifies the training clusters.
* **Change.** Only the metadata fed to the network (tgt_year, tgt_phase, ctx_phase := constants); same parameters (11.45 M), same loss, same schedule, same seeds as EXP-1.
* **Data / protocol.** LOSO over the six dev sites, 2,000 steps/fold; same evaluation as EXP-1.
* **Success.** Pooled LOSO MAE ratio vs linear lower than EXP-1's with non-overlapping cluster-bootstrap CI, and <1. **Failure.** No improvement or worse.

---
## EXP-C  Classical temporal estimators and self-supervised selection (no training; dev sites only)
**Motivation (from B2/B3):** the largest part of the linear error is an acquisition-level radiometric offset shared by a whole date. Linear interpolation uses exactly two
observations and therefore inherits both of their offsets; the registered NN did not learn to average them out, it learned a date lookup (B3). *If* offsets are roughly independent between
dates, a robust temporal location estimate over N>2 frames should have lower error than 2-point interpolation wherever real land change over the window is small.
* **C1 (exploratory, 2.2k dev samples, stride 6).** Single-pass look at nw_h (Gaussian kernel), local-linear, median-of-N nearest valid obs. Result: median-of-5 / nw_20 reduce MAE 15–29 % vs linear at Balaton, Berlin, Landes, Phoenix, Nile delta but are 4 % *worse* at Pampas (rain-fed farmland, 6-day median gap). Local-linear is worse than local-constant (it extrapolates noise). **This was a first look; the family in C2/C3 was widened after seeing it (researcher degrees of freedom; selection below is therefore nested).**
* **C2 (stride 2 sweep).** Adds weighted median, trimmed mean, more N. Descriptive only.
* **C3 – hypothesis H3.** A *self-supervised* gate that chooses among {lin, nw10/20/40, med3/5/9} per sample by how well each predicts the nearest 8 *context* frames from the others (leave-one-frame-out; no target pixel involved) will (a) keep the gain where smoothing helps and (b) fall back to linear where real change dominates (Pampas-like), giving MAE ≤ linear on every dev site. H3 is falsified if any site has ratio >1.02 under the nested selection or if the softmin mixture does not beat the best single fixed estimator chosen leave-one-site-out.
* **Data.** Dev sites; every 4th sample (≈3.2k). **Selection protocol:** estimator family fixed above; hyper-parameters (window=24 nearest frames, M=8 LOO frames, temperatures {0,0.05,0.15}) were fixed before the stride-4 run (a 88-sample smoke test only checked that the code runs); final choice of rule is made by leave-one-site-out over the six dev sites.
* **Success.** Nested-LOSO mean ratio <0.95 vs linear with ≥5/6 sites <1.0 and cluster-bootstrap CI excluding 1 on pooled data. **Failure.** otherwise.

---
## EXP-F  Fresh confirmatory areas (registered 2026-10-26, before any model/estimator touched them)
* **Why.** The original test sites (01 Punjab, 02 Flevoland) have been evaluated and their results are known; they cannot serve as an untouched confirmatory set for anything developed after seeing them.
  The defensible alternative is **new geography**: eight new AOIs (config `config/extraction_confirm.yaml`, root `data/planetary_computer_confirm/`, split seed 20261026, all assigned "test"):
  five farmland sites on four continents (Iowa, Po valley, North China Plain, California Central Valley, São Paulo state, + Lincolnshire = six farmland), and two non-agricultural controls (Black Forest, peri-urban Madrid).
  Areas were chosen from general knowledge of farmland regions and are >50 km from every existing AOI; their imagery had not been looked at when they were chosen. Processing config and quality policy are identical to the original dataset
  (SCL clear classes, 4-px erosion, B02 haze threshold 0.03 **unchanged** — not re-tuned on these areas, 2 years 2023–2024, 10 m, B02/B03/B04/B08, patch 128 non-overlapping).
* **Use.** One-time confirmatory evaluation of the single method selected on development sites, plus the original linear/regression/diffusion models for context. The decision rule and metrics are registered in `docs/evaluation_protocol_v2_confirmatory.md` (written before the evaluation, after extraction).
* **Limitation to disclose.** These areas are still Sentinel-2 L2A, same period, same processing baseline mix; they test geographic generalisation, not temporal or sensor generalisation.

---
## Results of EXP-C (dev sites; written after the runs)
* **C3 (3,293 dev samples, 648 (site,date) clusters; hyper-parameters frozen before the run).** Site MAE ratios vs linear for the softmin LOO gate (τ=0.05): Balaton 0.873, Berlin 0.823, Phoenix 0.703, Landes 0.805, Nile delta 0.733, Pampas 0.961 (mean 0.816; nested LOSO choice of τ: 0.821, 6/6 sites < 1). Pooled gain +4.79e-3 [4.29, 5.30]e-3 (cluster bootstrap), win rate 0.83, RMSE ratio 0.77. Best fixed single estimators: nw20 (mean 0.856), med5 (0.865). H3 **supported on dev data** (all sites <1; softmin mixture beats the best fixed estimator, 0.816 vs 0.856).
* **C5 (fast re-implementation, 2×-subsampled LOO scoring, identical rule):** mean site ratio 0.816 on the same samples (equivalence check passed), ≈6× faster.
* **C6 diagnostics (dev, stride 8):** MAE ratio by nearest-valid-observation gap: 2–3 d 0.71, 4–5 d 0.95, 6–10 d 0.84, 11–15 d 0.84, >15 d 0.82. By context change magnitude: 0.78 (stable) … 0.50 (>0.08 reflectance change). Per band 0.75–0.78. NDVI MAE ratio 0.91, spectral-angle ratio 0.87. Spatial gradient energy relative to the target: gate 0.93, linear 0.96 (slightly smoother than linear). Gains therefore do not come from smoothing away real change; they are largest where the two bracketing frames disagree most (probably undetected contamination in one of them).
* Caveat that matters for the test sites: the large gains are at 2–3-day gaps (Phoenix, Nile delta); at the 4–5 day gaps typical of the test sites (87 % of test samples) the dev gain is only ≈5 %. Expect a smaller gain there.

---
## EXP-3  Residual network on top of the LOO-gate baseline (variant vg)  [Candidate A on an improved baseline]
* **Question.** After the gate removes the acquisition-offset noise inherited from the two bracketing frames, is there any *learnable* residual that transfers across sites?
* **Hypothesis H4.** No: held-out-site MAE ratio vs the gate ≥ ~0.99 on most sites (the NN has no information about the target date's own offset). If instead the ratio is <0.97 at ≥4/6 sites, a learned correction is worth keeping.
* **Design.** Same network, loss (masked L1 on residual), schedule and seeds as EXP-1/EXP-2 (v1: relative-time-only inputs); baseline `lin` = LOO-gate prediction (cache `experiments/cache/gate_cache`); `res_scale` = std of train residuals w.r.t. the gate (measured on dev train sites only).
  LOSO over six sites, 2,000 steps. Also reports shrinkage α* (pred = gate + α·correction) per site.
* **Success.** Pooled ratio vs gate <0.97 with CI excluding 1 AND ≥4/6 sites <1. **Failure.** otherwise (then the NN is not carried forward).

## EXP-5 (E1)  Why is the registered diffusion ensemble under-dispersed?  [Candidate E]
* **Hypothesis H5.** Stage 2 was trained on residuals w.r.t. the *in-sample* stage-1 predictions, whose errors on training sites are much smaller (ratio 0.55–0.79) than on unseen sites; the learned residual distribution is therefore too narrow for unseen sites. Prediction: spread/error and 90 % coverage are clearly higher on TRAIN sites (in-sample) than on VALIDATION (out-of-sample).
  Also tested: finite-sample interval correction (t with S−1 dof, √(1+1/S)), ensemble mean vs median, S=6 vs 18, DDIM 10/25/50 steps. Script `e1_diffusion_dev.py` (dev data only).
* **Success.** coverage(train) − coverage(validation) > 0.10 explains most of the gap to 90 %. Calibration of any final method is done separately (conformal, LOSO).

---
## Results of EXP-1 (LOSO of the registered stage-1 recipe, 2,000 steps/fold; written after the run)
Held-out MAE, model / linear (cluster-bootstrap CI of the gain linear − model, 95 %):
Balaton 1.026 (−0.47 [−1.50, +0.52]e-3) · Berlin 0.971 (+0.54 [−0.97, +2.00]e-3) · Phoenix 0.838 (+3.41 [+2.34, +4.34]e-3) · Landes 0.921 (+1.19 [+0.12, +2.28]e-3) · Nile delta 0.752 (+5.83 [+5.23, +6.46]e-3) · Pampas 0.997 (+0.04 [−0.61, +0.67]e-3).
Pooled gain +2.97 [+2.47, +3.42]e-3 (715 clusters), site-mean ratio 0.918, 5/6 sites below 1 but CI excludes 0 at only 3/6. RMSE ratio < 1 at all sites (0.79–0.99). Best fixed shrinkage α≈0.8 (site-mean ratio 0.910; nested LOSO 0.910).
* **H1 (no transfer) is rejected for the development sites**: the network does learn something that transfers — mostly at the two 2-day-gap, two-orbit sites (Phoenix, Nile delta; each helped when the other was in the training set). **H1' is supported in part**: at 5-day-gap sites (Balaton, Pampas, Berlin) the gain is ≈0 or negative, and the registered test sites (5-day gap, ratio 1.09 / 1.18 for the registered regression) lie outside the range seen in LOSO (0.75–1.03). The registered success criterion for "transferable signal" (pooled CI excluding 0 and ≥4/6 sites <1) is *formally met*, but the transfer is heterogeneous and not shown for farmland with 5-day revisit.
* Shrinkage (pred = lin + α·correction) does not rescue the weak sites (α*: 0.57 Balaton, 0.73 Pampas, 0.75 Berlin; best-α ratios 0.99, 0.96, 0.95).
* For comparison on the *same* sites the LOO-gate (EXP-C3, no training) reaches 0.873, 0.823, 0.703, 0.805, 0.733, 0.961 — better than the network at every site.

---
## RESULTS — protocol v2 one-time evaluations (run 2026-10-26/27 after protocol registration, sha256 bb260890…)
**Confirmatory set C (8 new areas; 10,682 samples; 691 clusters)** — `experiments/results/FINAL_confirm.json`
* linear MAE 0.01579 · registered regression 0.01398 · LOO-gate **0.01263**. RMSE 0.02906 / 0.02239 / **0.02013**. PSNR(pooled) 22.78 / 25.04 / **25.96**; SSIM 0.8889 / 0.8950 / **0.9096**.
* **Primary endpoint:** Δ(linear − gate) = +3.156e-3 [2.332, 4.138] (relative −20.0 %), win rate 0.70; positive in **7 of 8 areas** (CI excludes 0 in 5; Po valley +1.51 [−0.07, +3.41], UK −0.16 [−0.80, +0.45] — the two cloudy/long-gap sites). **Both pre-registered conditions are met → "improves on linear interpolation on new geography" is supported.**
* Gate vs registered regression: +1.35e-3 [0.92, 1.84] in favour of the gate overall, but the regression is better than the gate at Po valley (0.01441 vs 0.01499) and Lincolnshire (0.01683 vs 0.01939).
* **Unexpected (reported as found):** the *registered regression and diffusion models beat linear on the new areas* — regression Δ = +1.81e-3 [1.23, 2.45], positive in 8/8 areas; diffusion ensemble mean (1/9 subset, n=1,187) +1.64e-3 [0.88, 2.54]; diffusion single sample −0.16e-3 [−0.92, +0.75] (no better than linear). So the original test-set failure of the learned models is **not** a general property of those models: it is specific to Punjab/Flevoland (or to 5-day single-orbit farmland), which tempers the "shortcut" interpretation of B3 (reliance on absolute date does not prevent transfer to new geography).
* Gate 90 % intervals: coverage 0.909 overall (0.881–0.950 by area; B02 0.917, B03 0.923, B04 0.912, B08 0.884), mean width 0.0655 → "approximately calibrated" (pre-registered range 0.85–0.95) is met. Registered diffusion nominal-90 % Gaussian interval: coverage 0.602, mean width 0.0288.
**Original test split T (non-confirmatory)** — `experiments/results/FINAL_test.json`
* linear 0.01559 · regression 0.01755 · LOO-gate **0.01311**; Δ(linear − gate) = +2.484e-3 [1.537, 3.591] (−15.9 %); Punjab +1.10e-3 [0.33, 2.01], Flevoland +5.14e-3 [3.02, 7.74]; RMSE 0.01944 vs 0.02728; gate 90 % coverage 0.909, width 0.0664.

## Results of EXP-5 / E1 (registered diffusion checkpoint on dev data; TRAIN subset n=103 = in-sample, VALIDATION subset n=99 = out-of-sample)
| quantity | train (in-sample) | validation (Phoenix) |
|---|---|---|
| nominal-90 % Gaussian coverage, S=6, 25 steps | 0.703 | 0.760 |
| same with t-quantile & √(1+1/S) | 0.798 | 0.851 |
| spread / abs error of ensemble mean | 0.80 | 0.93 |
| MAE: regression / ens. mean / ens. median / single | 0.01291 / 0.01305 / 0.01310 / 0.01551 | 0.01537 / 0.01633 / 0.01624 / 0.01996 |
| coverage S=18 (Gaussian) | 0.759 | 0.819 |
| coverage with 10 / 25 / 50 DDIM steps | 0.615 / 0.703 / 0.731 | 0.677 / 0.760 / 0.784 |
| spatial gradient energy target / linear / regression / ens. mean / single | 0.02155 / 0.02022 / 0.01998 / 0.01983 / 0.02136 | 0.03539 / 0.03463 / 0.03382 / 0.03265 / 0.03506 |
* **H5 (in-sample residual shrinkage causes under-dispersion) is NOT supported as the main cause**: coverage is *not* higher in-sample (0.70 vs 0.76 on the unseen site). Under-dispersion exists even on training sites. Contributing, measured causes: (i) sample std from only S=6 members is biased low and the Gaussian ±1.645 interval ignores the finite-sample factor (t-correction alone +9 pts); (ii) spread depends strongly on the number of DDIM steps (10→50 steps: spread ×1.4); (iii) the quantile interval from 6 members is far too narrow by construction; (iv) the model's spread has only modest skill (Spearman spread↔error 0.25).
* Ensemble median ≈ mean (MAE differs ≤1 %); 18 members improve MAE by ~3–4 % over 6; the ensemble mean is *worse* than its own regression base in MAE on both subsets (0.01305 vs 0.01291; 0.01633 vs 0.01537) — the diffusion stage adds no point-accuracy. Spatial detail: the mean is ~8 % smoother than the target (gradient energy) like the regression; single samples keep detail (0.0214 vs 0.0216) but cost +20 % MAE.
