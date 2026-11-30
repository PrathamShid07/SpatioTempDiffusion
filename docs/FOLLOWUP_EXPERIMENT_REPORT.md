# SpatioTempDiff — follow-up experiment report (2026-10-26/27)

Scope: audit the existing implementation, find out why the learned models lose to linear temporal interpolation on MAE on the registered test split, and test whether a scientifically defensible improvement exists.
Everything here is reproducible from `experiments/` (scripts, logs, results); the running log with the hypotheses written *before* each run is `experiments/EXPERIMENT_LOG.md`, every command is in `experiments/logs/commands.log`.
Nothing in the original `runs/`, `data/planetary_computer/`, `docs/evaluation_protocol.md`, or the original results was modified (the original report is preserved as `docs/FINAL_REPORT_original_2026-10-19.md`).

**Labels used throughout.** *Established* = measured and checked; *Exploratory* = looked at on development data after seeing results, no confirmatory weight; *Hypothesis* = plausible explanation not (fully) tested.

## 0. One-paragraph answer
The registered test numbers reproduce exactly and the pipeline is sound (no leakage, scaling/band order/masks consistent). The learned models are **not** uniformly worse than linear interpolation: leave-one-site-out on six development sites and a fresh evaluation on eight new areas show that the registered networks beat linear on average (new areas: regression −11 % MAE, 8/8 areas), and fail specifically at 5-day-revisit farmland such as the two original test sites. A **training-free** estimator – a leave-one-frame-out *gated* robust temporal estimator (LOO-gate) – beats linear interpolation more consistently: on the eight new areas (primary, pre-registered) MAE is 20.0 % lower (Δ = +3.16e-3, 95 % CI [2.33, 4.14]e-3, positive in 7/8 areas) and on the original test split 15.9 % lower (+2.48e-3 [1.54, 3.59]e-3; not confirmatory). Its 90 % intervals, calibrated on development sites only, cover 90.9 % on the new areas, whereas the registered diffusion ensemble's nominal-90 % intervals cover 60 %. No learned model is selected.

## 1. Phase A — audit and reproduction (established)
| Check | Result | Evidence |
|---|---|---|
| Manifests, checkpoints, protocol unchanged | sha256 equal to the values recorded in training configs / `runs/CHECKPOINT_HASHES.txt` / `docs/evaluation_protocol.sha256` | `A1_data_audit.json` |
| Splits | areas disjoint across splits; target date never in its context (0 violations in 15,922 samples); `target_time` equals scene datetime; days strictly increasing in all 8 areas | A1 |
| Targets / baseline | cached targets equal archive pixels (max diff 4.4e-4 = float16 storage); an independent argmax-based re-implementation of linear interpolation matches the cached baseline (mean abs diff ≤3.3e-5 on valid pixels; max 4.8e-4); a third re-derivation matches too | A1, B0 |
| Scaling / bands | reflectance (DN−1000)/10000, clip [0,0.4]; band order B02,B03,B04,B08 consistent with spectra (NIR>R in vegetated sites). NIR clipping affects 0.1 %–8 % of valid pixels (Flevoland 6 %, Phoenix 4–8 % in all bands) — identical for all methods; ratios unchanged when saturated pixels are excluded (A4) | A1, A4 |
| Same valid pixels for every method | all methods are scored on the target's `clear_eroded` pixels, same code (`per_sample_metrics`) | `stdiff/evaluate.py` |
| Reported metrics | **every number reproduces exactly from `runs/eval/test_final/per_sample.csv`** (MAE, RMSE, PSNR, SSIM, CIs, win rates, calibration) | A2 |
| Pixel-level re-run | first 160 test samples re-inferred with the registered seed: per-sample MAE identical to 1e-9 for all four methods; ensemble mean = mean of 6 members; no NaNs; 0.05 % of predictions at clip bounds | A3 |
| Convention finding | The reported PSNR is the **mean of per-sample PSNRs** (linear 27.13 dB). PSNR of the pooled MSE – the quantity consistent with the reported RMSE – is 23.32 (linear), 24.18 (regression), 24.22 (diffusion mean): the **ranking flips**. Both conventions are now reported. MAE sample-mean vs pixel-weighted differ <3e-6 | A2 |
| What the registered models do on average | the regression moves pixels by 0.0122 on average (linear MAE is 0.0141 on the same 160 samples): corrections are as large as the baseline error | A3 |
| Earlier "previous" SpatioTempDiff | the original report states that no earlier model/results exist on this machine; I could not audit them either | `FINAL_REPORT_original` §2 |
| Architecture statement | **The registered model is already a residual-to-linear model** (target = tgt − lin; zero-initialised output), and stage 1 is already trained with masked L1. Candidate A as stated ("train a model to predict the correction to linear") is therefore the existing design, not a new experiment. |

## 2. Phase B — error analysis (development sites only; exploratory unless stated)
Data facts (established, `A1`, `B5`): train has 8,217 samples but only 490 (area, date) clusters (Nile delta 224 = 44 % of samples); validation (Phoenix) 4,949 samples / 225 clusters; test 2,756 / 154. Median nearest-context gap: Phoenix 2 d (98.6 % ≤5 d), train 3 d, test 5 d (87 % ≤5 d). Sites with two relative orbits: 02, 04, 05, 07 (adjacent acquisitions come from different orbits); single orbit: 01, 03, 06, 08.

1. **Where the linear error comes from.** An *oracle* per-band patch-mean offset would remove 20–47 % of the linear MAE per site and 51–95 % of the offset variance is shared by the 25 patches of one date (B2): the dominant error is an **acquisition-level radiometric offset**, not local land change. After the LOO-gate, 27 % of its remaining error is still such an offset (B7) – the target date's own offset is unknowable from other dates.
2. **Registered regression, in-sample vs out-of-sample (B1).** MAE ratio to linear: Balaton 0.55, Berlin 0.74, Landes 0.65, Nile delta 0.62, Pampas 0.79 (training sites, in-sample); Phoenix 0.81 (unseen). 59–77 % of the correction energy is a patch-mean offset; correction magnitude (≈0.010–0.017) does not depend on how much the scene is changing (B1 `chg` table), i.e. it does **not** target changing regions.
3. **What the network uses (B3, inference-time ablation, Phoenix).** Shuffling the target calendar date removes ~80 % of the gain (0.0169 → 0.0204; linear 0.0211), constant date ~87 %; shuffling context time offsets or context season phase ~50 %; zeroing context frames makes it far worse than linear; reversing the order of the context frames changes nothing (order-invariant pooling). *Established:* the network relies strongly on absolute date inputs. *Hypothesis:* that this is a date/orbit-pattern lookup. *Not shown:* that it harms transfer – see §4: the same network beats linear on eight new areas.
4. **Platform/orbit metadata (B4).** S2A/S2B of the target and neighbours explain ≤14 % of date-level offsets with inconsistent signs across sites (B02 shows S2B−S2A ≈ +5e-3 at 4 of 6 sites): not the main driver.
5. **Temporal gap (pixel-level nearest valid observation; B1, C6).** Registered regression on Phoenix: 2–3 d 0.79, 4–5 d 1.10 (loses), 6–10 d 0.87. LOO-gate (dev, stride 8): 2–3 d 0.71, 4–5 d 0.95, 6–10 d 0.84, 11–15 d 0.84, >15 d 0.82.
6. **Boundary to cloud/shadow in the context frame used (C6):** gate ratio 0.68 (≤5 px), 0.70 (6–10), 0.73 (11–20), 0.78 (>20 px) – largest gains where an observation sits next to invalid pixels (contamination).
7. **Changing vs stable regions (C6).** Gate ratio 0.78 (stable, change <0.01) … 0.50 (change >0.08). Spatial gradient energy relative to the target: gate 0.93, linear 0.96: slightly smoother than linear, not a smoothing artefact (gains are largest where bracketing frames disagree most). Spectral fidelity: per-band ratios 0.75–0.78, NDVI MAE ratio 0.91, spectral-angle ratio 0.87.
8. **Land cover / season (B6, exploratory).** By target SCL class: not-vegetated 0.74, vegetation 0.84, water 0.93 (weak labels); by season 0.71 (JJA) … 0.82 (DJF). Land-cover reference labels were not available.
9. **Diffusion ensemble detail (E1).** Ensemble mean is ~8 % smoother than the target (gradient energy), as is the regression; single samples keep detail but are worse in MAE by ≈20 %.
10. **Distribution shift (B5, context-only quantities).** Mean nearest-valid gap: train 5.1 d, validation 2.5 d, test 5.5 d; validation (Phoenix) is a short-gap, two-orbit, arid, bright site (10 % saturated pixels) and unlike the test sites. Model selection on it (192 samples, one site) therefore favoured a correction that is useful at short gaps.
Sample counts for the strata are in the result tables (`B1_*_tables.json`, `C6_dev_diagnostics.json`); intervals: B1 tables are pixel-level and descriptive; inferential statements use (site, date) cluster bootstrap in §4–5.

## 3. Phase C/D — experiments (pre-registered in `experiments/EXPERIMENT_LOG.md`)
Design principle: fit on training sites, decide on development sites by **leave-one-site-out** (six sites, instead of the single Phoenix validation site), never on the registered test split; final one-time evaluation on new areas under a protocol registered beforehand (`docs/evaluation_protocol_v2_confirmatory.md`, sha256 `bb260890…`).

### EXP-1 — LOSO of the registered stage-1 recipe (2,000 steps/fold)
Held-out MAE ratio to linear (gain CI in 1e-3): Balaton 1.026 (−0.47 [−1.50, +0.52]) · Berlin 0.971 (+0.54 [−0.97, +2.00]) · Phoenix 0.838 (+3.41 [+2.34, +4.34]) · Landes 0.921 (+1.19 [+0.12, +2.28]) · Nile delta 0.752 (+5.83 [+5.23, +6.46]) · Pampas 0.997 (+0.04 [−0.61, +0.67]). Pooled +2.97 [+2.47, +3.42]e-3, site-mean ratio 0.918, 5/6 sites <1, CI excludes 0 at 3/6. Hypothesis "no transfer" rejected on development sites; transfer is heterogeneous (2-day-gap sites ≫ 5-day-gap sites). Shrinking the correction (α≈0.8) changes the site-mean ratio only to 0.910 (Candidate B-style gating of the *learned* residual does not rescue the weak sites).

### EXP-C — classical temporal estimators and the LOO-gate (Candidates B/C in spirit; no training)
Motivation from §2.1: linear interpolation inherits the acquisition offsets of exactly two frames; a robust location estimate over more frames should cancel them where real change is slow. C1 (exploratory) showed kernel means/medians beat linear at 5/6 sites; because the best window depends on the site's dynamics, the **LOO-gate** chooses per sample among {linear, Gaussian-kernel means (10/20/40 d), medians of the 3/5/9 nearest valid observations} by how well each predicts the 8 nearest *context* frames from the remaining ones (softmin mixture) – a baseline-preserving gate that falls back to linear when real change dominates. No target pixel and no learned parameter; hyper-parameters were fixed before the stride-4 run (3,293 dev samples, 648 clusters).
Dev result: site ratios 0.873 / 0.823 / 0.703 / 0.805 / 0.733 / 0.961 (all <1; nested LOSO choice 0.821), pooled +4.79e-3 [4.29, 5.30]e-3, RMSE ratio 0.77. One-at-a-time sensitivity (C8, not used for re-tuning): window 12/36, 4/12 LOO frames, τ 0.02–0.4, L1 vs L2 scoring, full-resolution scoring all stay within 0.796–0.814 mean ratio; removing the median candidates costs most (0.835), L1-vs-L2 scoring makes no difference (so the *selection* objective is not critical). Placebos (C9): spatially mismatched frames → ratio 3.1; randomly permuted frame times → 1.07 (worse than linear on average: the gain needs correct temporal structure, particularly at 5-day-gap sites; at the 2-day-gap sites averaging alone gives most of the gain). Unit tests include a real-data test that overwriting the target frame with noise leaves the prediction bit-identical.

### EXP-5 / E1/E2 — diffusion sampling and uncertainty (Candidate E)
Registered nominal-90 % Gaussian interval coverage: 53.6 % (test), 70 % (train sites, in-sample), 76 % (Phoenix), 60 % (new areas, 1/9 subset). The hypothesis that under-dispersion arises from training stage 2 on in-sample stage-1 residuals is **not supported** (coverage is not higher in-sample). Measured contributors: only 6 members (t-correction alone +9 pts; 18 members +6 pts), sampler dependence (10→50 DDIM steps: spread ×1.4), weak spread–error skill (Spearman 0.25). Ensemble median ≈ mean in MAE; the ensemble mean is *not better* than its own regression base (0.01305 vs 0.01291 train, 0.01633 vs 0.01537 Phoenix). A development-derived multiplier k90 = 2.646 (instead of 1.645; from Phoenix z-scores) is evaluated on the new-area subset: see §5.

### EXP-3 / EXP-2 — see §6 (filled when the runs finish)

## 4. Phase F — final evaluation (protocol v2; one run each)
Tables are generated from `experiments/results/FINAL_{confirm,test}.json`.

**Confirmatory set C — 8 new areas, 10,682 samples, 691 (area,date) clusters (primary)**
| Method | MAE | RMSE | PSNR (mean of samples) | PSNR (pooled MSE) | SSIM |
|---|---|---|---|---|---|
| Linear interpolation | 0.01579 | 0.02906 | 27.15 | 22.78 | 0.8889 |
| Persistence | 0.01778 | 0.03275 | 26.03 | 21.74 | 0.8701 |
| Registered regression | 0.01398 | 0.02239 | 27.60 | 25.04 | 0.8950 |
| **LOO-gate (new)** | **0.01263** | **0.02013** | **28.38** | **25.96** | **0.9096** |
| Registered diffusion, 1 sample (subset n=1,187) | 0.01614 | 0.02442 | | | |
| Registered diffusion, ensemble mean (same subset) | 0.01434 | 0.02244 | | | |
| (subset) linear / regression / LOO-gate | 0.01598 / 0.01406 / 0.01261 | | | | |

Paired differences (MAE; 95 % cluster-bootstrap CI, 10,000 resamples): linear − gate **+3.16e-3 [+2.33, +4.14]** (−20.0 %, win rate 0.70); linear − regression +1.81e-3 [+1.23, +2.45]; regression − gate +1.35e-3 [+0.92, +1.84]; subset: linear − diffusion mean +1.64e-3 [+0.88, +2.54], linear − diffusion single −0.16e-3 [−0.92, +0.75], diffusion mean − gate +1.73e-3 [+1.26, +2.28].
Per area, linear − gate (1e-3, CI): Iowa +3.78 [2.15, 5.80] · Po valley +1.51 [−0.07, 3.41] · N. China +1.34 [0.54, 2.22] · California +3.69 [0.49, 8.02] · São Paulo +3.30 [1.11, 6.44] · Lincolnshire −0.16 [−0.80, 0.45] (n=238) · Black Forest +1.88 [0.72, 3.12] (n=242) · Madrid +3.88 [3.34, 4.40]. Registered regression beats the gate at Po valley and Lincolnshire (the cloudy, long-gap sites).
By nearest-context gap (gate/linear): 2–3 d 0.78, 4–5 d 0.81, 6–10 d 0.91, >10 d 0.72 (n=369, wide CI). By season: DJF 0.71, MAM 0.80, SON 0.84, JJA 0.86.
**Pre-registered decision rule: lower CI bound > 0 and gain > 0 in ≥6/8 areas → both met.**

**Original test split T — 2,756 samples, 154 clusters (non-confirmatory)**
| Method | MAE | RMSE | PSNR mean | PSNR pooled | SSIM |
|---|---|---|---|---|---|
| Linear | 0.01559 | 0.02728 | 27.13 | 23.32 | 0.8420 |
| Regression (registered) | 0.01755 | 0.02473 | 26.03 | 24.18 | 0.8316 |
| Diffusion mean / single (registered) | 0.01762 / 0.01942 | 0.02462 / 0.02665 | 25.88 / 24.72 | 24.22 / 23.53 | 0.8252 / 0.7585 |
| **LOO-gate (new)** | **0.01311** | **0.01944** | **28.33** | **26.27** | **0.8765** |
Linear − gate +2.48e-3 [+1.54, +3.59]e-3 (−15.9 %; win 0.67): Punjab +1.10 [0.33, 2.01], Flevoland +5.14 [3.02, 7.74]; gate vs regression +4.44e-3 [3.23, 5.70].
Per band (gate vs linear, test): see `FINAL_test.json`. Trade-off statement: the registered networks improve RMSE and pooled-PSNR relative to linear while worsening MAE and mean-PSNR on T; the gate improves **all** of MAE, RMSE, both PSNRs and SSIM on both C and T, so the "different error distribution" caveat does not apply to it.

**Disclosures.** (i) The original test results were known before this phase, so T is not confirmatory. (ii) The LOO-gate family was suggested by development-site analysis (C1) which preceded the pre-registration of its final configuration; selection of the final configuration used nested leave-one-site-out. (iii) The confirmatory areas share sensor, period (2023–24) and processing with the development data. (iv) The registered diffusion was evaluated on 1/9 of C (cost). (v) The two smallest areas (n=238, 242) have wide CIs.

## 5. Uncertainty calibration
| Interval | Set | Coverage (nominal 90 %) | Mean width |
|---|---|---|---|
| LOO-gate, frozen q_b·E_w (dev-calibrated, q=1.63/1.69/1.84/2.39) | dev LOSO (held-out sites) | 0.868–0.928 (mean 0.900) | 0.069 |
| | **C (new areas)** | **0.909** (areas 0.881–0.950; bands B02 0.917, B03 0.923, B04 0.912, B08 0.884) | 0.0655 |
| | T (original test) | 0.909 (Punjab 0.891, Flevoland 0.943) | 0.0664 |
| Registered diffusion, mean ± 1.645·std (6 members) | T / C-subset | 0.536 / 0.602 | 0.0323 / 0.0288 |
| Registered diffusion, mean ± 2.646·std (dev-derived k90) | C subset | see `E2_diffusion_scaled_planetary_computer_confirm.json` | |
Coverage and interval width are reported on independent data (C) for the frozen gate intervals; accuracy and calibration are reported separately. The gate's intervals are a calibrated *marginal* 90 % band whose width scales with the sample's leave-one-frame-out error; per-pixel conditional coverage was not assessed beyond area/band.

## 6. Learned corrections on top of the gate (EXP-3) and relative-time-only conditioning (EXP-2)
*(to be completed – see `experiments/EXPERIMENT_LOG.md`.)*

## 7. Candidate-by-candidate verdict
| Candidate | What was done | Verdict |
|---|---|---|
| A residual correction | already the registered formulation; LOSO of it (EXP-1); residual NN on the gate (EXP-3) | residual-to-linear transfers on average (0.92) but not at 5-day sites; see §6 for the gate baseline |
| B baseline-preserving gate | learned-residual shrinkage α (EXP-1) and the data-driven LOO-gate (EXP-C) | learned shrinkage: little help; LOO-gate: **works (C and T)** |
| C objective alignment | audit: stage 1 L1 = aligned with MAE; stage 2 v-MSE yields mean-seeking ensemble, no MAE benefit over its base; L1 vs L2 *selection* in the gate: no difference | the diffusion stage is not aligned with the MAE metric and adds nothing to point accuracy; sample-balanced / objective variants of the network were not run |
| D temporal conditioning | audit + ablation (B3); EXP-2 | the network conditions on absolute date, relative offsets, clear fraction; it does **not** know the baseline's per-pixel gaps or the number of valid frames; physical time and diffusion timestep are separate embeddings (summed). Relative-only test: §6 |
| E sampling/uncertainty | E1/E2 | under-dispersion is not mainly an in-sample artefact; sampler steps, member count and interval construction matter; the gate's conformal intervals are calibrated |

## 8. Limitations and next steps
Same sensor/period; 6 development sites; hyper-parameters of the gate (window, LOO frames, τ, candidate family) were chosen on those sites and are not optimal in a global sense; the gate is a per-sample patch-level selection (per-pixel gating, learned candidate weights and cross-orbit radiometric terms were not explored); the gate does not use sub-daily or view-geometry metadata; only 4 bands. Recommended next steps: (1) test the gate and the networks on a second fresh set including longer gaps and cloudy regions (Po valley/UK suggest the network helps there); (2) train a learned model whose input includes the gate's candidate set and LOO errors (EXP-3 tests a first version); (3) cross-fit stage-2 diffusion on out-of-fold residuals and use a conformal layer; (4) site-balanced training and gap-aware sampling; (5) add view/sun geometry from STAC metadata.

## 9. Reproduce
See `docs/FINAL_REPORT.md` §Commands (also `experiments/logs/commands.log`).
