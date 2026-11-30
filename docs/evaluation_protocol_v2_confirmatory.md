# Evaluation protocol v2 — follow-up study (registered 2026-10-26, before the selected method was run on any non-development data)

This document does **not** replace `docs/evaluation_protocol.md` (sha256 `7e44f003…`), whose registered results are kept unchanged.
It governs the one-time evaluation of the method selected during the follow-up phase.

## 0. What was seen before this was written (disclosure)
* The registered test results (original test split: study_area_01 Punjab, study_area_02 Flevoland; 2,756 samples) were known before the follow-up phase began; the task description for this phase quotes them.
  Every modelling decision in the follow-up phase (choice of estimator family, hyper-parameters, uncertainty multipliers) was made on the six **development sites** (03 Balaton, 04 Berlin, 05 Phoenix, 06 Landes, 07 Nile delta, 08 Pampas)
  using leave-one-site-out analysis and **without** reading test-site targets or outputs beyond the already-registered per-sample CSV (and a bit-exact re-run of the first 160 test samples used only to audit the metric code).
  Context-only covariates of the test split (gap, change proxy, kind) were tabulated for a covariate-shift check. Test targets were not used for any decision. Nevertheless the *research question* was shaped by the test results,
  therefore the original test split is **not** a confirmatory set for the follow-up method.
* The confirmatory set below consists of eight **new** study areas (`config/extraction_confirm.yaml`, sha256 `6b5fd26b…`) selected, extracted and processed with the unchanged processing policy before any estimator or network was run on them.
  Their manifest (10,682 target samples, sha256 `0722f233…`) and the dataset validator (71/71 checks) were produced before this protocol was written.

## 1. Method under test (frozen)
**LOO-gate** = `experiments/scripts/temporal.py::loo_gate` with the parameters in `experiments/scripts/c5_loo_gate_run.py`
(sha256 of `temporal.py`: `16569fcc…`, of `c5_loo_gate_run.py`: `0ba3b5f0…`). In words: for every sample the 24 temporally nearest context frames having ≥5 % usable pixels form a window; seven per-pixel
candidates are computed (linear interpolation; Gaussian-kernel means with bandwidth 10/20/40 d; medians of the 3/5/9 nearest valid observations); each candidate is scored by how well it predicts each of the 8 nearest context frames from the
remaining frames (L1, on a 2×2-subsampled grid); the prediction is the softmin mixture of the candidates (temperature 0.05 relative to the best score). No target pixel and no learned weights are involved.
Selected on development data (EXP-C3: all six sites below linear; nested mean ratio 0.82) and frozen before this protocol.
**Uncertainty:** 90 % intervals pred ± q_b · E_w with q = [1.6334, 1.6913, 1.8397, 2.3866] (B02,B03,B04,B08), E_w = score-weighted LOO error of the sample; q frozen from six dev sites
(`experiments/results/U1_frozen_q.json`, sha256 `b4b8544e…`; leave-one-site-out coverage 0.868–0.928 per held-out site, mean 0.900).

**Conditional second candidate (NN residual on the gate, EXP-3).** Evaluated on the original test split / confirmatory set **only if** it meets its pre-registered dev success criteria (pooled LOSO ratio vs gate < 0.97 with CI excluding 1 and ≥4/6 sites < 1);
otherwise it is reported on development data only. Any other model variant (EXP-2) is not evaluated on non-development data.

## 2. Evaluation sets, methods and identical conditions
| Set | Role | Samples |
|---|---|---|
| C: confirmatory (8 new areas) | **primary** | 10,682 (all) for linear, persistence, registered regression, LOO-gate; registered diffusion on every 9th sample (6 members, 25 DDIM steps, seed 2024) because of cost |
| T: original test split | secondary, **non-confirmatory** | 2,756 (all); registered per-sample results of regression/diffusion are re-used unchanged from `runs/eval/test_final` |

Identical samples, target valid-pixel support (`clear_eroded` pixels of the target), reflectance scale (clip to [0, 0.4]), and metric code (`stdiff.evaluate.per_sample_metrics`) for every method.
Per-sample MAE/RMSE/PSNR/SSIM/per-band as in the registered protocol. Both PSNR conventions are reported (mean of per-sample PSNR, and PSNR of the pooled MSE); RMSE is pooled.

## 3. Endpoints and decision rules
* **Primary endpoint (set C):** Δ = mean over samples of [MAE(linear) − MAE(LOO-gate)], 95 % CI by cluster bootstrap over (area, target date) clusters (10,000 resamples, seed 0).
  *Claim "improves on linear interpolation on new geography"* iff the lower CI bound is > 0 **and** Δ > 0 in at least 6 of the 8 areas.
  If not met the result is reported as "not shown to improve". No other endpoint can rescue this claim.
* **Secondary (descriptive, no claims of confirmation):** RMSE ratio, PSNR (both), SSIM, per-band MAE, NDVI MAE and spectral-angle ratio, MAE by nearest-context gap bin (≤1.5, 2–3, 4–5, 6–10, >10 d) and by season and by area, win rates,
  comparison with the registered regression (all C samples) and registered diffusion (C subset; same samples for the comparison row).
* **Set T:** same endpoints, reported with the label "non-confirmatory".
* **Uncertainty (sets C and T):** empirical coverage (overall, per band, per area) and mean width of the frozen 90 % intervals. "Approximately calibrated" iff overall coverage ∈ [0.85, 0.95] on C; otherwise "miscalibrated".
  For the registered diffusion ensemble: coverage of its nominal 90 % Gaussian interval on the C subset, plus its width after a **dev-derived** rescaling (factor from development-site data only, see EXP-5); no recalibration on C or T.
* Everything is reported whether favourable or not, including per-area results where the method loses.

## 4. Reproducibility
Commands are in `experiments/logs/commands.log`; outputs are written to new directories under `experiments/results/` (never overwriting). The cluster definition, seeds and bootstrap code are those of `stdiff.analyze.cluster_bootstrap_diff`.

## 5. Known limitations accepted in advance
Same sensor family, period (2023–24) and processing baseline mix as the development data; SCL-screened targets (residual haze counts as error); the haze threshold 0.03 and all processing parameters were not re-tuned for the new areas;
the confirmatory areas are mostly farmland (6 of 8) plus two non-agricultural controls; no claim is made about periods or sensors outside this setting.
