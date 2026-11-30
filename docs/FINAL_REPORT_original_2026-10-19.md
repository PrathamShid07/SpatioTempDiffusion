# SpatioTempDiff v2 — final report

**Bottom line: the new models do NOT beat linear temporal interpolation on MAE on the registered held-out test set.**
They reduce RMSE (about 10%) but increase MAE (about 13%), and they win only in subsets that were examined post hoc.

## 1. What DiffusionSat did (paper + code; details and discrepancies in `docs/diffusionsat_analysis.md`)
SD2.1 UNet fine-tuned on satellite imagery (single-image model), then a frozen-UNet ControlNet (3D with temporal transformer
and zero convs for sequences) trained per task; 7 numeric metadata scalars embedded by sinusoidal projection + per-scalar MLP and
summed into the time embedding (per-frame for context); random frame order (target = first random frame), v/eps MSE, min-SNR 5,
DDIM-100. Ablations support: satellite pretraining > SD fine-tuning; 3D ControlNet > stacked 2D. Its paper never compares against
linear interpolation. Paper/code discrepancies: padding rule, fMoW-temporal learning rate (4e-4 vs 2e-5), checkpoint list (no temporal checkpoint published).
Checkpoints (30 GB / 7 GB, CC-BY-4.0, RGB sub-metre 256 px latent models) were **not downloaded**: incompatible with 4-band 10 m data and a 16 GB machine.

## 2. Audit of the "current / previous" SpatioTempDiff
**No earlier model code, checkpoint, notes, evaluation results or website exist on this machine** (searched home folders). The earlier "worse than
linear" result therefore could not be audited or reproduced; this project was built from scratch on the verified dataset
(manifest counts re-verified: train 8,217 / validation 4,949 / test 2,756). Because no earlier test results are available, I cannot say whether
earlier experiments touched this test split; this split's test results were produced once, after the protocol was registered.

## 3. Why a linear baseline is hard to beat here (measured)
Linear interpolation MAE 0.0156 (test) / 0.0211 (validation); persistence is worse (0.0177 / 0.0234). 86% of test targets have a context date within 5 days;
the residual is dominated by view-angle/atmosphere/sensor noise. A regression diagnostic showed learnable signal on *validation* (area 05, Phoenix):
-21% MAE after 800 steps. That gain did not transfer to the test areas (agriculture, different climate): a domain-shift / overfitting-to-validation-site effect
(validation = one site was used for early stopping). Single diffusion samples cannot beat the baseline in MAE by construction (a sample is a draw, not the conditional mean).

## 4. What was built
* Pipeline: `stdiff/` (data, baseline cache, patch cache, model, diffusion, train, evaluate, analyze, make_examples, plots); 22 unit tests pass.
* Model: 11.45 M-parameter pixel-space U-Net (2x2 patchify, 64x64 working resolution), shared per-frame encoder, per-pixel attention pooling over 6 context frames,
  zero-initialised injection, DiffusionSat-style per-scalar metadata MLPs (signed/abs date gap, clear fraction, target year) + periodic season phase
  (hemisphere shifted), no raw lon/lat. Target = residual to linear interpolation.
* Stage 1: deterministic regression (L1), 5,000 steps, bs 16, lr 3e-4 cosine, EMA 0.999; selected checkpoint step 3500 (val MAE 0.01707 vs linear 0.02163 on 192 val samples).
  `runs/reg_v2_s1b/best.pt` sha256 `b464e76f1dc1a92ec3e00ad562c1a3ad470b4c5b222e1e7b2c14dafd6cdfb161`.
* Stage 2: residual diffusion around the frozen stage-1 prediction (CorrDiff pattern): v-prediction, cosine schedule, min-SNR 5, 5,000 steps, lr 2e-4, DDIM-25 sampling;
  selected step 5000 (val ensemble-mean MAE 0.01657 vs linear 0.02033 on 96 val samples). `runs/dif_v2_s2/best.pt` sha256 `57159f937ebd1c0d9e118593bfdee42e547528fe46366a1fc4b19280543f8829`.
* Compute (Apple M5, 16 GB, MPS): 0.42 s/step (regression), ~0.65 s/step (diffusion); 1.0 s per 6-member prediction. A first run stalled on memory-mapped reads; fixed with a patch-major cache (verified identical by test); the aborted run `runs/reg_v2_s1` (375 steps) is kept, not used.

## 5. Registered test results (full test set, 2,756 samples, 154 (area, date) clusters; `runs/eval/test_final`, protocol sha256 `7e44f003…`)
| Method | MAE | RMSE | PSNR dB | SSIM |
|---|---|---|---|---|
| Linear interpolation | **0.01559** | 0.02728 | **27.13** | **0.842** |
| Persistence | 0.01766 | 0.03057 | 26.11 | 0.813 |
| Regression base | 0.01755 | 0.02473 | 26.03 | 0.832 |
| Diffusion, 1 sample | 0.01942 | 0.02665 | 24.72 | 0.759 |
| Diffusion, ensemble mean (6) | 0.01762 | **0.02462** | 25.88 | 0.825 |

Linear − model MAE (95% cluster-bootstrap CI): regression −0.00196 [−0.00323, −0.00063]; diffusion mean −0.00203 [−0.00329, −0.00070]; the decision rule (CI entirely > 0) is **not met**.
Better than linear on 41% (regression) / 38% (diffusion mean) of samples. By area (MAE linear / regression / diffusion mean): Punjab 0.0147 / 0.0160 / 0.0164; Flevoland 0.0174 / 0.0205 / 0.0199.
Per band MAE (linear / diffusion mean): B02 0.0166 / 0.0172, B03 0.0150 / 0.0167, B04 0.0143 / 0.0169, B08 0.0165 / 0.0196.
Calibration (6 members): CRPS 0.0136, nominal-90% Gaussian interval coverage 53.6%, spread/error 0.56 → **under-dispersed**.
Post-hoc (not part of the decision): models beat linear for gaps of 5–15 days (0.0179 / 0.0177 vs 0.0198, CI includes 0), >15 days (n=22), and DJF; they lose when a context date is ≤5 days away (86% of samples) and in JJA.
Runtime: 3,234 s for 2,756 × 6 members × 25 steps on MPS (about 1.2 s/sample).

## 6. Website (`website/`)
Five examples chosen by a fixed rule (hash-ranked 2 per test area + the largest-gap case) — in 3 of 5 the model is worse than linear; unfiltered. Shows contexts with dates, reference
(labelled held-out), diffusion mean/sample, regression base, linear baseline, error and uncertainty maps, checkpoint id/hash, measured timings, downloads (.npz/PNG). Verified in headless Chrome:
desktop 1280 px and true 390 px viewport (no horizontal overflow), tab/colour/view toggles, all images and downloads load. Launch: `python3 -m http.server -d website 8000` → http://localhost:8000.

## 7. Commands
See the "Reproduce" block on the website and `README_dataset.md` (dataset). Training: `python -m stdiff.train --name reg_v2_s1b --mode regression --steps 5000 --lr 3e-4 --workers 2`, then
`python -m stdiff.train --name dif_v2_s2 --mode diffusion --base-ckpt runs/reg_v2_s1b/best.pt --steps 5000 --val-every 1000 --val-n 96 --workers 2`. Evaluation:
`python -m stdiff.evaluate --split test --diffusion runs/dif_v2_s2/best.pt --members 6 --steps 25 --out runs/eval/test_final && python -m stdiff.analyze --eval-dir runs/eval/test_final`.

## 8. Limitations / honest status
* No improvement over linear interpolation on MAE; this is not a reproduction of DiffusionSat (no pretrained weights, no VAE/ControlNet/text).
* Test = two sites; validation = one site used for early stopping (likely cause of the validation→test gap); only 5 training sites.
* Targets screened by SCL + a haze heuristic chosen using a Punjab (test-area) pilot; residual cloud/haze in "clean" targets counts as model error.
* Diffusion is under-dispersed (53.6% vs 90% nominal); single samples are not validated reconstructions.
* Possible next steps (untested hypotheses): validate on several sites; train/evaluate with larger gaps or a gap-conditional gate that falls back to linear when a context date is within ~5 days; more training regions.
* Dataset redistribution: Sentinel-2 L2A via Planetary Computer (Copernicus terms); the DiffusionSat repo is cloned only for reading in `external/`; no DiffusionSat weights were used.
