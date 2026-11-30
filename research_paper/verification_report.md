# Verification report — SpatioTempDiff paper

Scope: what was checked before each statement in `main.tex` was written, how, and what could not be checked.
Nothing under `runs/`, `experiments/`, `data/`, `docs/` or `stdiff/` was modified; all scripts in `research_paper/` are read-only on those folders.

## 1. Evidence base inspected
`docs/FINAL_REPORT.md`, `docs/FOLLOWUP_EXPERIMENT_REPORT.md`, `docs/diffusionsat_analysis.md`, `docs/evaluation_protocol*.md` (+ `.sha256`), `experiments/EXPERIMENT_LOG.md`, `experiments/logs/*`, `experiments/results/*`, `stdiff/*.py` (all), `experiments/scripts/temporal.py`, `c5_loo_gate_run.py`, `u1_gate_uncertainty_dev.py`, `config/extraction*.yaml`, `build_dataset.py` (haze function), `s2lib.py`, `data/*/manifests`, `data/*/reports`, `runs/*/config.json`, `runs/*/*_log.csv`, `runs/eval/test_final/*`, `runs/CHECKPOINT_HASHES.txt`, `external/DiffusionSat` (listing, README, `git log`), website example data. Unit tests: `pytest tests` → **28 passed** (the report says 22; the follow-up added tests).

## 2. Authors / affiliations
Names exactly as given (Pratham Shid, Raj Sonawane, Darshan Yadav). A text search of the repository found none of these names and no institution; affiliation (Department of CSE, S.P.I.T., Mumbai, India) and e-mails were supplied by the user in the conversation and are not independently verified. No acknowledgment section (nothing documented).

## 3. Dataset facts (recomputed from `data/planetary_computer/manifests/*.jsonl`)
15,922 samples; train 8,217 (5 areas), validation 4,949 (area 05 Phoenix), test 2,756 (areas 01 Punjab 1,813 and 02 Flevoland 943); clusters 490/225/154; manifest hashes equal those stored in the training configs; areas disjoint across splits; target date ∉ context (0 violations); scenes 1,258 (119/158/84/152/257/105/276/107); 25 patches per 640×640 AOI (200 patches). Minimum cross-split distance 530.3 km. Haze threshold 0.03 (`config/extraction.yaml`), function `_patch_haze` in `build_dataset.py`; the Punjab-pilot provenance is documented in `docs/evaluation_protocol.md` and `FINAL_REPORT.md` §8 (the pilot directory `data/planetary_computer_pilot` contains only study_area_01). I could not independently re-derive *when* the threshold was chosen relative to the split assignment beyond these documents.

## 4. Results reproduction (`verify_numbers.py`, 51 checks, 0 failures — see `verify_numbers.out`)
All numbers of the registered table (MAE, RMSE, PSNR) reproduce from `runs/eval/test_final/per_sample.csv`; paired CIs were recomputed with `stdiff.analyze.cluster_bootstrap_diff` (seed 0, 10,000 resamples) and match; coverage 0.536, CRPS 0.0136, spread/error 0.56; follow-up numbers match `FINAL_confirm.json`/`FINAL_test.json`/`E2_*.json`; checkpoint and protocol SHA-256 match `CHECKPOINT_HASHES.txt` / `evaluation_protocol.sha256` and the strings in the paper; parameter count 11,449,209 by instantiation. File timestamps: protocol written 2026-10-18 21:03; checkpoints 2026-10-18 22:37 / 2026-10-19 00:04; test inference outputs 2026-10-19 06:19 — consistent with "registered before test inference" (timestamps are weak evidence; the protocol text and hash file are the primary record).
I did **not** re-run model inference; the project's own audit (A3) re-ran 160 test samples and matched to 1e-9, which I cite as reported.

## 5. Discrepancies between the project's reports/prompt and the artifacts
| Item | Report / task text | Artifact | Handling in paper |
|---|---|---|---|
| Test samples with a context date ≤5 d | "86%" (FINAL_REPORT, task text) | 2,404/2,756 = **87.2%** (per-sample CSV and A1 audit; FOLLOWUP report also says 87%) | 87.2% used; discrepancy stated |
| PSNR convention | single "PSNR" column; linear best | table value is the **mean of per-sample PSNR**; pooled-MSE PSNR flips the ranking (23.32 / 24.18 / 24.22 dB) | both conventions reported and defined |
| Training speed | 0.42 / 0.65 s per step | `train_log.csv` mean 0.55 / 0.86 s (includes validation) | logged values reported; difference stated |
| Unit tests | 22 | 28 pass | 28 not quoted in paper |
| "Models never beat linear" framing | FINAL_REPORT bottom line | follow-up: learned models beat linear on the 8 new areas; test failure is area-specific | both reported |
| Landes LOSO ratio | 0.921 (report) | log prints 0.9205 | 0.921 (round-half-up of the log value) |
| Clipping sensitivity | "ratios unchanged" | A4 covers linear vs gate only; against *unclipped* targets the Phoenix ratio changes 0.70→0.95 | stated precisely in §III-A |
| Follow-up §6 (EXP-2/EXP-3) | "to be completed" | no result files; only 3 of 6 EXP-2 fold directories exist | not reported; listed as incomplete |

## 6. Implementation ↔ paper mapping
| Paper statement | Code |
|---|---|
| Reflectance (DN−1000)/10⁴, model space 2·clip(ρ,0,0.4)/0.4−1 | `s2lib.py:24,155-173`, `stdiff/data.py` |
| clear_eroded mask, SCL classes, 4-px dilation | `config/extraction.yaml`, `s2lib.py` mask bits |
| Target eligibility (≥0.95 clear, no invalid, haze ≤0.03) | `build_dataset.py:262-320` |
| K=6 nearest context, random 6 of 12 nearest in training, dihedral augmentation, metadata scalars | `stdiff/ds.py` |
| Linear interpolation, one-sided hold, fallback constants | `stdiff/data.py:linear_interp`, `stdiff/precompute_baseline.py:34` |
| Persistence = nearest context frame, fill from linear | `stdiff/evaluate.py:97` |
| Frame encoder, attention pooling, zero-init injection, 12-ch input, patchify 2×2, PixelShuffle, metadata embeddings, time embedding | `stdiff/model.py` |
| Residual parameterisation, stage 2 reference = frozen stage-1 prediction | `stdiff/engine.py` (`Predictor`, `reconstruct`), `stdiff/train.py:176-178` |
| Cosine schedule, v-target, min-SNR weight, DDIM η=0, 25 steps | `stdiff/diffusion.py` |
| Losses, optimiser, LR schedule, EMA, validation/selection | `stdiff/train.py` |
| MAE/RMSE/PSNR/SSIM/CRPS/coverage definitions | `stdiff/evaluate.py:38-59,115-120`, `stdiff/analyze.py` |
| Cluster bootstrap | `stdiff/analyze.py:32-40` |
| LOO-gate, candidates, softmin, intervals, q multipliers | `experiments/scripts/temporal.py:110-144`, `c5_loo_gate_run.py`, `U1_frozen_q.json` |

Things the paper deliberately does **not** claim: attention across time beyond pooling (none is implemented); metadata dropout (none); text conditioning (none); any use of DiffusionSat weights or code (no `from_pretrained`, no import from `external/`, no weight files in `external/DiffusionSat`).
Note: the code comment calls the per-frame metadata a "FiLM" modulation; the implementation adds a per-channel bias (`ResBlock`: `h + self.e(emb)`), and the paper says "per-channel biases".

## 7. Literature verification
Method: web searches in this session against arXiv / publisher / CVF / DLR / DBLP listings. "Searched" = title, authors, venue, year and (where listed) DOI were seen in a search result in this session. "Prior knowledge" = well-known venue/pages not re-fetched this session.

| Key | Status |
|---|---|
| khanna2024diffusionsat | Searched: arXiv:2312.03606, authors (Khanna, Liu, Zhou, Meng, Rombach, Burke, Lobell, Ermon), ICLR 2024 (DBLP). Technical content from the local PDF and official code (`docs/diffusionsat_analysis.md`). The project-page URL given in the task (`samarkhanna.com/DiffusionSat/`) was **not fetched**; a search returned `samar-khanna.github.io/DiffusionSat/`. |
| diffusionsat_repo | Local clone, remote `github.com/samar-khanna/DiffusionSat`, HEAD 68259b0 |
| drusch2012sentinel2, claverie2018hls, gao2006starfm, chen2004sg, meraner2020dsen2cr, ebel2022sen12mscrts, ebel2023uncrtaints, gonzalezcalabuig2025ganfilling, requenamesa2021earthnet, sarukkai2020stgan, gneiting2007scoring, field2007bootstrapping, price2025gencast | Searched (DOI/venue/pages as in the `.bib`; Drusch author list truncated "et al." because the records disagreed; GenCast pages/volume omitted — not confirmed) |
| zou2024diffcr | Searched: arXiv:2308.04417; TGRS 2024 DOI from a third-party listing — volume/pages omitted |
| tang2024crsdiff | Searched: authors (arXiv v4), TGRS vol. 62, art. 5638714 per a search summary; arXiv:2403.11614 |
| yu2025satellitemaker | Searched: arXiv:2504.12112 (preprint only) |
| mardani2023corrdiff | Searched: arXiv:2309.15214 (v4 Aug 2024). A *Communications Earth & Environment* version was **not confirmed**, so it is cited as arXiv. Author list abbreviated. |
| hang2023minsnr | Searched: arXiv:2303.09556 and authors; the **ICCV 2023 venue/pages were not confirmed** in results (prior knowledge) |
| garnot2020pse | Searched: CVPR 2020, pp. 12325–12334 (CVF); the IEEE DOI seen was not confirmed, so none is given |
| ho2020ddpm, song2021ddim, nichol2021improved, salimans2022progressive, rombach2022ldm, zhang2023controlnet, wang2004ssim, christie2018fmow, lakshminarayanan2017ensembles, loshchilov2019adamw | **Prior knowledge only**, not re-fetched this session; please spot-check venue/pages |
| planetarycomputer | Web search confirmed the collection and Sen2Cor processing; the URL itself was not fetched |

Claims attributed to prior work in §II were restricted to what the retrieved abstracts/listings state (e.g. STARFM blends Landsat/MODIS; HLS notes cloud-mask omissions; CorrDiff's authors note calibration is challenging; CRS-Diff uses text/metadata/image conditions; UnCRtainTS predicts multivariate uncertainty). Statements that "typical comparisons are against learned models rather than interpolation" in §II-B/C are my characterisation of the cited works' abstracts and of DiffusionSat's verified comparison set; they were not exhaustively checked for every cited paper and should be treated as a general observation.

## 8. Final checklist (task §11)
| Item | Status |
|---|---|
| Three author names correct | Yes |
| No institutional details invented | Yes (supplied by the user) |
| IEEE conference template used correctly | `IEEEtran`, `[conference]`, compiles; **page length (13) exceeds typical 6–8-page limits** |
| Abstract matches results | Yes (0.01559 / 0.02462 / 0.01762 / 53.6% / 10,682 samples) |
| Quantitative results match artifacts | Yes, 51 programmatic checks |
| Equations correct | Self-checked against the code; DDIM x̂₀/ε̂ recovery from v and min-SNR-for-v weight match `diffusion.py`. Not peer-reviewed |
| Methodology matches code | Yes (§6) |
| DiffusionSat described accurately; no pretrained weights claimed | Yes |
| Every citation valid / every reference cited | 32/32 cited and defined; see §7 for items verified only from prior knowledge |
| Every figure/table numbered and referenced | Yes (Figs. 1–7, Tables I–XI) |
| Negative results and limitations disclosed | Yes |
| PDF compiles without LaTeX errors | Yes (Tectonic 0.17); three overfull boxes of at most 3.2 pt remain |
| Sources editable | Yes |
| Test protocol not altered | Yes — no change to protocol, checkpoints, or result files |

## 9. Unresolved issues
1. Paper length (13 pages) vs conference limits.
2. Literature items in §7 marked "prior knowledge" and the project-page URL need a manual spot-check.
3. When the haze threshold was fixed relative to the split seed cannot be established from artifacts beyond the documents; the paper states the documented facts only.
4. Follow-up EXP-2 / EXP-3 were never completed; they are excluded.
5. Qualitative figure (Fig. 5) uses five fixed-rule test examples; three favour linear interpolation, and the fifth reference appears hazy — shown unfiltered.
6. The LOO-gate is a post-test-result development; its confirmatory evidence is the eight-area set only, which shares sensor/period/processing with development data.
