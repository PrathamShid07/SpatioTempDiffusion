# DiffusionSat: what it did, and what we transferred

Sources read: local paper `research paper .pdf` (ICLR 2024 conference version, 19 pages incl. appendix), official
repository `samar-khanna/DiffusionSat` (cloned to `external/DiffusionSat`, shallow clone at the time of this analysis),
README checkpoint table, Zenodo record metadata. The arXiv abstract page / project website / OpenReview pages were
**not** compared line by line (no web-page reader was used); the comparison below is paper-PDF vs repository code.

## 1. Verified facts (with source)

**Architecture / initialisation**
* Single-image model = Stable Diffusion 2.1 UNet (`SatUNet`, `diffusionsat/sat_unet.py`) initialised from SD2.1 weights
  (`train_text_to_image.py:523`), VAE and CLIP text encoder frozen (`:530-531`); the *whole UNet is fine-tuned*
  (paper A.1: 8x A100, batch 128, 100k iters, lr 2e-6, AdamW; launch script `launch_256_...sh`: bs 16, 150k steps, lr 4e-6,
  `--snr_gamma=5.0`, `--num_metadata=7`, 256 px).
* Conditional tasks = ControlNet on top of the frozen single-image UNet (`train_controlnet.py:766-769`: vae/unet/text-encoder
  frozen, only the ControlNet is trained). `ControlNetModel3D.from_unet` copies the UNet encoder + metadata embeddings.
* 3D ControlNet (`diffusionsat/controlnet_3d.py`): conditioning images stacked along a time axis, 3D convolutions in the
  conditioning embedding, zero-initialised 1x1x1 convs on each skip output, `TransformerTemporalModel` blocks on the down
  path mixed with the spatial path via a learned scalar alpha initialised to 0 (`MixingParam`, "mixattn").
* Metadata (`sat_unet.py:190-199, 544-557`): 7 scalars `[lon, lat, gsd, cloud_cover, year, month, day]`, normalised
  (`data_util.py:445 metadata_normalize`, x1000 scale), each passed through the *sinusoidal timestep projection* and its own
  MLP (`nn.ModuleList` of 7 `TimestepEmbedding`), all summed into the diffusion-timestep embedding. Target metadata goes through
  the UNet/ControlNet embedding; **conditioning-frame metadata is embedded per frame** (`controlnet_3d.py:616-633`).
  10% element-wise metadata dropout (set to 0, not -1; the authors say so in a comment, `train_controlnet.py:1186-1197`).
* Text: caption "a satellite image of a {class} in {country}" through CLIP, plus metadata.
* Objective: plain MSE on the scheduler's prediction type (epsilon or v from the SD2.1 scheduler config,
  `train_controlnet.py:1237-1244`); single-image training uses min-SNR weighting gamma=5 (checkpoint name `snr5`). Sampler:
  DDIM, 100 steps, guidance scale 1.0 (paper A.1). Latent diffusion in the SD VAE space.

**Temporal prediction (fMoW)**
* Frames per location are sampled **randomly** (`fmow_temporal_images`, `random.sample`); the first sampled frame is the
  target, the rest are context -> arbitrary temporal order, so the model learns both past and future prediction from the
  target-metadata date; the paper evaluates `t' > t` and `t' < t` separately (target earlier/later than the first conditioning image).
* Locations with fewer frames are padded by copying an image. Training uses 1 target + 3 conditioning frames.
* Baselines in the paper: Pix2Pix, cGAN fusion (Texas), STSR, MCVD, "SD + 3D CN" (no satellite pretraining), DiffusionSat + 2D CN.
  Metrics: SSIM, PSNR, LPIPS (and FID/IS/CLIP for single-image samples).
* **Ablation actually supported** (paper section 4.3 text): pretraining on satellite data beats fine-tuning from SD weights;
  3D ControlNet beats channel-stacking + 2D ControlNet - "across all metrics". Nothing isolates metadata conditioning's
  contribution to temporal results in the text I read, beyond the qualitative claim that models without metadata tend to copy an input frame.

**Discrepancies found (paper vs code)**
1. Section 4: "if T<4 we add copies of the latest image"; Appendix: "pick one of the conditioning images and copy it";
   code (`data_util.py:489-492`): appends `'input-0.npy'` (the first key), i.e. neither description exactly.
2. fMoW-temporal learning rate: paper A.1 says 4e-4; `launch_fmow_temporal_md_controlnet.sh` says `2e-05`; batch 16 in the script vs. 4 GPUs in the paper.
3. Paper: "sequences of at-most 3 conditioning images"; Section 4: pad to 4 images (= target + 3). Consistent only if the count includes the target.
4. README lists published checkpoints for single-image 256/512, Texas super-resolution, and fMoW Sentinel->RGB super-resolution.
   **No fMoW-temporal or xBD checkpoint is listed in the README table.**

**Checkpoint availability / licence (Zenodo API metadata, not downloaded):** single-image 256 px: 30.0 GB; Texas 3D-ControlNet:
7.2 GB; fMoW super-res ControlNet: 6.6 GB; licence CC-BY-4.0. They additionally require SD2.1 base weights (VAE, text encoder).

## 2. What is demonstrated vs hypothesised
Demonstrated by the paper: satellite pretraining > SD fine-tuning; 3D ControlNet > stacked 2D ControlNet; DiffusionSat beats STSR/MCVD on SSIM/PSNR/LPIPS
for fMoW temporal. Hypotheses (not isolated by ablations I could verify): that numeric metadata conditioning is what lets the model "capture season",
that scale/diversity of data is what matters most, and that these results transfer to 10 m multispectral time series.
Note also that the paper's evaluation is against other learned models, **not against linear temporal interpolation**, and fMoW frames are sparse,
years apart, RGB, sub-metre - a different regime from dense 5-day Sentinel-2 series.

## 3. Comparison table

| Area | DiffusionSat (verified) | Current SpatioTempDiff | Proposed / implemented change |
|---|---|---|---|
| Model initialisation | SD2.1 UNet weights, then satellite fine-tune; ControlNet copied from the frozen UNet (`train_*.py`) | **No earlier code/checkpoint/notes exist in this workspace** (searched home folders); cannot be inspected | From scratch (11.5 M params): no compatible 4-band 10 m prior exists (see section 4) |
| Temporal conditioning | 3D ControlNet: frames as a time axis, temporal transformer, zero convs, learned mixing alpha (`controlnet_3d.py`) | n/a | Shared per-frame encoder + per-pixel, per-scale **attention pooling over frames** + zero-init injection (`stdiff/model.py`) |
| Metadata encoding | 7 scalars, sinusoidal + one MLP each, summed into time embedding; per-frame cond metadata | n/a | Same pattern; scalars = signed dt, abs dt, clear fraction, target year; **periodic Fourier season phase** (hemisphere-shifted); **no raw lon/lat** (5 train areas would let the net memorise sites) |
| Architecture | 865 M UNet + ~360 M ControlNet, latent space (SD VAE), 256 px | n/a | 11.5 M pixel-space UNet at 64x64 (2x2 patchify), 4 bands, 128 px patches |
| Training targets | random frame of a location = target; others random-ordered context; past or future | n/a | Target = clean date from manifests; context = K nearest in |time| (random among 2K at train time); target date never in context; **target = residual to linear interpolation** (new hypothesis) |
| Loss / diffusion | MSE on eps/v, min-SNR 5 (single-image), DDPM 1000 steps, DDIM-100 | n/a | v-prediction, min-SNR 5, cosine schedule, DDIM-25, masked to valid target pixels; plus deterministic L1 regression ablation |
| Dataset preparation | fMoW/Satlas/SpaceNet RGB, sparse revisits, metadata from JSON | n/a | Verified Sentinel-2 L2A dataset, SCL + haze screened targets, geographic split |
| Training scale | 4-8 A100s, 40k-150k its, batch 16-128 | n/a | One Apple M5 (16 GB), minutes-hours budget, batch 16 |
| Evaluation / baselines | SSIM/PSNR/LPIPS vs Pix2Pix, STSR, MCVD, SD+3D CN; **no linear-interpolation baseline** | n/a (previous result "worse than linear" is not reproducible here) | Registered protocol (`docs/evaluation_protocol.md`): linear, persistence, regression ablation; cluster-bootstrap CIs; CRPS/coverage |
