"""E1 (dev sites only): why is the registered diffusion ensemble under-dispersed, and does aggregation/sampling matter?

Runs the REGISTERED diffusion checkpoint (runs/dif_v2_s2/best.pt) on subsets of TRAIN (in-sample for stages 1 and 2) and VALIDATION
(out-of-sample for both stages) and compares:
  * spread/error and 90 % coverage in-sample vs out-of-sample           (tests the 'in-sample residual shrinkage' explanation)
  * Gaussian vs finite-sample (t, sqrt(1+1/S)) interval construction
  * ensemble mean vs ensemble median (MAE-aligned aggregator), member count 6 vs 18, DDIM steps 10/25/50
Writes experiments/results/E1_diffusion_dev.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
from stdiff.engine import load_predictor  # noqa: E402

def grad_energy(x):
    gy, gx = np.gradient(x, axis=(-2, -1))
    return float(np.sqrt(gx ** 2 + gy ** 2).mean())


pred = load_predictor(ROOT / "runs/dif_v2_s2/best.pt", DEVICE)
res = {}
for split, stride in (("train", 80), ("validation", 50)):
    ds = SampleSet(split, train=False)
    ids = np.arange(0, len(ds), stride)
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    acc = {}
    def add(k, v):
        acc.setdefault(k, []).append(v)
    for k in range(0, len(ids), 8):
        sel = ids[k:k + 8]
        batch = to_device(torch.utils.data.default_collate([ds.__getitem__(int(j), rng=None) for j in sel]), DEVICE)
        tgt = x_to_refl(batch["tgt"]).cpu().numpy(); lin = x_to_refl(batch["lin"]).cpu().numpy(); v = batch["tvalid"].cpu().numpy().astype(bool)
        for S, steps in ((6, 25), (18, 25), (6, 10), (6, 50)):
            out, base = pred(batch, S, steps, gen)
            s = x_to_refl(out).cpu().numpy()                           # (B,S,4,H,W)
            reg = x_to_refl(base).cpu().numpy()
            tag = f"S{S}_st{steps}"
            for i in range(len(sel)):
                vi = v[i]
                si = s[i][:, :, vi]; yi = tgt[i][:, vi]                # (S,4,P), (4,P)
                mean, med = si.mean(0), np.median(si, 0)
                sd = si.std(0, ddof=1)
                e_mean = np.abs(mean - yi).mean(); e_med = np.abs(med - yi).mean(); e_one = np.abs(si[0] - yi).mean()
                e_reg = np.abs(reg[i][:, vi] - yi).mean(); e_lin = np.abs(lin[i][:, vi] - yi).mean()
                z = stats.t.ppf(0.95, S - 1) * np.sqrt(1 + 1 / S)
                cov_g = (np.abs(yi - mean) <= 1.645 * sd).mean()
                cov_t = (np.abs(yi - mean) <= z * sd).mean()
                # empirical 5-95 % member quantile interval (S=18 only is meaningful)
                lo, hi = np.quantile(si, .05, 0), np.quantile(si, .95, 0)
                cov_q = ((yi >= lo) & (yi <= hi)).mean()
                add(f"{tag}/mae_mean", e_mean); add(f"{tag}/mae_median", e_med); add(f"{tag}/mae_single", e_one)
                add(f"{tag}/cov90_gauss", cov_g); add(f"{tag}/cov90_t", cov_t); add(f"{tag}/cov90_quantile", cov_q)
                add(f"{tag}/spread", sd.mean()); add(f"{tag}/abs_err_mean", np.abs(mean - yi).mean())
                add(f"{tag}/rmse_mean", float(np.sqrt(((mean - yi) ** 2).mean())))
                if S == 6 and steps == 25:
                    add("grad_target", grad_energy(tgt[i])); add("grad_lin", grad_energy(lin[i])); add("grad_reg", grad_energy(reg[i]))
                    add("grad_ens_mean", grad_energy(s[i].mean(0))); add("grad_single_sample", grad_energy(s[i][0]))
                    add("mae_reg", e_reg); add("mae_lin", e_lin)
                    # spread skill: rank correlation between pixel spread and pixel abs error (subsampled)
                    sub = np.random.default_rng(0).choice(sd.size, 4000, replace=False)
                    add("spearman_spread_err", float(stats.spearmanr(sd.ravel()[sub], np.abs(mean - yi).ravel()[sub])[0]))
                    # regression correction magnitude vs member deviation magnitude
                    add("mean_abs_reg_minus_lin", float(np.abs(reg[i][:, vi] - lin[i][:, vi]).mean()))
                    add("mean_abs_member_minus_reg", float(np.abs(si - reg[i][:, vi][None]).mean()))
    res[split] = {k: float(np.nanmean(v)) for k, v in acc.items()}
    res[split]["n_samples"] = len(ids)
    print(split, json.dumps({k: round(v, 5) for k, v in res[split].items()}, indent=0)[:3000], flush=True)
(RES / "E1_diffusion_dev.json").write_text(json.dumps(res, indent=1))
