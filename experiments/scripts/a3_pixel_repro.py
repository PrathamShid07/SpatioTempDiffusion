"""Phase A3: pixel-level re-run of the registered inference on the first N samples of a split (same seed, same batch
composition as stdiff.evaluate) saving every prediction array, then recompute all metrics with independent numpy code.

This is an *audit/reproduction* of the registered result (same checkpoints, same protocol); its output is not used for
any modelling decision.  Writes only to experiments/results/.

Run: .venv-model/bin/python experiments/scripts/a3_pixel_repro.py --split test --limit 160
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stdiff.analyze import read_csv  # noqa: E402
from stdiff.ds import SampleSet, to_device  # noqa: E402
from stdiff.engine import load_predictor, x_to_refl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--limit", type=int, default=160)
ap.add_argument("--eval-dir", default="runs/eval/test_final")
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--members", type=int, default=6)
args = ap.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cpu"
ds = SampleSet(args.split, train=False)
n = args.limit
ds.ids = ds.ids[:n]
pred = load_predictor(ROOT / "runs/dif_v2_s2/best.pt", device)
gen = torch.Generator(device=device).manual_seed(2024)
P = {k: [] for k in ("lin", "reg", "samples", "tgt", "valid", "ctx0", "ctx0_valid")}
for k in range(0, n, 16):
    items = [ds.__getitem__(j, rng=None) for j in range(k, min(k + 16, n))]
    batch = to_device(torch.utils.data.default_collate(items), device)
    out, base_x = pred(batch, args.members, args.steps, gen)
    P["lin"].append(x_to_refl(batch["lin"]).cpu().numpy())
    P["reg"].append(x_to_refl(base_x).cpu().numpy())
    P["samples"].append(x_to_refl(out).cpu().numpy())
    P["tgt"].append(x_to_refl(batch["tgt"]).cpu().numpy())
    P["valid"].append(batch["tvalid"].cpu().numpy())
    P["ctx0"].append(x_to_refl(batch["ctx"][:, 0]).cpu().numpy())
    P["ctx0_valid"].append(batch["ctx_valid"][:, 0].cpu().numpy())
P = {k: np.concatenate(v) for k, v in P.items()}
np.savez_compressed(ROOT / f"experiments/results/A3_{args.split}{n}_preds.npz",
                    **{k: (v.astype(np.float16) if v.dtype == np.float32 else v) for k, v in P.items()})

# ---- independent metrics ------------------------------------------------------------------------------------------
d = read_csv(ROOT / args.eval_dir / "per_sample.csv")
V = P["valid"].astype(bool)
mean_ens = P["samples"].mean(1)
res = {"n": n, "nan_in_any_pred": bool(any(np.isnan(P[k]).any() for k in ("lin", "reg", "samples"))),
       "pred_range": [float(P["samples"].min()), float(P["samples"].max())],
       "frac_pred_at_clip_0_or_0.4": float(((P["samples"] <= 1e-6) | (P["samples"] >= 0.4 - 1e-6)).mean())}
meths = {"linear": P["lin"], "regression": P["reg"], "diffusion_single": P["samples"][:, 0], "diffusion_mean": mean_ens}
for m, arr in meths.items():
    err = np.abs(arr - P["tgt"])                       # (n,4,H,W)
    mae_i = np.array([err[i][:, V[i]].mean() for i in range(n)])
    se = (arr - P["tgt"]) ** 2
    mse_i = np.array([se[i][:, V[i]].mean() for i in range(n)])
    csv_mae = d[f"{m}__mae"][:n]
    res[m] = {"mae_recomputed": float(mae_i.mean()), "mae_csv_same_samples": float(csv_mae.mean()),
              "max_abs_per_sample_mae_diff_vs_csv": float(np.abs(mae_i - csv_mae).max()),
              "rmse_pooled": float(np.sqrt(mse_i.mean())), "rmse_csv": float(np.sqrt((d[f"{m}__rmse"][:n] ** 2).mean())),
              "mae_pixel_pooled": float(sum(err[i][:, V[i]].sum() for i in range(n)) / (4 * V.sum()))}
# ensemble mean really is the mean of the 6 members and differs from member 0
res["ensemble_mean_equals_mean_of_members"] = bool(np.allclose(mean_ens, P["samples"].mean(1)))
res["mean_abs_diff_member0_vs_ens_mean"] = float(np.abs(P["samples"][:, 0] - mean_ens).mean())
res["mean_abs_diff_members_vs_regression"] = float(np.abs(P["samples"] - P["reg"][:, None]).mean())
res["mean_abs_regression_minus_linear_valid"] = float(np.mean([np.abs(P["reg"][i] - P["lin"][i])[:, V[i]].mean() for i in range(n)]))
res["mean_abs_diffmean_minus_linear_valid"] = float(np.mean([np.abs(mean_ens[i] - P["lin"][i])[:, V[i]].mean() for i in range(n)]))
(ROOT / f"experiments/results/A3_{args.split}{n}_repro.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=1))
