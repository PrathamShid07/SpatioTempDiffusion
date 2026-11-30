"""Evaluation under the registered protocol (docs/evaluation_protocol.md).

All methods are scored on the SAME samples, in reflectance units, over the SAME valid-pixel support
(the target's clear_eroded pixels).  Writes per-sample metrics (CSV) and a summary JSON.

  python -m stdiff.evaluate --split validation --baselines-only          # pipeline sanity / baseline reproduction
  python -m stdiff.evaluate --split test --diffusion runs/X/best.pt --regression runs/Y/best.pt --members 6
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity

from stdiff.diffusion import Diffusion
from stdiff.ds import SampleSet, to_device
from stdiff.engine import RMAX, reconstruct, x_to_refl
from stdiff.model import SpatioTempDenoiser

BANDS = ["B02", "B03", "B04", "B08"]


def load_model(path: Path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = SpatioTempDenoiser(base=cfg["base"], diffusion=cfg["mode"] == "diffusion").to(device)
    model.load_state_dict(ck["ema"])
    model.eval()
    return model, cfg, ck


def per_sample_metrics(pred_r: np.ndarray, tgt_r: np.ndarray, valid: np.ndarray) -> dict:
    """pred_r,tgt_r (4,H,W) reflectance; valid (H,W) bool. SSIM: invalid pixels are copied from the target so
    they contribute no error (SSIM windows need a full image)."""
    v = valid
    d = (pred_r - tgt_r)[:, v]
    mse = float((d ** 2).mean())
    out = {"mae": float(np.abs(d).mean()), "rmse": float(np.sqrt(mse)),
           "psnr": float(10 * np.log10(RMAX ** 2 / max(mse, 1e-12)))}
    for b, n in enumerate(BANDS):
        out[f"mae_{n}"] = float(np.abs(d[b]).mean())
    p = np.where(v[None], pred_r, tgt_r)
    out["ssim"] = float(np.mean([structural_similarity(tgt_r[b], p[b], data_range=RMAX) for b in range(4)]))
    return out


def crps_ensemble(samples: np.ndarray, tgt: np.ndarray, valid: np.ndarray) -> float:
    """samples (S,4,H,W), tgt (4,H,W): mean CRPS over valid pixels and bands (energy-form estimator)."""
    s = samples[:, :, valid]; y = tgt[:, valid]
    S = s.shape[0]
    t1 = np.abs(s - y[None]).mean(0)
    t2 = np.abs(s[:, None] - s[None]).sum((0, 1)) / (2 * S * (S - 1)) if S > 1 else 0.0
    return float((t1 - t2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", "test", "train"])
    ap.add_argument("--diffusion", type=Path)
    ap.add_argument("--regression", type=Path)
    ap.add_argument("--members", type=int, default=6)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="debug only: first N samples")
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new --out")
    args.out.mkdir(parents=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ds = SampleSet(args.split, train=False)
    n = len(ds) if args.limit is None else min(args.limit, len(ds))
    ds.ids = ds.ids[:n]
    from stdiff.engine import load_predictor
    pred_d = load_predictor(args.diffusion, device) if (args.diffusion and not args.baselines_only) else None
    pred_r = load_predictor(args.regression, device) if (args.regression and not args.baselines_only) else None
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rows = []
    t_inf = {"diffusion_total": 0.0, "regression_only": 0.0, "regression_batches_timed": 0}
    t0 = time.time()
    sync = (lambda: torch.mps.synchronize()) if device == "mps" else (lambda: None)
    for k in range(0, n, args.bs):
        items = [ds.__getitem__(j, rng=None) for j in range(k, min(k + args.bs, n))]
        batch = to_device(torch.utils.data.default_collate(items), device)
        B = batch["lin"].shape[0]
        tgt_r = x_to_refl(batch["tgt"]).cpu().numpy()
        lin_r = x_to_refl(batch["lin"]).cpu().numpy()
        valid = batch["tvalid"].cpu().numpy().astype(bool)
        pers_x = torch.where(batch["ctx_valid"][:, 0:1], batch["ctx"][:, 0], batch["lin"])
        preds: dict[str, np.ndarray] = {"linear": lin_r, "persistence": x_to_refl(pers_x).cpu().numpy()}
        extras: dict[int, dict] = {i: {} for i in range(B)}
        reg_x = None
        if pred_r is not None:
            sync(); ts = time.time()
            reg_x = pred_r(batch, 1)[0][:, 0]
            sync(); t_inf["regression_only"] += time.time() - ts; t_inf["regression_batches_timed"] += 1
        if pred_d is not None:
            S = args.members
            sync(); ts = time.time()
            out, base_x = pred_d(batch, S, args.steps, gen)
            sync(); t_inf["diffusion_total"] += time.time() - ts
            if reg_x is None and pred_d.base is not None:
                reg_x = base_x
            samp = x_to_refl(out).cpu().numpy()  # (B,S,4,H,W)
            preds["diffusion_single"] = samp[:, 0]
            preds["diffusion_mean"] = samp.mean(1)
            for i in range(B):
                sd = samp[i].std(0, ddof=1)
                lo, hi = samp[i].mean(0) - 1.645 * sd, samp[i].mean(0) + 1.645 * sd
                inside = ((tgt_r[i] >= lo) & (tgt_r[i] <= hi))[:, valid[i]].mean()
                extras[i] = {"crps": crps_ensemble(samp[i], tgt_r[i], valid[i]), "cov90": float(inside),
                             "spread": float(sd[:, valid[i]].mean())}
        if reg_x is not None:
            preds["regression"] = x_to_refl(reg_x).cpu().numpy()
        for i in range(B):
            j = ds.ids[k + i]
            r = ds.rows[j]
            a = ds.arc.areas[r["area_id"]]
            dt = np.array(r["context_indices"])
            gap = float(np.abs(a["days"][dt] - a["days"][r["target_index"]]).min())
            base = {"sample_id": r["sample_id"], "area": r["area_id"], "target_time": r["target_time"],
                    "month": int(r["target_time"][5:7]), "nearest_ctx_gap_days": round(gap, 2),
                    "valid_frac": float(valid[i].mean()), **{f"x_{kk}": vv for kk, vv in extras[i].items()}}
            for name, arr in preds.items():
                for kk, vv in per_sample_metrics(arr[i], tgt_r[i], valid[i]).items():
                    base[f"{name}__{kk}"] = vv
            rows.append(base)
        if (k // args.bs) % 10 == 0:
            print(f"{k + B}/{n}  {time.time() - t0:.0f}s", flush=True)
    keys = list(rows[0].keys())
    with open(args.out / "per_sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    meta = {"split": args.split, "n": n, "members": args.members, "ddim_steps": args.steps, "seed": args.seed,
            "device": device, "inference_seconds": t_inf, "wall_seconds": time.time() - t0,
            "checkpoints": {n_: p_.ckpt for n_, p_ in (("diffusion", pred_d), ("regression", pred_r)) if p_ is not None},
            "psnr_peak_reflectance": RMAX}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("done", json.dumps({k: round(v, 4) for k, v in {m: np.mean([r[f'{m}__mae'] for r in rows]) for m in ['linear', 'persistence']}.items()}))


if __name__ == "__main__":
    main()
