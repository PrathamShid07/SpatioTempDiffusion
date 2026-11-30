"""Evaluate the REGISTERED (unchanged) checkpoints on another split/root under the registered metric code and masks.

  python experiments/scripts/f1_eval_registered_models.py --root data/planetary_computer_confirm --split test --regression-all \
         --diffusion-stride 9 --out confirm_registered_models

  * regression (runs/reg_v2_s1b/best.pt): every sample
  * diffusion  (runs/dif_v2_s2/best.pt): every `--diffusion-stride`-th sample, 6 members, 25 DDIM steps, seed 2024 (cost: ~1.2 s/sample)
  * linear / persistence for every sample.  Output: experiments/results/<out>/per_sample.csv (columns as in runs/eval/test_final).
No gradient steps, no thresholds, no retuning: this is inference only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
import stdiff.data as D  # noqa: E402
import stdiff.ds as DS  # noqa: E402
from stdiff.engine import load_predictor  # noqa: E402
from stdiff.evaluate import crps_ensemble, per_sample_metrics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=ROOT / "data" / "planetary_computer")
ap.add_argument("--cache", type=Path, default=None)
ap.add_argument("--split", default="test")
ap.add_argument("--diffusion-stride", type=int, default=0, help="0 = skip diffusion")
ap.add_argument("--members", type=int, default=6)
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--sample-stride", type=int, default=1, help="evaluate every k-th manifest sample (smoke tests only)")
args = ap.parse_args()
root = args.root if args.root.is_absolute() else ROOT / args.root
cache = args.cache or (ROOT / "data" / "ml_cache" if root == ROOT / "data" / "planetary_computer" else root.parent / (root.name + "_ml_cache"))
out_dir = RES / args.out
if out_dir.exists():
    raise SystemExit(f"{out_dir} exists")
out_dir.mkdir(parents=True)
DS.ROOT = root                      # SampleSet reads manifests from the module-level ROOT
ds = DS.SampleSet(args.split, train=False, arc=D.Archive(root), cache=cache)
n = len(ds)
reg = load_predictor(ROOT / "runs/reg_v2_s1b/best.pt", DEVICE)
dif = load_predictor(ROOT / "runs/dif_v2_s2/best.pt", DEVICE) if args.diffusion_stride else None
gen = torch.Generator(device=DEVICE).manual_seed(2024)
rows, t0 = [], time.time()
all_ids = list(range(0, n, args.sample_stride))
dif_ids = set(all_ids[::args.diffusion_stride]) if args.diffusion_stride else set()
for k in range(0, len(all_ids), args.bs):
    ids = all_ids[k:k + args.bs]
    batch = to_device(torch.utils.data.default_collate([ds.__getitem__(j, rng=None) for j in ids]), DEVICE)
    tgt = x_to_refl(batch["tgt"]).cpu().numpy(); lin = x_to_refl(batch["lin"]).cpu().numpy(); valid = batch["tvalid"].cpu().numpy().astype(bool)
    pers = x_to_refl(torch.where(batch["ctx_valid"][:, 0:1], batch["ctx"][:, 0], batch["lin"])).cpu().numpy()
    regp = x_to_refl(reg(batch, 1)[0][:, 0]).cpu().numpy()
    sel = [i for i, j in enumerate(ids) if j in dif_ids]
    samp = None
    if dif is not None and sel:
        sub = {kk: (vv[sel] if not isinstance(vv, dict) else {a: c[sel] for a, c in vv.items()}) for kk, vv in batch.items()}
        out, _ = dif(sub, args.members, args.steps, gen)
        samp = x_to_refl(out).cpu().numpy()
    for i, j in enumerate(ids):
        r = ds.rows[j]; a = ds.arc.areas[r["area_id"]]
        gap = float(np.abs(a["days"][np.array(r["context_indices"])] - a["days"][r["target_index"]]).min())
        row = {"sample_id": r["sample_id"], "area": r["area_id"], "target_time": r["target_time"], "month": int(r["target_time"][5:7]),
               "nearest_ctx_gap_days": round(gap, 2), "valid_frac": float(valid[i].mean())}
        preds = {"linear": lin[i], "persistence": pers[i], "regression": regp[i]}
        if samp is not None and i in sel:
            s = samp[sel.index(i)]
            preds["diffusion_single"] = s[0]; preds["diffusion_mean"] = s.mean(0)
            sd = s.std(0, ddof=1); lo, hi = s.mean(0) - 1.645 * sd, s.mean(0) + 1.645 * sd
            row.update({"x_crps": crps_ensemble(s, tgt[i], valid[i]), "x_cov90": float(((tgt[i] >= lo) & (tgt[i] <= hi))[:, valid[i]].mean()),
                        "x_spread": float(sd[:, valid[i]].mean())})
        for name, arr in preds.items():
            for kk, vv in per_sample_metrics(arr, tgt[i], valid[i]).items():
                row[f"{name}__{kk}"] = vv
        rows.append(row)
    if (k // args.bs) % 20 == 0:
        print(f"{k + len(ids)}/{len(all_ids)} {time.time() - t0:.0f}s", flush=True)
keys = []
for r in rows:
    for kk in r:
        if kk not in keys: keys.append(kk)
with open(out_dir / "per_sample.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys, restval=""); w.writeheader(); w.writerows(rows)
(out_dir / "meta.json").write_text(json.dumps({"root": str(root), "split": args.split, "n": len(rows), "sample_stride": args.sample_stride, "diffusion_stride": args.diffusion_stride, "members": args.members,
                                               "steps": args.steps, "seed": 2024, "wall_seconds": time.time() - t0,
                                               "checkpoints": {"regression": "runs/reg_v2_s1b/best.pt", "diffusion": "runs/dif_v2_s2/best.pt"}}, indent=2))
print("done", n)
