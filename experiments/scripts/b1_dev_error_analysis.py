"""Phase B1: exploratory error analysis of linear interpolation vs the existing regression model on TRAIN and VALIDATION
data only (never the test split).  Everything produced here is exploratory.

Outputs: experiments/results/B1_<split>_samples.csv (per-sample), B1_<split>_tables.json (stratified pixel tables).
Run: .venv-model/bin/python experiments/scripts/b1_dev_error_analysis.py --split validation [--ckpt runs/reg_v2_s1b/best.pt]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
from stdiff.engine import load_predictor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["train", "validation"])
ap.add_argument("--ckpt", default="runs/reg_v2_s1b/best.pt")
ap.add_argument("--tag", default="reg")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--stride", type=int, default=1, help="use every k-th sample")
args = ap.parse_args()
assert args.split != "test"

ds = SampleSet(args.split, train=False)
ids_all = np.arange(0, len(ds), args.stride)
pred = load_predictor(ROOT / args.ckpt, DEVICE)
f = load_feats(args.split)
cats = {"gap": len(GAP_LABELS), "bnd": len(BND_LABELS), "chg": len(CHG_LABELS), "kind": 4, "linerr": len(ERR_LABELS), "band": 4}
acc = Acc(["lin", args.tag], cats)
rows = []
dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, ids_all.tolist()), batch_size=args.bs, num_workers=0,
                                 )
k = 0
slopes = {}
for batch in dl:
    B = batch["lin"].shape[0]
    ids = ids_all[k:k + B]; k += B
    b = to_device(batch, DEVICE)
    with torch.no_grad():
        out, _ = pred(b, 1)
    reg = x_to_refl(out[:, 0]).cpu().numpy(); lin = x_to_refl(b["lin"]).cpu().numpy(); tgt = x_to_refl(b["tgt"]).cpu().numpy()
    valid = b["tvalid"].cpu().numpy().astype(bool)
    fe = batch_features(f, ids)
    e_lin = np.abs(lin - tgt); e_m = np.abs(reg - tgt)                      # (B,4,H,W)
    corr = reg - lin; resid = tgt - lin
    for i in range(B):
        r = ds.rows[int(ids[i])]; aid = r["area_id"]
        v = valid[i]
        sm = lambda e: float(e[:, v].mean())
        c, rs = corr[i][:, v], resid[i][:, v]
        pm = c.mean(1)                                                       # patch-mean (per band) part of correction
        ms = lambda x: float((x ** 2).mean())
        rows.append({"sample_id": r["sample_id"], "area": aid, "target_time": r["target_time"], "month": int(r["target_time"][5:7]),
                     "gap_min": float(fe["gapdays"][i][v].min()), "gap_median": float(np.median(fe["gapdays"][i][v])),
                     "valid_frac": float(v.mean()), "chg_mean": float(fe["chgval"][i][v].mean()),
                     "frac_kind0": float((fe["kind"][i][v] == 0).mean()),
                     "mae_lin": sm(e_lin[i]), "mae_m": sm(e_m[i]), "mse_lin": ms(resid[i][:, v]), "mse_m": ms((tgt[i] - reg[i])[:, v]),
                     "corr_abs": float(np.abs(c).mean()), "corr_patchmean_abs": float(np.abs(pm).mean()),
                     "corr_energy_patchmean_frac": float((pm ** 2).sum() * c.shape[1] / max((c ** 2).sum(), 1e-12)),
                     "dot_corr_resid": float((c * rs).sum()), "dot_corr_corr": float((c * c).sum()), "npx": int(c.size)})
        for cat, cid in (("gap", fe["gap"][i]), ("bnd", fe["bnd"][i]), ("chg", fe["chg"][i]), ("kind", fe["kind"][i]),
                         ("linerr", np.digitize(e_lin[i].mean(0), ERR_EDGES))):
            acc.add(aid, cat, cid, v, {"lin": e_lin[i].mean(0), args.tag: e_m[i].mean(0)},
                    extra={"abs_corr": np.abs(corr[i]).mean(0), "gain": (e_lin[i] - e_m[i]).mean(0)})
        for bnd in range(4):
            acc.add(aid, "band", np.full(v.shape, bnd, int), v, {"lin": e_lin[i, bnd], args.tag: e_m[i, bnd]})
    if k % 640 < args.bs:
        print(f"{k}/{len(ids_all)}", flush=True)

with open(RES / f"B1_{args.split}_{args.tag}_samples.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
tabs = {"gap": acc.table("gap", GAP_LABELS), "bnd": acc.table("bnd", BND_LABELS), "chg": acc.table("chg", CHG_LABELS),
        "kind": acc.table("kind", KIND_LABELS), "linerr": acc.table("linerr", ERR_LABELS),
        "band": acc.table("band", ["B02", "B03", "B04", "B08"])}
json.dump(tabs, open(RES / f"B1_{args.split}_{args.tag}_tables.json", "w"), indent=1)
print("done", len(rows))
