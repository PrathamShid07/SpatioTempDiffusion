"""U1 (dev sites): split-conformal-style 90 % intervals for the LOO-gate prediction, calibrated leave-one-site-out.
Scales compared:  U0 constant; U1 proportional to the patch-level LOO error E_w (known without the target); U2 proportional to the
candidate spread at the pixel; U3 = U1 x U2 blend  (half-width = q * (E_w + spread)/2).  q is the 90 % quantile of |residual|/scale on the five
calibration sites and is applied to the held-out sixth.  Coverage and mean width reported per held-out site (and conditional on gap).
Saves a subsample of pixels per sample: experiments/results/U1_pixels.npz"""
import sys, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import s2lib
from c5_loo_gate_run import PARAMS, eval_scale, window
from stdiff.data import Archive, read_jsonl
from temporal import loo_gate
MAN = ROOT / "data" / "planetary_computer" / "manifests"
NPIX = 300


def work(job):
    split, aid, y0, x0, ids = job
    arc = Archive(); rows = read_jsonl(MAN / f"{split}.jsonl")
    tg = np.load(ROOT / "data/ml_cache" / f"{split}_target.npy", mmap_mode="r")
    a = arc.areas[aid]; days = a["days"]
    opt, msk = arc._patch_arrays(aid, y0, x0); opt = np.asarray(opt); msk = np.asarray(msk)
    valid_all = s2lib.mask_bit(msk, "clear_eroded") & (opt != 0).all(1)
    rng = np.random.default_rng(1)
    out = []
    for i in ids:
        r = rows[i]
        refl, v, d, gap = window(arc, aid, y0, x0, r, valid_all, opt, days)
        pred, w, cnt, E, spread = loo_gate(refl, v, d, **PARAMS, return_diag=True)
        if E is None: continue
        names = list(w.keys()); Ew = float(sum(w[n] * E[k] for k, n in enumerate(names)))
        tv = s2lib.mask_bit(msk[r["target_index"]], "clear_eroded")
        tgt = eval_scale(tg[i].astype(np.float32)); p = eval_scale(pred)
        yy, xx = np.nonzero(tv)
        sel = rng.choice(len(yy), min(NPIX, len(yy)), replace=False)
        res = np.abs(p - tgt)[:, yy[sel], xx[sel]]                        # (4,n)
        out.append(dict(area=aid, date=r["target_time"][:10], gap=gap, Ew=Ew, res=res.astype(np.float32), sp=spread[yy[sel], xx[sel]].astype(np.float32)))
    return out


if __name__ == "__main__":
    stride = 8
    jobs = []
    for split in ("train", "validation"):
        rows = read_jsonl(MAN / f"{split}.jsonl"); by = defaultdict(list)
        for i, r in enumerate(rows):
            if i % stride == 0: by[(r["area_id"], r["y0"], r["x0"])].append(i)
        jobs += [(split, k[0], k[1], k[2], v) for k, v in by.items()]
    recs = []
    with Pool(3) as p:
        for o in p.imap_unordered(work, jobs): recs += o
    area = np.concatenate([[r["area"]] * r["res"].shape[1] for r in recs]); gap = np.concatenate([[r["gap"]] * r["res"].shape[1] for r in recs])
    Ew = np.concatenate([[r["Ew"]] * r["res"].shape[1] for r in recs]); sp = np.concatenate([r["sp"] for r in recs]); res = np.concatenate([r["res"] for r in recs], 1)  # (4,N)
    np.savez_compressed(RES / "U1_pixels.npz", area=area, gap=gap, Ew=Ew, sp=sp, res=res)
    rows_out = []
    scales = {"U0_const": np.ones_like(Ew), "U1_Ew": Ew, "U2_spread": np.maximum(sp, 1e-4), "U3_blend": 0.5 * (Ew + sp)}
    for name, sc in scales.items():
        for held in sorted(set(area)):
            cal = area != held
            q = np.quantile((res[:, cal] / sc[cal]).ravel(), 0.90)
            m = area == held
            hw = q * sc[m]
            cov = (res[:, m] <= hw).mean(); width = 2 * hw.mean()
            # conditional coverage by gap
            g5 = m & (gap > 3.5)
            cov5 = (res[:, g5] <= q * sc[g5]).mean() if g5.any() else np.nan
            rows_out.append(dict(scale=name, held_out=held, q=q, coverage=cov, mean_width=width, coverage_gap_gt3=cov5))
    out = pd.DataFrame(rows_out)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    print(out.groupby("scale")[["coverage", "mean_width", "coverage_gap_gt3"]].mean().round(4))
    out.to_csv(RES / "U1_gate_uncertainty_dev.csv", index=False)
