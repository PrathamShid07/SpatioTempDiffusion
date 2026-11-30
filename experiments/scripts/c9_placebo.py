"""C9 (dev sites): placebo checks for the LOO-gate. If the gain came from leakage or from a metric artefact it would survive destroying the temporal structure.
 placebo_perm  : the frame-time offsets d are randomly permuted among the window frames (real pixels, wrong times)
 placebo_shift : all frames keep their times but are replaced by the frames of a DIFFERENT patch of the same area/date set (spatially mismatched)
Both should be much worse than linear interpolation."""
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import s2lib
from c5_loo_gate_run import PARAMS, eval_scale, window
from stdiff.data import Archive, read_jsonl
from temporal import loo_gate, lin_est
MAN = ROOT / "data" / "planetary_computer" / "manifests"

def work(job):
    split, aid, y0, x0, ids = job
    arc = Archive(); rows = read_jsonl(MAN / f"{split}.jsonl"); a = arc.areas[aid]; days = a["days"]
    tg = np.load(ROOT / "data/ml_cache" / f"{split}_target.npy", mmap_mode="r"); ln = np.load(ROOT / "data/ml_cache" / f"{split}_linear.npy", mmap_mode="r")
    opt, msk = arc._patch_arrays(aid, y0, x0); opt = np.asarray(opt); msk = np.asarray(msk)
    valid_all = s2lib.mask_bit(msk, "clear_eroded") & (opt != 0).all(1)
    # a different patch of the same area (for the spatial placebo)
    oy, ox = (y0 + 128) % 640, (x0 + 256) % 640
    arc2 = arc._patch_arrays(aid, oy, ox); opt2 = np.asarray(arc2[0]); msk2 = np.asarray(arc2[1]); valid2 = s2lib.mask_bit(msk2, "clear_eroded") & (opt2 != 0).all(1)
    rng = np.random.default_rng(0); out = []
    for i in ids:
        r = rows[i]
        refl, v, d, _ = window(arc, aid, y0, x0, r, valid_all, opt, days)
        tv = s2lib.mask_bit(msk[r["target_index"]], "clear_eroded")
        tgt = eval_scale(tg[i].astype(np.float32)); lin = eval_scale(ln[i].astype(np.float32))
        p0 = eval_scale(loo_gate(refl, v, d, **PARAMS)[0])
        dperm = rng.permutation(d)
        o = np.argsort(np.abs(dperm)); p1 = eval_scale(loo_gate(refl[o], v[o], dperm[o], **PARAMS)[0])
        # spatial placebo: same times, pixels from another patch of the same area
        ctx = np.array(r["context_indices"]); tday = days[r["target_index"]]
        W = ctx[np.argsort(np.abs(days[ctx] - tday), kind="stable")[:24]]
        refl2 = np.clip(np.nan_to_num(s2lib.dn_to_reflectance(opt2[W])), 0, None).astype(np.float32); v2 = valid2[W].astype(np.float32)
        p2 = eval_scale(loo_gate(refl2, v2, (days[W] - tday).astype(np.float32), **PARAMS)[0])
        f = lambda p: float(np.abs(p - tgt)[:, tv].mean())
        out.append(dict(area=aid, lin=f(lin), gate=f(p0), placebo_perm=f(p1), placebo_spatial=f(p2)))
    return out

if __name__ == "__main__":
    jobs = []
    for split in ("train", "validation"):
        rows = read_jsonl(MAN / f"{split}.jsonl"); by = defaultdict(list)
        for i, r in enumerate(rows):
            if i % 24 == 0: by[(r["area_id"], r["y0"], r["x0"])].append(i)
        jobs += [(split, k[0], k[1], k[2], v) for k, v in by.items()]
    res = []
    with Pool(2) as p:
        for o in p.imap_unordered(work, jobs): res += o
    d = pd.DataFrame(res); g = d.groupby("area").mean(); g = g.div(g.lin, axis=0)
    print(g.round(3).to_string()); print("mean ratios:", g.mean().round(3).to_dict(), "n =", len(d)); d.to_csv(RES / "C9_placebo.csv", index=False)
