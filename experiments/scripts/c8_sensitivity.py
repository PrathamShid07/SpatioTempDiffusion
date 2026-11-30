"""C8 (dev only, exploratory): one-at-a-time sensitivity of the frozen LOO-gate configuration. NOT used to re-tune the final method;
it documents how fragile the result is to window size, number of LOO frames, softmin temperature, scoring loss and candidate set."""
import sys, time, json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import s2lib
from c5_loo_gate_run import eval_scale
from stdiff.data import Archive, read_jsonl
from temporal import loo_gate, CANDIDATES

BASE = dict(n_loo=8, tau=0.05, sub=2, min_px=500, loss="l1", nwin=24)
CONFIGS = {"frozen": {}, "tau0.02": dict(tau=0.02), "tau0.15": dict(tau=0.15), "tau0.4": dict(tau=0.4), "nwin12": dict(nwin=12), "nwin36": dict(nwin=36),
           "loo4": dict(n_loo=4), "loo12": dict(n_loo=12), "loss_l2": dict(loss="l2"), "sub1": dict(sub=1),
           "no_med": dict(names=["lin", "nw10", "nw20", "nw40"]), "no_nw": dict(names=["lin", "med3", "med5", "med9"]), "no_lin": dict(names=["nw10", "nw20", "nw40", "med3", "med5", "med9"])}
MAN = ROOT / "data" / "planetary_computer" / "manifests"


def work(job):
    split, aid, y0, x0, ids = job
    arc = Archive(); rows = read_jsonl(MAN / f"{split}.jsonl")
    tg = np.load(ROOT / "data/ml_cache" / f"{split}_target.npy", mmap_mode="r"); ln = np.load(ROOT / "data/ml_cache" / f"{split}_linear.npy", mmap_mode="r")
    a = arc.areas[aid]; days = a["days"]
    opt, msk = arc._patch_arrays(aid, y0, x0); opt = np.asarray(opt); msk = np.asarray(msk)
    valid_all = s2lib.mask_bit(msk, "clear_eroded") & (opt != 0).all(1)
    out = []
    for i in ids:
        r = rows[i]; ctx = np.array(r["context_indices"]); tday = days[r["target_index"]]
        dt = days[ctx] - tday; frac = valid_all[ctx].mean((1, 2))
        order = [o for o in np.argsort(np.abs(dt), kind="stable") if frac[o] >= 0.05]
        tv = s2lib.mask_bit(msk[r["target_index"]], "clear_eroded")
        tgt = eval_scale(tg[i].astype(np.float32)); lin = eval_scale(ln[i].astype(np.float32))
        row = {"area": aid, "date": r["target_time"][:10], "mae_lin": float(np.abs(lin - tgt)[:, tv].mean()), "mse_lin": float(((lin - tgt) ** 2)[:, tv].mean())}
        for name, kw in CONFIGS.items():
            c = {**BASE, **kw}
            W = ctx[order[:c["nwin"]]]
            d = (days[W] - tday).astype(np.float32)
            refl = np.clip(np.nan_to_num(s2lib.dn_to_reflectance(opt[W])), 0, None).astype(np.float32); v = valid_all[W].astype(np.float32)
            kws = {k: c[k] for k in ("n_loo", "tau", "sub", "min_px", "loss")}
            if "names" in c: kws["names"] = c["names"]
            pred = loo_gate(refl, v, d, **kws)[0]
            p = eval_scale(pred)
            row[f"mae_{name}"] = float(np.abs(p - tgt)[:, tv].mean()); row[f"mse_{name}"] = float(((p - tgt) ** 2)[:, tv].mean())
        out.append(row)
    return out


if __name__ == "__main__":
    stride = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    jobs = []
    for split in ("train", "validation"):
        rows = read_jsonl(MAN / f"{split}.jsonl"); by = defaultdict(list)
        for i, r in enumerate(rows):
            if i % stride == 0: by[(r["area_id"], r["y0"], r["x0"])].append(i)
        jobs += [(split, k[0], k[1], k[2], v) for k, v in by.items()]
    res, t0 = [], time.time()
    with Pool(3) as p:
        for o in p.imap_unordered(work, jobs):
            res += o
    d = pd.DataFrame(res); d.to_csv(RES / "C8_sensitivity.csv", index=False)
    g = d.groupby("area")[[f"mae_{n}" for n in CONFIGS]].mean().div(d.groupby("area")["mae_lin"].mean(), axis=0)
    pd.set_option("display.width", 250)
    print(g.round(3).to_string()); print("mean MAE ratio:", g.mean().round(4).to_dict())
    r2 = {n: float(np.sqrt(d[f"mse_{n}"].mean() / d["mse_lin"].mean())) for n in CONFIGS}
    print("pooled RMSE ratio:", {k: round(v, 3) for k, v in r2.items()}); print(f"{time.time() - t0:.0f}s, n={len(d)}")
