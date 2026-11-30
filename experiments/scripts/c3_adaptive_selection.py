"""C3 (dev sites only): self-supervised ("leave-one-frame-out") selection among classical temporal estimators.

For every sample: the nearest NWIN context frames form the window. Each candidate estimator is scored by how well it predicts the
M temporally nearest context frames from the *other* frames (known data only: no target pixel is used); the candidate (or softmin
mixture) with the smallest leave-one-frame-out error is applied to the target time.  Targets are used only to score the result.

Run: .venv-model/bin/python experiments/scripts/c3_adaptive_selection.py --stride 4 --procs 5
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
import s2lib  # noqa: E402
from stdiff.data import Archive, PATCH, read_jsonl, ROOT as DROOT  # noqa: E402
from temporal import CANDIDATES, suite  # noqa: E402

NWIN, M = 24, 8
TAUS = [0.0, 0.05, 0.15]          # softmin temperature relative to the best LOO error (0 = hard argmin)


def work(job):
    split, aid, y0, x0, ids = job
    arc = Archive()
    rows_all = read_jsonl(DROOT / "manifests" / f"{split}.jsonl")
    tg = np.load(ROOT / "data/ml_cache" / f"{split}_target.npy", mmap_mode="r")
    a = arc.areas[aid]; days = a["days"]
    opt, msk = arc._patch_arrays(aid, y0, x0)
    opt = np.asarray(opt); msk = np.asarray(msk)
    valid_all = (s2lib.mask_bit(msk, "clear_eroded") & (opt != 0).all(1))
    out = []
    for i in ids:
        r = rows_all[i]
        ctx = np.array(r["context_indices"]); tday = days[r["target_index"]]
        dt = days[ctx] - tday
        order = np.argsort(np.abs(dt), kind="stable")
        # require usable frames: keep frames with >= 5 % valid pixels
        frac = valid_all[ctx].mean((1, 2))
        order = [o for o in order if frac[o] >= 0.05][:NWIN]
        W = ctx[order]
        d = (days[W] - tday).astype(np.float32)
        refl = np.clip(np.nan_to_num(s2lib.dn_to_reflectance(opt[W])), 0, None).astype(np.float32)
        v = valid_all[W].astype(np.float32)
        tv = s2lib.mask_bit(msk[r["target_index"]], "clear_eroded")
        tgt = np.clip(tg[i].astype(np.float32), 0, .4)
        est = suite(refl, v, d)
        # leave-one-frame-out scores on the M nearest frames
        loo = {c: [] for c in CANDIDATES}; wts = []
        for m in range(min(M, len(W))):
            vm = v.copy(); vm[m] = 0
            if vm.sum() == 0:
                continue
            sm = suite(refl, vm, d - d[m])
            fm = v[m] > 0
            if fm.sum() < 500:
                continue
            for c in CANDIDATES:
                loo[c].append(float(np.abs(np.clip(sm[c][0], 0, .4) - np.clip(refl[m], 0, .4))[:, fm].mean()))
            wts.append(1.0)
        row = {"split": split, "area": aid, "date": r["target_time"][:10], "idx": i, "gap": float(np.abs(dt).min()), "n_loo": len(wts)}
        E = np.array([np.mean(loo[c]) if wts else np.nan for c in CANDIDATES])
        for c in CANDIDATES:
            e = np.clip(est[c][0], 0, .4)
            row[f"mae_{c}"] = float(np.abs(e - tgt)[:, tv].mean()); row[f"mse_{c}"] = float(((e - tgt) ** 2)[:, tv].mean())
        for c, e_ in zip(CANDIDATES, E):
            row[f"loo_{c}"] = float(e_)
        if wts:
            best = int(np.nanargmin(E))
            for tau in TAUS:
                if tau == 0:
                    wgt = np.zeros(len(CANDIDATES)); wgt[best] = 1
                else:
                    wgt = np.exp(-(E - E.min()) / (tau * E.min())); wgt /= wgt.sum()
                mix = sum(w_ * np.clip(est[c][0], 0, .4) for w_, c in zip(wgt, CANDIDATES) if w_ > 1e-6)
                row[f"mae_rule_tau{tau}"] = float(np.abs(mix - tgt)[:, tv].mean())
                row[f"mse_rule_tau{tau}"] = float(((mix - tgt) ** 2)[:, tv].mean())
            row["rule_argmin"] = CANDIDATES[best]
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    ap.add_argument("--out", default="C3_adaptive_samples.csv")
    args = ap.parse_args()
    assert "test" not in args.splits
    jobs = []
    for split in args.splits:
        rows = read_jsonl(DROOT / "manifests" / f"{split}.jsonl")
        by = defaultdict(list)
        for i, r in enumerate(rows):
            if i % args.stride == 0:
                by[(r["area_id"], r["y0"], r["x0"])].append(i)
        jobs += [(split, k[0], k[1], k[2], ids) for k, ids in by.items()]
    t0 = time.time(); res = []
    with Pool(args.procs) as p:
        for n, out in enumerate(p.imap_unordered(work, jobs), 1):
            res += out
            if n % 10 == 0:
                print(f"{n}/{len(jobs)} patches {len(res)} samples {time.time() - t0:.0f}s", flush=True)
    d = pd.DataFrame(res)
    d.to_csv(RES / args.out, index=False)
    cols = [c for c in d.columns if c.startswith("mae_")]
    g = d.groupby("area")[cols].mean()
    r = g.div(g["mae_lin"], axis=0)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(r.round(3).to_string()); print("mean ratio over sites:", r.mean().round(4).to_dict())


if __name__ == "__main__":
    main()
