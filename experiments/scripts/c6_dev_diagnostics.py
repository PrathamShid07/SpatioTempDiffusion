"""C6 (dev sites only, exploratory): does the LOO-gated estimator behave like a physically sensible product?
spectral fidelity (per-band, NDVI, spectral angle), spatial detail (gradient energy), stratified errors (gap / change / boundary distance),
and how much it modifies pixels where linear interpolation is expected to be fine."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
import s2lib  # noqa: E402
from c5_loo_gate_run import PARAMS, eval_scale, window  # noqa: E402
from stdiff.data import Archive, read_jsonl  # noqa: E402
from temporal import loo_gate  # noqa: E402


def ndvi(x):
    return (x[3] - x[2]) / np.maximum(x[3] + x[2], 1e-4)


def sam(a, b):
    num = (a * b).sum(0); den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    return np.arccos(np.clip(num / np.maximum(den, 1e-9), -1, 1))


def grad_energy(x):
    gy, gx = np.gradient(x, axis=(1, 2))
    return np.sqrt(gx ** 2 + gy ** 2).mean()


def work(job):
    split, aid, y0, x0, ids = job
    arc = Archive()
    rows_all = read_jsonl(DROOT_MAN / f"{split}.jsonl")
    tg = np.load(ROOT / "data/ml_cache" / f"{split}_target.npy", mmap_mode="r"); ln = np.load(ROOT / "data/ml_cache" / f"{split}_linear.npy", mmap_mode="r")
    f = load_feats(split)
    a = arc.areas[aid]; days = a["days"]
    opt, msk = arc._patch_arrays(aid, y0, x0)
    opt = np.asarray(opt); msk = np.asarray(msk)
    valid_all = s2lib.mask_bit(msk, "clear_eroded") & (opt != 0).all(1)
    acc = {c: {} for c in ("gap", "bnd", "chg")}
    recs = []
    for i in ids:
        r = rows_all[i]
        refl, v, d, gap = window(arc, aid, y0, x0, r, valid_all, opt, days)
        pred, w, cnt = loo_gate(refl, v, d, **PARAMS)
        tv = s2lib.mask_bit(msk[r["target_index"]], "clear_eroded")
        tgt = eval_scale(tg[i].astype(np.float32)); lin = eval_scale(ln[i].astype(np.float32)); p = eval_scale(pred)
        fe = batch_features(f, [i])
        el, ep = np.abs(lin - tgt).mean(0), np.abs(p - tgt).mean(0)
        for cat, cid, n in (("gap", fe["gap"][0], len(GAP_LABELS)), ("bnd", fe["bnd"][0], len(BND_LABELS)), ("chg", fe["chg"][0], len(CHG_LABELS))):
            s = acc[cat].setdefault(0, np.zeros((n, 5)))
            c = cid[tv]
            for j, arr in enumerate((np.ones_like(el), el, ep, np.abs(p - lin).mean(0), (el - ep))):
                s[:, j] += np.bincount(c, weights=arr[tv], minlength=n)
        recs.append({"area": aid, "bandmae_lin": np.abs(lin - tgt)[:, tv].mean(1).tolist(), "bandmae_gate": np.abs(p - tgt)[:, tv].mean(1).tolist(),
                     "ndvi_mae_lin": float(np.abs(ndvi(lin) - ndvi(tgt))[tv].mean()), "ndvi_mae_gate": float(np.abs(ndvi(p) - ndvi(tgt))[tv].mean()),
                     "sam_lin": float(sam(lin, tgt)[tv].mean()), "sam_gate": float(sam(p, tgt)[tv].mean()),
                     "grad_tgt": float(grad_energy(tgt)), "grad_lin": float(grad_energy(lin)), "grad_gate": float(grad_energy(p)),
                     "mean_signed_err_lin": (lin - tgt)[:, tv].mean(1).tolist(), "mean_signed_err_gate": (p - tgt)[:, tv].mean(1).tolist()})
    return acc, recs


DROOT_MAN = ROOT / "data" / "planetary_computer" / "manifests"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=8)
    args = ap.parse_args()
    jobs = []
    for split in ("train", "validation"):
        rows = read_jsonl(DROOT_MAN / f"{split}.jsonl")
        by = defaultdict(list)
        for i, r in enumerate(rows):
            if i % args.stride == 0:
                by[(r["area_id"], r["y0"], r["x0"])].append(i)
        jobs += [(split, k[0], k[1], k[2], ids) for k, ids in by.items()]
    tabs = {c: 0 for c in ("gap", "bnd", "chg")}; recs = []
    with Pool(4) as p:
        for acc, rc in p.imap_unordered(work, jobs):
            for c in tabs:
                tabs[c] = tabs[c] + acc[c][0]
            recs += rc
    labels = {"gap": GAP_LABELS, "bnd": BND_LABELS, "chg": CHG_LABELS}
    out = {}
    for c, t in tabs.items():
        df = pd.DataFrame(t, columns=["n", "lin_mae", "gate_mae", "abs_modification", "gain"], index=labels[c][:len(t)])
        df[["lin_mae", "gate_mae", "abs_modification", "gain"]] = df[["lin_mae", "gate_mae", "abs_modification", "gain"]].div(df.n, axis=0)
        df["ratio"] = df.gate_mae / df.lin_mae
        out[c] = df
        print(f"--- by {c} (pooled dev pixels, stride {args.stride})"); print(df.round(4).to_string())
    r = pd.DataFrame(recs)
    bl = np.array(r.bandmae_lin.tolist()).mean(0); bg = np.array(r.bandmae_gate.tolist()).mean(0)
    print("\nper-band MAE lin", bl.round(5), "gate", bg.round(5), "ratio", (bg / bl).round(3))
    print("NDVI MAE lin %.4f gate %.4f ratio %.3f" % (r.ndvi_mae_lin.mean(), r.ndvi_mae_gate.mean(), r.ndvi_mae_gate.mean() / r.ndvi_mae_lin.mean()))
    print("SAM (rad) lin %.4f gate %.4f ratio %.3f" % (r.sam_lin.mean(), r.sam_gate.mean(), r.sam_gate.mean() / r.sam_lin.mean()))
    print("spatial gradient energy: target %.5f linear %.5f gate %.5f  (gate/target %.3f, lin/target %.3f)" % (
        r.grad_tgt.mean(), r.grad_lin.mean(), r.grad_gate.mean(), r.grad_gate.mean() / r.grad_tgt.mean(), r.grad_lin.mean() / r.grad_tgt.mean()))
    sl = np.array(r.mean_signed_err_lin.tolist()); sg = np.array(r.mean_signed_err_gate.tolist())
    print("mean signed error (pred-target, patch-level) |.| lin %.5f gate %.5f; std lin %.5f gate %.5f" % (np.abs(sl).mean(), np.abs(sg).mean(), sl.std(), sg.std()))
    json.dump({c: out[c].round(6).to_dict() for c in out}, open(RES / "C6_dev_diagnostics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
