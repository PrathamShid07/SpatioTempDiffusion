"""C1 (exploratory, dev sites only): classical per-pixel temporal estimators vs linear interpolation. No training, no test data.

Estimators (all use only valid [clear_eroded] context pixels from the manifest context, per pixel):
  lin        project baseline (before/after linear interpolation)
  nw_h       Nadaraya-Watson (local-constant) Gaussian kernel in time, bandwidth h days
  ll_h       local-linear (LOESS degree 1) Gaussian kernel, bandwidth h days  (falls back to nw where ill-conditioned)
  med_N      median of the N temporally nearest valid observations (N = 3, 5)
  bl_mean    equal-weight mean of the nearest valid observation before and after
All scored in the evaluation scale (reflectance clipped to [0, 0.4]) on the target's valid pixels.

Run: .venv-model/bin/python experiments/scripts/c1_classical_estimators.py --stride 3
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
import s2lib  # noqa: E402
from stdiff.data import Archive, PATCH, read_jsonl, ROOT as DROOT  # noqa: E402

HS = [10, 20, 40]
MEDS = [3, 5, 7, 9, 13]
WMED_H = [10, 20]
TRIM_N = [5, 7, 9]


def _wmedian(refl, w):
    """Weighted median over axis 0. refl (n,4,h,w), w (n,h,w)."""
    n = refl.shape[0]
    order = np.argsort(refl, axis=0)                                                       # (n,4,h,w)
    ws = np.take_along_axis(np.broadcast_to(w[:, None], refl.shape), order, axis=0)
    cw = np.cumsum(ws, axis=0)
    half = 0.5 * cw[-1:]
    pick = (cw >= half).argmax(0)                                                          # first index reaching half the mass
    return np.take_along_axis(np.take_along_axis(refl, order, axis=0), pick[None], axis=0)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    args = ap.parse_args()
    assert "test" not in args.splits
    arc = Archive()
    out = []
    t0 = time.time()
    for split in args.splits:
        rows = read_jsonl(DROOT / "manifests" / f"{split}.jsonl")
        tg = np.load(ROOT / "data/ml_cache" / f"{split}_target.npy", mmap_mode="r")
        ln = np.load(ROOT / "data/ml_cache" / f"{split}_linear.npy", mmap_mode="r")
        by_patch = defaultdict(list)
        for i, r in enumerate(rows):
            if i % args.stride == 0:
                by_patch[(r["area_id"], r["y0"], r["x0"])].append(i)
        for (aid, y0, x0), ids in by_patch.items():
            a = arc.areas[aid]; days = a["days"]
            opt, msk = arc._patch_arrays(aid, y0, x0)
            opt = np.asarray(opt); msk = np.asarray(msk)
            valid_all = s2lib.mask_bit(msk, "clear_eroded") & (opt != 0).all(1)
            for i in ids:
                r = rows[i]
                ctx = np.array(r["context_indices"])
                tday = days[r["target_index"]]
                dt = days[ctx] - tday
                order = np.argsort(np.abs(dt), kind="stable")
                tv = s2lib.mask_bit(msk[r["target_index"]], "clear_eroded")
                tgt = np.clip(tg[i].astype(np.float32), 0, .4)
                est = {"lin": np.clip(ln[i].astype(np.float32), 0, .4)}
                # window: all context within 3*max(h) days (cap 60 d) but at least the 12 nearest frames
                W = ctx[order[:max(12, int((np.abs(dt) <= 60).sum()))]]
                W = W[np.abs(days[W] - tday) <= 60] if (np.abs(days[W] - tday) <= 60).sum() >= 4 else ctx[order[:8]]
                d_ = (days[W] - tday).astype(np.float32)
                refl = np.nan_to_num(s2lib.dn_to_reflectance(opt[W]))                       # (n,4,h,w)
                refl = np.clip(refl, 0, None)
                v = valid_all[W].astype(np.float32)                                         # (n,h,w)
                # --- kernel estimators
                for h in HS:
                    w = v * np.exp(-0.5 * (d_[:, None, None] / h) ** 2)
                    S0 = w.sum(0)
                    T0 = (w[:, None] * refl).sum(0)
                    nw = T0 / np.maximum(S0, 1e-9)
                    S1 = (w * d_[:, None, None]).sum(0); S2 = (w * d_[:, None, None] ** 2).sum(0)
                    T1 = (w[:, None] * d_[:, None, None, None] * refl).sum(0)
                    den = S0 * S2 - S1 ** 2
                    ok = (den > 1e-6 * np.maximum(S0 * S2, 1e-12)) & (S0 > 1e-3)
                    ll = (S2 * T0 - S1 * T1) / np.where(ok, den, 1.0)
                    ll = np.where(ok[None], ll, nw)
                    bad = S0 < 1e-3
                    est[f"nw_{h}"] = np.clip(np.where(bad[None], est["lin"], nw), 0, .4)
                    est[f"ll_{h}"] = np.clip(np.where(bad[None], est["lin"], ll), 0, .4)
                # --- median of N nearest valid
                dd = np.where(v > 0, np.abs(d_)[:, None, None], np.inf)                     # (n,h,w)
                srt = np.argsort(dd, axis=0)
                for N in MEDS:
                    idx = srt[:N]                                                           # (N,h,w)
                    vals = np.take_along_axis(refl, idx[:, None].repeat(4, 1), axis=0)      # (N,4,h,w)
                    okn = np.take_along_axis(dd, idx, axis=0) < np.inf
                    vals = np.where(okn[:, None], vals, np.nan)
                    m = np.nanmedian(vals, axis=0)
                    est[f"med_{N}"] = np.clip(np.where(np.isnan(m), est["lin"], m), 0, .4)
                # --- trimmed mean of N nearest (drop min and max per band)
                for N in TRIM_N:
                    idx = srt[:N]
                    vals = np.take_along_axis(refl, idx[:, None].repeat(4, 1), axis=0)
                    okn = np.take_along_axis(dd, idx, axis=0) < np.inf
                    vals = np.where(okn[:, None], vals, np.nan)
                    srtv = np.sort(vals, axis=0)                                            # NaNs sort last
                    cnt = okn.sum(0)                                                        # (h,w)
                    k_ = np.arange(vals.shape[0])[:, None, None, None]
                    keep = (k_ >= 1) & (k_ < (cnt[None, None] - 1)) & ~np.isnan(srtv)
                    tm = np.where(keep, srtv, 0).sum(0) / np.maximum(keep.sum(0), 1)
                    tm = np.where(keep.sum(0) > 0, tm, np.nanmedian(vals, axis=0))
                    est[f"trim_{N}"] = np.clip(np.where(np.isnan(tm), est["lin"], tm), 0, .4)
                # --- kernel-weighted median
                for h in WMED_H:
                    wk = (v * np.exp(-0.5 * (d_[:, None, None] / h) ** 2))                  # (n,h,w)
                    est[f"wmed_{h}"] = np.clip(np.where((wk.sum(0) < 1e-3)[None], est["lin"], _wmedian(refl, wk)), 0, .4)
                # --- equal-weight mean of nearest before/after
                before = np.where((v > 0) & (d_[:, None, None] < 0), -d_[:, None, None], np.inf); after = np.where((v > 0) & (d_[:, None, None] > 0), d_[:, None, None], np.inf)
                ib, ia = before.argmin(0), after.argmin(0)
                hb, ha = np.isfinite(before.min(0)), np.isfinite(after.min(0))
                yy, xx = np.mgrid[0:PATCH, 0:PATCH]
                vb = refl[ib, :, yy, xx].transpose(2, 0, 1); va = refl[ia, :, yy, xx].transpose(2, 0, 1)
                bm = np.where((hb & ha)[None], 0.5 * (vb + va), np.where(hb[None], vb, np.where(ha[None], va, est["lin"])))
                est["bl_mean"] = np.clip(bm, 0, .4)
                row = {"split": split, "area": aid, "date": r["target_time"][:10], "idx": i, "gap": float(np.abs(dt).min())}
                for k, e in est.items():
                    row[f"mae_{k}"] = float(np.abs(e - tgt)[:, tv].mean()); row[f"mse_{k}"] = float(((e - tgt) ** 2)[:, tv].mean())
                out.append(row)
            print(f"{split} {aid} {len(out)} {time.time() - t0:.0f}s", flush=True)
    d = pd.DataFrame(out)
    d.to_csv(RES / "C2_classical_samples.csv", index=False)
    cols = [c for c in d.columns if c.startswith("mae_")]
    g = d.groupby("area")[cols].mean()
    r = g.div(g["mae_lin"], axis=0)
    pd.set_option("display.width", 250)
    print((r.round(3)).to_string())
    print("mean ratio over sites:", r.mean().round(4).to_dict())


if __name__ == "__main__":
    main()
