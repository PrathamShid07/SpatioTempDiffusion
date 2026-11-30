"""Classical per-pixel temporal estimators on a window of context frames (NumPy). Used by C3 (adaptive selection) and by the
final evaluation.  All functions work on a window of n frames:
    refl  (n,4,h,w) float32, finite, >= 0         d (n,) float: frame time minus prediction time (days)
    v     (n,h,w)   float32 0/1: pixel usable in that frame (clear_eroded & non-nodata)
and return (est (4,h,w), defined (h,w) bool).  The prediction time is d == 0."""
from __future__ import annotations

import numpy as np

CANDIDATES = ["lin", "nw10", "nw20", "nw40", "med3", "med5", "med9"]


def lin_est(refl, v, d):
    n, _, h, w = refl.shape
    dd = d[:, None, None]
    before = np.where((v > 0) & (dd < 0), dd, -np.inf)
    after = np.where((v > 0) & (dd > 0), dd, np.inf)
    ib, ia = before.argmax(0), after.argmin(0)
    hb, ha = np.isfinite(before.max(0)), np.isfinite(after.min(0))
    yy, xx = np.mgrid[0:h, 0:w]
    vb = refl[ib, :, yy, xx].transpose(2, 0, 1); va = refl[ia, :, yy, xx].transpose(2, 0, 1)
    tb, ta = d[ib], d[ia]
    both = hb & ha
    wa = np.where(both, (0 - tb) / np.where(both, ta - tb, 1.0), 0.0)
    est = (1 - wa) * vb + wa * va
    est = np.where((hb & ~ha)[None], vb, est)
    est = np.where((~hb & ha)[None], va, est)
    return est.astype(np.float32), (hb | ha)


def nw_est(refl, v, d, h):
    w = v * np.exp(-0.5 * (d[:, None, None] / h) ** 2)
    s0 = w.sum(0)
    est = (w[:, None] * refl).sum(0) / np.maximum(s0, 1e-9)
    return est.astype(np.float32), s0 > 1e-3


def med_est(refl, v, d, N):
    dd = np.where(v > 0, np.abs(d)[:, None, None], np.inf)
    n = refl.shape[0]
    k = min(N, n)
    idx = np.argpartition(dd, k - 1, axis=0)[:k] if k < n else np.broadcast_to(np.arange(n)[:, None, None], dd.shape)
    ok = np.take_along_axis(dd, idx, axis=0) < np.inf
    vals = np.take_along_axis(refl, np.broadcast_to(idx[:, None], (k, 4) + dd.shape[1:]), axis=0)
    vals = np.where(ok[:, None], vals, np.nan)
    with np.errstate(all="ignore"):
        m = np.nanmedian(vals, axis=0)
    return np.nan_to_num(m).astype(np.float32), ok.any(0)


def suite(refl, v, d, names=CANDIDATES):
    """All candidate estimators; undefined pixels are filled from `lin` (or 0.15 if even lin is undefined)."""
    out = {}
    l, dl = lin_est(refl, v, d)
    out["lin"] = (np.where(dl[None], l, 0.15).astype(np.float32), dl)
    for nme in names:
        if nme == "lin":
            continue
        if nme.startswith("nw"):
            e, ok = nw_est(refl, v, d, float(nme[2:]))
        elif nme.startswith("med"):
            e, ok = med_est(refl, v, d, int(nme[3:]))
        else:
            raise KeyError(nme)
        out[nme] = (np.where(ok[None], e, out["lin"][0]).astype(np.float32), ok)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Faster shared-sort implementation of the median candidates + the complete leave-one-frame-out gated estimator
# ("LOO-gate").  `med_multi` is numerically identical to repeated `med_est` calls (checked in tests/test_temporal.py).
# ---------------------------------------------------------------------------------------------------------------------
def med_multi(refl, v, d, Ns=(3, 5, 9)):
    """Medians of the N temporally nearest valid observations for several N at once. Returns {N: (est, defined)}."""
    n = refl.shape[0]
    kmax = min(max(Ns), n)
    dd = np.where(v > 0, np.abs(d)[:, None, None], np.inf)
    idx = np.argpartition(dd, kmax - 1, axis=0)[:kmax] if kmax < n else np.broadcast_to(np.arange(n)[:, None, None], dd.shape)
    dsel = np.take_along_axis(dd, idx, axis=0)
    o = np.argsort(dsel, axis=0, kind="stable")
    idx = np.take_along_axis(idx, o, axis=0); dsel = np.take_along_axis(dsel, o, axis=0)           # nearest first
    vals = np.take_along_axis(refl, np.broadcast_to(idx[:, None], (kmax, 4) + dd.shape[1:]), axis=0)  # (kmax,4,h,w)
    ok = dsel < np.inf
    out = {}
    for N in Ns:
        k = min(N, kmax)
        vv = np.where(ok[:k, None], vals[:k], np.inf)
        vv = np.sort(vv, axis=0)
        c = ok[:k].sum(0)                                                                           # (h,w) valid count
        lo = np.clip((c - 1) // 2, 0, k - 1); hi = np.clip(c // 2, 0, k - 1)
        mlo = np.take_along_axis(vv, np.broadcast_to(lo[None, None], (1, 4) + c.shape), axis=0)[0]
        mhi = np.take_along_axis(vv, np.broadcast_to(hi[None, None], (1, 4) + c.shape), axis=0)[0]
        m = 0.5 * (mlo + mhi)
        out[N] = (np.where((c > 0)[None], m, 0.0).astype(np.float32), c > 0)
    return out


def suite_fast(refl, v, d):
    out = {}
    l, dl = lin_est(refl, v, d)
    out["lin"] = (np.where(dl[None], l, 0.15).astype(np.float32), dl)
    for h in (10, 20, 40):
        e, ok = nw_est(refl, v, d, float(h))
        out[f"nw{h}"] = (np.where(ok[None], e, out["lin"][0]).astype(np.float32), ok)
    for N, (e, ok) in med_multi(refl, v, d, (3, 5, 9)).items():
        out[f"med{N}"] = (np.where(ok[None], e, out["lin"][0]).astype(np.float32), ok)
    return out


def loo_gate(refl, v, d, n_loo=8, tau=0.05, sub=2, min_px=500, names=CANDIDATES, loss="l1", return_diag=False):
    """LOO-gated robust temporal estimator.

    refl (n,4,h,w) reflectance (finite, >=0), v (n,h,w) 0/1 usable, d (n,) frame time minus target time (days), frames sorted by |d|
    ascending.  Each candidate is scored on how well it reproduces each of the `n_loo` nearest frames from the *other* frames
    (target pixels are never used).  Candidate weights are softmin(E_c; tau): w_c ∝ exp(-(E_c - E_min) / (tau * E_min)); tau=0 -> argmin.
    Returns (prediction (4,h,w) clipped to [0,0.4], weights dict, n_scored_frames)."""
    est = suite_fast(refl, v, d)
    E, cnt = np.zeros(len(names)), 0
    for m in range(min(n_loo, refl.shape[0])):
        vm = v.copy(); vm[m] = 0
        fm = v[m, ::sub, ::sub] > 0
        if vm.sum() == 0 or fm.sum() < min_px // (sub * sub):
            continue
        sm = suite_fast(refl[:, :, ::sub, ::sub], vm[:, ::sub, ::sub], d - d[m])
        ref = np.clip(refl[m, :, ::sub, ::sub], 0, .4)
        for k, c in enumerate(names):
            err = np.abs(np.clip(sm[c][0], 0, .4) - ref)[:, fm]
            E[k] += err.mean() if loss == "l1" else np.sqrt((err ** 2).mean())
        cnt += 1
    if cnt == 0:                                   # nothing to score with -> fall back to linear interpolation
        if return_diag:
            return np.clip(est["lin"][0], 0, .4), {"lin": 1.0}, 0, None, None
        return np.clip(est["lin"][0], 0, .4), {"lin": 1.0}, 0
    E /= cnt
    if tau <= 0:
        w = np.zeros(len(names)); w[int(np.argmin(E))] = 1.0
    else:
        w = np.exp(-(E - E.min()) / (tau * max(E.min(), 1e-6))); w /= w.sum()
    pred = sum(wk * np.clip(est[c][0], 0, .4) for wk, c in zip(w, names) if wk > 1e-6)
    if return_diag:
        stack = np.stack([np.clip(est[c][0], 0, .4) for c in names])                        # (C,4,h,w)
        spread = np.sqrt(np.maximum((w[:, None, None, None] * (stack - pred[None]) ** 2).sum(0), 0)).mean(0)   # weighted std across candidates, mean over bands
        return pred.astype(np.float32), dict(zip(names, w.tolist())), cnt, E, spread.astype(np.float32)
    return pred.astype(np.float32), dict(zip(names, w.tolist())), cnt
