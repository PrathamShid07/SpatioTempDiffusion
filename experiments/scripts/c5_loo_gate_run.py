"""Run the frozen LOO-gated robust temporal estimator (temporal.loo_gate) on a split and score it under the project's metric code.

  python experiments/scripts/c5_loo_gate_run.py --split validation --stride 4 --out C5_validation_s4        (dev equivalence / dev scoring)
  python experiments/scripts/c5_loo_gate_run.py --split test --stride 1 --out C5_test_final                  (ONE-TIME registered evaluation)

Per-sample metrics use stdiff.evaluate.per_sample_metrics (identical to the registered protocol): MAE/RMSE/PSNR/SSIM/per-band over the
target's clear_eroded pixels, reflectance clipped to [0, 0.4] (evaluation scale).  Predictions are optionally stored (float16) so that
example images / residual models can be built from the same saved outputs.
Context = manifest `context_indices` (target date excluded), window = the NWIN temporally nearest frames with >=5 % usable pixels.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
import s2lib  # noqa: E402
from stdiff.data import Archive, read_jsonl  # noqa: E402
from stdiff.evaluate import per_sample_metrics  # noqa: E402
from temporal import loo_gate  # noqa: E402

NWIN = 24
PARAMS = dict(n_loo=8, tau=0.05, sub=2, min_px=500)      # frozen from the dev-site analysis (EXP-C3)
Q90 = json.loads((ROOT / "experiments" / "results" / "U1_frozen_q.json").read_text())["q90_per_band_B02_B03_B04_B08"]   # frozen on dev sites (U1)
RMAX = 0.4


def eval_scale(refl: np.ndarray) -> np.ndarray:
    """Exactly the project's path: reflectance -> model space [-1,1] (clip 0..0.4) -> reflectance."""
    x = s2lib.normalize_reflectance(np.nan_to_num(refl, nan=0.5 * RMAX))
    return ((np.clip(x, -1, 1) + 1.0) * 0.5 * RMAX).astype(np.float32)


def window(arc, aid, y0, x0, r, valid_all, opt, days):
    ctx = np.array(r["context_indices"]); tday = days[r["target_index"]]
    dt = days[ctx] - tday
    frac = valid_all[ctx].mean((1, 2))
    order = [o for o in np.argsort(np.abs(dt), kind="stable") if frac[o] >= 0.05][:NWIN]
    W = ctx[order]
    d = (days[W] - tday).astype(np.float32)
    refl = np.clip(np.nan_to_num(s2lib.dn_to_reflectance(opt[W])), 0, None).astype(np.float32)
    return refl, valid_all[W].astype(np.float32), d, float(np.abs(dt).min())


def work(job):
    root, split, aid, y0, x0, ids, store = job
    arc = Archive(root)
    rows_all = read_jsonl(root / "manifests" / f"{split}.jsonl")
    cache = ROOT / "data" / "ml_cache" if root == ROOT / "data" / "planetary_computer" else root.parent / (root.name + "_ml_cache")
    tg = np.load(cache / f"{split}_target.npy", mmap_mode="r"); ln = np.load(cache / f"{split}_linear.npy", mmap_mode="r")
    a = arc.areas[aid]; days = a["days"]
    opt, msk = arc._patch_arrays(aid, y0, x0)
    opt = np.asarray(opt); msk = np.asarray(msk)
    valid_all = s2lib.mask_bit(msk, "clear_eroded") & (opt != 0).all(1)
    out, preds = [], {}
    for i in ids:
        r = rows_all[i]
        refl, v, d, gap = window(arc, aid, y0, x0, r, valid_all, opt, days)
        pred, w, cnt, E, _ = loo_gate(refl, v, d, **PARAMS, return_diag=True)
        tv = s2lib.mask_bit(msk[r["target_index"]], "clear_eroded")
        tgt = eval_scale(tg[i].astype(np.float32)); lin = eval_scale(ln[i].astype(np.float32)); p = eval_scale(pred)
        if E is not None:                                  # frozen 90 % interval: half-width_b = Q90_b * E_w (E_w = score-weighted LOO error)
            names = list(w.keys()); Ew = float(sum(w[n_] * E[k] for k, n_ in enumerate(names)))
            hw = np.array(Q90, np.float32)[:, None, None] * Ew
            cov, width = float((np.abs(p - tgt) <= hw)[:, tv].mean()), float(2 * hw.mean())
            cov_b = [float((np.abs(p - tgt)[b] <= hw[b])[tv].mean()) for b in range(4)]
        else:
            Ew, cov, width, cov_b = float("nan"), float("nan"), float("nan"), [float("nan")] * 4
        row = {"sample_id": r["sample_id"], "area": aid, "target_time": r["target_time"], "month": int(r["target_time"][5:7]),
               "nearest_ctx_gap_days": round(gap, 2), "valid_frac": float(tv.mean()), "n_loo_frames": cnt,
               "w_lin": w.get("lin", 0.0), "w_nw": sum(w.get(k, 0.0) for k in ("nw10", "nw20", "nw40")),
               "w_med": sum(w.get(k, 0.0) for k in ("med3", "med5", "med9")),
               "x_Ew": Ew, "x_cov90": cov, "x_width90": width, **{f"x_cov90_{b_}": c_ for b_, c_ in zip(("B02", "B03", "B04", "B08"), cov_b)}}
        for name, arr in (("linear", lin), ("loo_gate", p)):
            for k, vv in per_sample_metrics(arr, tgt, tv).items():
                row[f"{name}__{k}"] = vv
        out.append(row)
        if store:
            preds[r["sample_id"]] = p.astype(np.float16)
    return out, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "planetary_computer")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--store", action="store_true", help="save float16 predictions (npz)")
    args = ap.parse_args()
    out_dir = RES / args.out
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; choose a new --out")
    out_dir.mkdir(parents=True)
    rows = read_jsonl(args.root / "manifests" / f"{args.split}.jsonl")
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if i % args.stride == 0:
            by[(r["area_id"], r["y0"], r["x0"])].append(i)
    jobs = [(args.root, args.split, k[0], k[1], k[2], ids, args.store) for k, ids in by.items()]
    res, allp, t0 = [], {}, time.time()
    with Pool(args.procs) as p:
        for n, (o, pr) in enumerate(p.imap_unordered(work, jobs), 1):
            res += o; allp.update(pr)
            if n % 10 == 0:
                print(f"{n}/{len(jobs)} patches {len(res)} samples {time.time() - t0:.0f}s", flush=True)
    res.sort(key=lambda r: r["sample_id"])
    with open(out_dir / "per_sample.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)
    if args.store:
        np.savez_compressed(out_dir / "predictions.npz", **allp)
    (out_dir / "meta.json").write_text(json.dumps({"split": args.split, "root": str(args.root), "stride": args.stride, "n": len(res), "params": PARAMS,
                                                    "nwin": NWIN, "wall_seconds": time.time() - t0, "method": "loo_gate"}, indent=2))
    lin = np.mean([r["linear__mae"] for r in res]); new = np.mean([r["loo_gate__mae"] for r in res])
    print(f"done n={len(res)}  MAE linear {lin:.5f}  loo_gate {new:.5f}  ratio {new / lin:.3f}")


if __name__ == "__main__":
    main()
