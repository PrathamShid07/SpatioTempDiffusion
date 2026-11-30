"""Phase B0: per-pixel temporal-geometry features for every manifest sample (NEW cache dir, nothing existing is modified).

For each sample (patch, target date) and each pixel, using exactly the baseline's context set (manifest context_indices,
valid = clear_eroded & all four bands non-nodata):
  gb, ga  uint8  days from the latest valid context observation BEFORE / earliest valid AFTER the target (255 = none)
  db, da  uint8  distance (px, clipped at 31) from that pixel to the nearest invalid pixel in the chosen before/after frame
                 (small = the observation sits right at a cloud/shadow/nodata boundary)
  chg     f16    mean_b |refl_after - refl_before| when both sides exist (temporal-change proxy, reflectance units), else 0
  lin     f16    re-derived linear interpolation (compared against the project's cached baseline as a check)
Only CONTEXT frames are read for the features (never the target image), so they are computable for any split.

Run: .venv-model/bin/python experiments/scripts/b0_features.py --splits train validation
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import s2lib  # noqa: E402
from stdiff.data import Archive, PATCH, read_jsonl, ROOT as DROOT  # noqa: E402

OUTDIR = ROOT / "experiments" / "cache"
FILL = np.array([0.10, 0.12, 0.13, 0.25], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    arc = Archive()
    yy, xx = np.mgrid[0:PATCH, 0:PATCH]
    for split in args.splits:
        rows = read_jsonl(DROOT / "manifests" / f"{split}.jsonl")
        N = len(rows)
        if (OUTDIR / f"{split}_gb.npy").exists():
            raise SystemExit(f"{split} features exist; refusing to overwrite")
        mk = lambda n, dt, shape: np.lib.format.open_memmap(OUTDIR / f"{split}_{n}.npy", "w+", dt, shape)
        gb, ga = mk("gb", np.uint8, (N, PATCH, PATCH)), mk("ga", np.uint8, (N, PATCH, PATCH))
        db, da = mk("db", np.uint8, (N, PATCH, PATCH)), mk("da", np.uint8, (N, PATCH, PATCH))
        chg, lin = mk("chg", np.float16, (N, PATCH, PATCH)), mk("lin", np.float16, (N, 4, PATCH, PATCH))
        by_patch = defaultdict(list)
        for i, r in enumerate(rows):
            by_patch[(r["area_id"], r["y0"], r["x0"])].append(i)
        t0 = time.time(); done = 0
        for (aid, y0, x0), ids in by_patch.items():
            a = arc.areas[aid]
            opt, msk = arc._patch_arrays(aid, y0, x0)
            opt = np.asarray(opt); msk = np.asarray(msk)
            T = opt.shape[0]
            valid_all = s2lib.mask_bit(msk, "clear_eroded") & (opt != 0).all(1)             # (T,h,w)
            # distance to nearest invalid pixel, per frame (px); pixels in fully valid frames get the clip value
            edt = np.empty((T, PATCH, PATCH), np.uint8)
            for s in range(T):
                v = valid_all[s]
                edt[s] = 31 if v.all() else np.minimum(ndimage.distance_transform_edt(v), 31).astype(np.uint8)
            days = a["days"]
            for i in ids:
                r = rows[i]
                ctx = np.array(sorted(r["context_indices"]))
                tday = days[r["target_index"]]
                cd = days[ctx]
                nb = int((cd < tday).sum())                                                  # ctx[:nb] before, ctx[nb:] after
                lab = np.where(valid_all[ctx], ctx[:, None, None], -1)
                ib = lab[:nb].max(0) if nb > 0 else np.full((PATCH, PATCH), -1)
                labA = np.where(valid_all[ctx], ctx[:, None, None], 10 ** 6)
                ia = labA[nb:].min(0) if nb < len(ctx) else np.full((PATCH, PATCH), 10 ** 6)
                hb, ha = ib >= 0, ia < 10 ** 6
                ibc, iac = np.where(hb, ib, 0), np.where(ha, ia, 0)
                vb = s2lib.dn_to_reflectance(opt[ibc, :, yy, xx]).transpose(2, 0, 1)         # (4,h,w)
                va = s2lib.dn_to_reflectance(opt[iac, :, yy, xx]).transpose(2, 0, 1)
                tb = np.where(hb, days[ibc], 0.0); ta = np.where(ha, days[iac], 0.0)
                both = hb & ha
                wa = np.where(both, (tday - tb) / np.where(both, ta - tb, 1.0), 0.0)
                p = (1 - wa) * np.nan_to_num(vb) + wa * np.nan_to_num(va)
                p = np.where((~hb & ha)[None], np.nan_to_num(va), p)
                p = np.where((~ha & hb)[None], np.nan_to_num(vb), p)
                p = np.where((~hb & ~ha)[None], FILL[:, None, None], p)
                lin[i] = p.astype(np.float16)
                gb[i] = np.where(hb, np.clip(np.round(tday - tb), 0, 254), 255).astype(np.uint8)
                ga[i] = np.where(ha, np.clip(np.round(ta - tday), 0, 254), 255).astype(np.uint8)
                db[i] = np.where(hb, edt[ibc, yy, xx], 0)
                da[i] = np.where(ha, edt[iac, yy, xx], 0)
                chg[i] = np.where(both, np.abs(np.nan_to_num(va) - np.nan_to_num(vb)).mean(0), 0.0).astype(np.float16)
            done += len(ids)
            print(f"{split} {done}/{N} {time.time() - t0:.0f}s", flush=True)
        for arr in (gb, ga, db, da, chg, lin):
            arr.flush()
        # check vs cached project baseline
        cl = np.load(DROOT.parents[0] / "ml_cache" / f"{split}_linear.npy", mmap_mode="r")
        sub = np.random.default_rng(0).choice(N, min(300, N), replace=False)
        diff = max(float(np.abs(lin[i].astype(np.float32) - cl[i].astype(np.float32)).max()) for i in sub)
        print(f"{split}: max |lin_rederived - cached| over {len(sub)} samples = {diff:.5f}")


if __name__ == "__main__":
    main()
