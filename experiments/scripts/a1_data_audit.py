"""Phase A1: independent audit of manifests, caches, masks, scaling and the linear baseline.

Read-only with respect to the project: writes only to experiments/results/.
Run:  .venv-model/bin/python experiments/scripts/a1_data_audit.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stdiff.data import Archive, read_jsonl, to_days  # noqa: E402

OUT = ROOT / "experiments" / "results"
CACHE = ROOT / "data" / "ml_cache"
MAN = ROOT / "data" / "planetary_computer" / "manifests"
rng = np.random.default_rng(12345)
res: dict = {}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def indep_linear(refl, valid, days, tday, fill):
    """Independent re-implementation: for every pixel pick the latest valid obs before and earliest valid obs after the
    target by explicit argmax over a time-masked array (different algorithm from stdiff.data.linear_interp)."""
    n, _, h, w = refl.shape
    fin = valid & np.isfinite(refl).all(1)                         # (n,h,w)
    before = fin & (days[:, None, None] < tday)
    after = fin & (days[:, None, None] > tday)
    tb = np.where(before, days[:, None, None], -np.inf)
    ta = np.where(after, days[:, None, None], np.inf)
    ib = tb.argmax(0); ia = ta.argmin(0)                            # (h,w)
    hb = before.any(0); ha = after.any(0)
    yy, xx = np.mgrid[0:h, 0:w]
    vb = np.nan_to_num(refl[ib, :, yy, xx]).transpose(2, 0, 1)     # (4,h,w)
    va = np.nan_to_num(refl[ia, :, yy, xx]).transpose(2, 0, 1)
    tbv = days[ib]; tav = days[ia]
    wa = np.where(hb & ha, (tday - tbv) / np.where(hb & ha, tav - tbv, 1.0), 0.0)
    pred = (1 - wa) * vb + wa * va
    pred = np.where((~hb & ha)[None], va, pred)
    pred = np.where((hb & ~ha)[None], vb, pred)
    pred = np.where((~hb & ~ha)[None], fill[:, None, None], pred)
    return pred.astype(np.float32)


def main():
    arc = Archive()
    cfgs = json.loads((ROOT / "runs/reg_v2_s1b/config.json").read_text())
    # ---- 1. manifest hashes -------------------------------------------------------------------------------------
    res["manifest_sha_match_training_config"] = {s: sha(MAN / f"{s}.jsonl") == cfgs["manifest_sha256"][s]
                                                 for s in ("train", "validation", "test")}
    # ---- 2. structure -------------------------------------------------------------------------------------------
    st = {}
    area_split = defaultdict(set)
    for split in ("train", "validation", "test"):
        rows = read_jsonl(MAN / f"{split}.jsonl")
        by_area = Counter(r["area_id"] for r in rows)
        clusters = {(r["area_id"], r["target_time"][:10]) for r in rows}
        ncl = Counter(a for a, _ in clusters)
        bad_ctx = sum(r["target_index"] in r["context_indices"] for r in rows)
        bad_time = 0
        for r in rows:
            sc = arc.areas[r["area_id"]]["scenes"][r["target_index"]]
            bad_time += sc["datetime"] != r["target_time"]
            area_split[r["area_id"]].add(split)
        gaps = []
        for r in rows:
            a = arc.areas[r["area_id"]]
            d = np.abs(a["days"][r["context_indices"]] - a["days"][r["target_index"]])
            gaps.append(d.min())
        gaps = np.array(gaps)
        st[split] = {"n": len(rows), "by_area": dict(by_area), "clusters_area_date": len(clusters),
                     "clusters_by_area": dict(ncl), "target_in_context": int(bad_ctx), "target_time_mismatch": int(bad_time),
                     "nearest_ctx_gap_days_quantiles": {q: float(np.quantile(gaps, q / 100)) for q in (10, 25, 50, 75, 90, 99)},
                     "frac_gap_le5": float((gaps <= 5.5).mean()), "frac_gap_5_15": float(((gaps > 5.5) & (gaps <= 15)).mean()),
                     "frac_gap_gt15": float((gaps > 15).mean()),
                     "n_context_median": float(np.median([r["n_context"] for r in rows]))}
    res["structure"] = st
    res["areas_in_multiple_splits"] = [a for a, s in area_split.items() if len(s) > 1]
    # days are strictly increasing within an area (time alignment)
    res["days_strictly_increasing"] = {aid: bool(np.all(np.diff(a["days"]) > 0)) for aid, a in arc.areas.items()}
    # ---- 3/4. cache vs archive, independent linear baseline ----------------------------------------------------------
    fill = np.array([0.10, 0.12, 0.13, 0.25], np.float32)
    chk = {}
    for split in ("train", "validation", "test"):
        rows = read_jsonl(MAN / f"{split}.jsonl")
        tg = np.load(CACHE / f"{split}_target.npy", mmap_mode="r")
        ln = np.load(CACHE / f"{split}_linear.npy", mmap_mode="r")
        kd = np.load(CACHE / f"{split}_kind.npy", mmap_mode="r")
        idx = json.loads((CACHE / f"{split}_index.json").read_text())
        order_ok = idx == [r["sample_id"] for r in rows]
        sel = rng.choice(len(rows), 40, replace=False)
        e_t, e_l, nan_t, mism_kind, e_lm = [], [], 0, 0, []
        for i in sel:
            r = rows[i]
            a = arc.areas[r["area_id"]]
            ctx = r["context_indices"]
            fr = [arc.frame(r["area_id"], t, r["y0"], r["x0"]) for t in ctx]
            refl = np.stack([f[0] for f in fr]); valid = np.stack([f[1] for f in fr])
            tr, tv = arc.frame(r["area_id"], r["target_index"], r["y0"], r["x0"])
            mine = indep_linear(refl, valid, a["days"][ctx], a["days"][r["target_index"]], fill)
            e_l.append(np.abs(mine - ln[i].astype(np.float32)).max())
            e_lm.append(np.abs(mine - ln[i].astype(np.float32))[:, tv].mean())
            tc = tg[i].astype(np.float32)
            e_t.append(np.nanmax(np.abs(tc - tr)))
            nan_t += int(np.isnan(tc[:, tv]).sum())
        chk[split] = {"index_order_matches_manifest": order_ok, "n_checked": len(sel),
                      "max_abs_diff_cached_target_vs_archive": float(np.max(e_t)),
                      "max_abs_diff_indep_linear_vs_cached": float(np.max(e_l)),
                      "mean_abs_diff_indep_linear_vs_cached_on_valid": float(np.mean(e_lm)),
                      "nan_in_cached_target_on_valid": nan_t}
    res["cache_vs_archive"] = chk
    # ---- 5/6. radiometry + band order ------------------------------------------------------------------------------
    rad = {}
    for split in ("train", "validation", "test"):
        rows = read_jsonl(MAN / f"{split}.jsonl")
        tg = np.load(CACHE / f"{split}_target.npy", mmap_mode="r")
        by = defaultdict(list)
        for i in rng.choice(len(rows), min(300, len(rows)), replace=False):
            by[rows[i]["area_id"]].append(i)
        for aid, ii in by.items():
            vals = []
            for i in ii:
                r = rows[i]
                _, tv = arc.frame(aid, r["target_index"], r["y0"], r["x0"])
                vals.append(tg[i].astype(np.float32)[:, tv])
            v = np.concatenate(vals, 1)
            rad[aid] = {"split": split, "mean_refl_B02_B03_B04_B08": [round(float(x), 4) for x in v.mean(1)],
                        "frac_below_0": [round(float((v[b] < 0).mean()), 5) for b in range(4)],
                        "frac_above_0.4_clipped": [round(float((v[b] > 0.4).mean()), 5) for b in range(4)],
                        "p99": [round(float(np.quantile(v[b], .99)), 3) for b in range(4)]}
    res["radiometry"] = rad
    res["band_order_in_normalization_json"] = json.loads(
        (ROOT / "data/planetary_computer/processed/study_area_01/time_series/normalization.json").read_text())["band_order"]
    json.dump(res, open(OUT / "A1_data_audit.json", "w"), indent=2)
    print(json.dumps(res, indent=1)[:9000])


if __name__ == "__main__":
    main()
