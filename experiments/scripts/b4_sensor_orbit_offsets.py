"""B4 (exploratory, dev splits): is the date-level radiometric offset (target - linear) explained by acquisition metadata that is
KNOWN before the target is observed: platform (S2A/S2B), relative orbit, processing baseline of the target and of the nearest
before/after context scenes?  Within-site regressions; cross-site consistency of coefficients is the transferability test."""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "experiments/scripts")
from common import *
pd.set_option("display.width", 220)
off = pd.read_csv(RES / "B2_patch_offsets.csv")
rows = []
for split in ("train", "validation"):
    ds = SampleSet(split, train=False)
    f = load_feats(split)
    sub = off[off.split == split].reset_index(drop=True)
    assert len(sub) == len(ds.rows)
    for i, r in enumerate(ds.rows):
        a = ds.arc.areas[r["area_id"]]
        sc = a["scenes"]; days = a["days"]
        td = days[r["target_index"]]
        gb = np.median(f["gb"][i][f["gb"][i] != 255]) if (f["gb"][i] != 255).any() else np.nan
        ga = np.median(f["ga"][i][f["ga"][i] != 255]) if (f["ga"][i] != 255).any() else np.nan
        def nearest(day):
            return int(np.argmin(np.abs(days - day))) if np.isfinite(day) else -1
        ib, ia = nearest(td - gb), nearest(td + ga)
        def attr(j):
            if j < 0: return (None, None, None)
            s = sc[j]["item_id"]
            return (s[:3], re.search(r"_R(\d{3})_", s).group(1), sc[j]["processing_baseline"])
        t = attr(r["target_index"]); b = attr(ib); c = attr(ia)
        rows.append(dict(area=r["area_id"], date=r["target_time"][:10], t_plat=t[0], t_orb=t[1], t_bl=t[2], b_plat=b[0], b_orb=b[1], b_bl=b[2],
                         a_plat=c[0], a_orb=c[1], a_bl=c[2], gb=gb, ga=ga))
m = pd.concat([off.reset_index(drop=True), pd.DataFrame(rows).drop(columns=["area", "date"])], axis=1)
m["same_orb_b"] = (m.t_orb == m.b_orb).astype(int); m["same_orb_a"] = (m.t_orb == m.a_orb).astype(int)
m["same_plat_b"] = (m.t_plat == m.b_plat).astype(int); m["same_plat_a"] = (m.t_plat == m.a_plat).astype(int)
m["t_isB"] = (m.t_plat == "S2B").astype(int)
m["b_isB"] = (m.b_plat == "S2B").astype(int); m["a_isB"] = (m.a_plat == "S2B").astype(int)
m["bl_diff_b"] = (m.t_bl != m.b_bl).astype(int); m["bl_diff_a"] = (m.t_bl != m.a_bl).astype(int)
m.to_csv(RES / "B4_offsets_with_metadata.csv", index=False)
# date-level mean offset (average the 25 patches of a date to remove patch noise)
bands = ["off_B02", "off_B03", "off_B04", "off_B08"]
dl = m.groupby(["area", "date"]).agg({**{b: "mean" for b in bands}, "mae0": "mean", "t_plat": "first", "t_orb": "first", "t_bl": "first", "t_isB": "first",
                                      "b_isB": "first", "a_isB": "first", "same_orb_b": "mean", "same_orb_a": "mean", "same_plat_b": "mean", "same_plat_a": "mean", "gb": "median", "ga": "median"}).reset_index()
print("date-level means: n clusters", len(dl))
# Mean signed offset by target platform per site (signed: + = target brighter than linear)
print("\nMean signed date-level offset (x1e3 reflectance) by TARGET platform, per site:")
tab = dl.groupby(["area", "t_plat"])[bands].mean().mul(1e3).round(2); tab["n"] = dl.groupby(["area", "t_plat"]).size(); print(tab)
print("\nSame, by (target platform, neighbour platforms mismatch) — mean |offset| B04 x1e3 by whether both neighbours share the target's platform")
dl["both_same_plat"] = ((dl.same_plat_b > .5) & (dl.same_plat_a > .5))
dl["both_same_orb"] = ((dl.same_orb_b > .5) & (dl.same_orb_a > .5))
print(dl.groupby(["area", "both_same_plat"]).off_B04.agg(lambda x: x.abs().mean() * 1e3).unstack().round(2))
print(dl.groupby(["area", "both_same_orb"]).off_B04.agg(lambda x: x.abs().mean() * 1e3).unstack().round(2))
# regression of date-level B04 offset on indicator features, per site, with R2
import numpy.linalg as la
feats = ["t_isB", "b_isB", "a_isB"]
print("\nPer-site OLS of date-level offset on [t_isB, b_isB, a_isB, const]: coefficients x1e3 and R2")
for band in bands:
    print(band)
    for a, x in dl.groupby("area"):
        X = np.c_[x[feats].values, np.ones(len(x))]; y = x[band].values
        beta, *_ = la.lstsq(X, y, rcond=None)
        r2 = 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f"  {a} n={len(x):3d} coef t_isB {beta[0]*1e3:6.2f} b_isB {beta[1]*1e3:6.2f} a_isB {beta[2]*1e3:6.2f} const {beta[3]*1e3:6.2f}  R2 {r2:.2f}")
