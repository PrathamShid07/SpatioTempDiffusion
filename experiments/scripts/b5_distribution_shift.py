"""B5: covariate-shift diagnosis between train / validation / test using CONTEXT-ONLY quantities (gaps, kind, change proxy,
season, valid fraction, orbit structure). No target images or model outputs of the test split are used."""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "experiments/scripts")
from common import *
pd.set_option("display.width", 250)
rows = []
for split in ("train", "validation", "test"):
    ds = SampleSet(split, train=False)
    f = load_feats(split)
    for i, r in enumerate(ds.rows):
        if i % 4: continue                                  # every 4th sample is plenty for distribution summaries
        gb = f["gb"][i].astype(np.int16); ga = f["ga"][i].astype(np.int16)
        both = (gb != 255) & (ga != 255)
        gap = np.minimum(np.where(gb == 255, 999, gb), np.where(ga == 255, 999, ga))
        chg = f["chg"][i].astype(np.float32)
        rows.append(dict(split=split, area=r["area_id"], month=int(r["target_time"][5:7]),
                         gap_med=float(np.median(gap)), gap_p90=float(np.quantile(gap, .9)), frac_both=float(both.mean()),
                         span_med=float(np.median((gb + ga)[both])) if both.any() else np.nan,
                         chg_mean=float(chg[both].mean()) if both.any() else np.nan, chg_p90=float(np.quantile(chg[both], .9)) if both.any() else np.nan,
                         n_ctx=r["n_context"], tgt_clear=r["target_clear_eroded_fraction"]))
d = pd.DataFrame(rows)
print(d.groupby("split")[["gap_med", "gap_p90", "frac_both", "span_med", "chg_mean", "chg_p90", "n_ctx", "tgt_clear"]].mean().round(3))
print(d.groupby("area")[["gap_med", "gap_p90", "frac_both", "span_med", "chg_mean", "chg_p90", "n_ctx"]].mean().round(3))
print("share of samples by season:")
season = lambda m: {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA"}.get(m, "SON")
d["season"] = d.month.map(season)
print(pd.crosstab(d.area, d.season, normalize="index").round(2))
d.to_csv(RES / "B5_covariates.csv", index=False)
