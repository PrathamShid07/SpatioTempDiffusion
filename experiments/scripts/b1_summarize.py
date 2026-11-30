"""Summaries of B1 outputs (exploratory; dev splits only)."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "experiments/scripts")
from common import RES, AREA_NAME
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
dfs = [pd.read_csv(RES / f"B1_{s}_reg_samples.csv").assign(split=s) for s in ("train", "validation")]
d = pd.concat(dfs)
d["alpha_star"] = d.dot_corr_resid / d.dot_corr_corr
g = d.groupby("area")
t = g.apply(lambda x: pd.Series({
    "n": len(x), "clusters": x.target_time.str[:10].nunique(),
    "gap_med": x.gap_min.median(),
    "mae_lin": x.mae_lin.mean(), "mae_reg": x.mae_m.mean(), "ratio": x.mae_m.mean() / x.mae_lin.mean(),
    "rmse_lin": np.sqrt(x.mse_lin.mean()), "rmse_reg": np.sqrt(x.mse_m.mean()),
    "win%": (x.mae_m < x.mae_lin).mean() * 100,
    "|corr|": x.corr_abs.mean(), "patchmean_energy": x.corr_energy_patchmean_frac.mean(),
    "alpha*_pooled": x.dot_corr_resid.sum() / x.dot_corr_corr.sum(),
}), include_groups=False)
t.index = [f"{i} {AREA_NAME[i]}" for i in t.index]
print(t.round(4).to_string())
