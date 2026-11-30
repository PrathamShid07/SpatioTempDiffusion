"""C4: nested (leave-one-site-out) selection among classical rules from a C3-style per-sample table; dev sites only.
usage: c4_nested_selection.py C3_adaptive_samples.csv"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "experiments/scripts")
from common import *
sys.path.insert(0, str(ROOT))
from stdiff.analyze import cluster_bootstrap_diff
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

d = pd.read_csv(RES / sys.argv[1])
d = d[d.n_loo > 0].copy() if "n_loo" in d else d
d["cluster"] = d.area + "|" + d.date
rules = [c[4:] for c in d.columns if c.startswith("mae_")]
print("n samples", len(d), "sites", d.area.nunique(), "clusters", d.cluster.nunique())
site_ratio = pd.DataFrame({r: d.groupby("area")[f"mae_{r}"].mean() / d.groupby("area")["mae_lin"].mean() for r in rules})
print("\nsite MAE ratio vs linear (rows sites, columns rules)"); print(site_ratio.round(3).to_string())
print("\nmean over sites:", site_ratio.mean().round(4).to_dict())
# pooled gain with cluster bootstrap
print("\npooled (all dev samples) MAE gain vs linear, x1e-3 [95% cluster-bootstrap CI]; RMSE ratio:")
for r in rules:
    if r == "lin": continue
    diff = d["mae_lin"] - d[f"mae_{r}"]
    m, lo, hi, nc = cluster_bootstrap_diff(diff.values, d.cluster.values, 4000)
    rm = np.sqrt(d[f"mse_{r}"].mean() / d["mse_lin"].mean())
    print(f"  {r:18s} {m*1e3:+.3f} [{lo*1e3:+.3f},{hi*1e3:+.3f}]  win {np.mean(diff>0):.2f}  RMSE ratio {rm:.3f}")
# nested selection
print("\nnested LOSO selection (choose rule minimizing site-mean ratio on the other 5 sites; report on held-out site):")
rows = []
for a in site_ratio.index:
    rest = site_ratio.drop(index=a)
    cand = [r for r in rules if r != "lin"]
    best = min(cand, key=lambda r: rest[r].mean())
    # recompute rest ratios from raw data (site-mean ratio already computed per site; fine)
    rows.append((a, best, site_ratio.loc[a, best]))
nest = pd.DataFrame(rows, columns=["held_out", "chosen_on_other_sites", "ratio_on_held_out"])
print(nest.round(3).to_string(index=False)); print("mean nested ratio:", round(nest.ratio_on_held_out.mean(), 4), " sites<1:", int((nest.ratio_on_held_out < 1).sum()), "/", len(nest))
# by nearest-context gap
d["gapbin"] = pd.cut(d.gap, [0, 1.5, 3.5, 5.5, 10.5, 1000], labels=["<=1", "2-3", "4-5", "6-10", ">10"])
for r in ("med5", "rule_tau0.05"):
    if f"mae_{r}" in d:
        print(f"\nratio {r}/lin by nearest-context gap bin (sample-weighted) and n:")
        g = d.groupby("gapbin", observed=True).agg(n=("mae_lin", "size"), lin=("mae_lin", "mean"), rule=(f"mae_{r}", "mean"))
        g["ratio"] = g.rule / g.lin; print(g.round(4).to_string())
