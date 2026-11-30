"""Analyse a LOSO experiment: held-out-site MAE of linear vs model, shrinkage curves, nested (leave-one-site-out) choice of alpha.
usage: l1_analyze_loso.py <variant_tag e.g. v0 or v1_reltime> [more tags to compare]"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "experiments/scripts")
from common import *
sys.path.insert(0, str(ROOT))
from stdiff.analyze import cluster_bootstrap_diff
pd.set_option("display.width", 250)
ALPHAS = [round(a, 1) for a in np.arange(0, 1.01, .1)]

def load(tag):
    dfs = []
    for a in ["study_area_03", "study_area_04", "study_area_05", "study_area_06", "study_area_07", "study_area_08"]:
        p = ROOT / "runs" / "loso" / f"{tag}__{a}" / "heldout_samples.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    return pd.concat(dfs, ignore_index=True) if dfs else None

def report(tag):
    d = load(tag)
    if d is None:
        print(tag, "no results"); return None
    d["cluster"] = d.area + "|" + d.target_time.str[:10]
    out = {"tag": tag, "sites": {}}
    print(f"=== {tag}: held-out sites {sorted(d.area.unique())}  n={len(d)}")
    rows = []
    for a, x in d.groupby("area"):
        diff = x["mae_a0.0"] - x["mae_a1.0"]
        m, lo, hi, nc = cluster_bootstrap_diff(diff.values, x.cluster.values, 4000)
        astar = x.dot_cr.sum() / x.dot_cc.sum()
        best = min(ALPHAS, key=lambda al: x[f"mae_a{al:.1f}"].mean())
        rows.append(dict(site=f"{a} {AREA_NAME[a]}", n=len(x), clusters=nc, mae_lin=x["mae_a0.0"].mean(), mae_model=x["mae_a1.0"].mean(),
                         ratio=x["mae_a1.0"].mean() / x["mae_a0.0"].mean(), gain_ci=f"{m*1e3:+.2f} [{lo*1e3:+.2f},{hi*1e3:+.2f}]e-3",
                         rmse_lin=np.sqrt(x["mse_a0.0"].mean()), rmse_model=np.sqrt(x["mse_a1.0"].mean()), win=(diff > 0).mean(),
                         alpha_star_ls=astar, alpha_best_mae=best, ratio_at_best=x[f"mae_a{best:.1f}"].mean() / x["mae_a0.0"].mean()))
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    # pooled over sites (site-balanced: mean of site ratios) and sample-pooled with cluster bootstrap
    diff = d["mae_a0.0"] - d["mae_a1.0"]
    m, lo, hi, nc = cluster_bootstrap_diff(diff.values, d.cluster.values, 4000)
    print(f"pooled (sample-weighted): lin {d['mae_a0.0'].mean():.5f} model {d['mae_a1.0'].mean():.5f}  gain {m*1e3:+.3f} [{lo*1e3:+.3f},{hi*1e3:+.3f}]e-3  clusters={nc}; "
          f"site-mean ratio {t.ratio.mean():.3f}; sites with ratio<1: {(t.ratio<1).sum()}/{len(t)}")
    # shrinkage curve (site-mean ratio vs alpha) and nested choice
    curve = {al: float(np.mean([x[f'mae_a{al:.1f}'].mean() / x['mae_a0.0'].mean() for _, x in d.groupby('area')])) for al in ALPHAS}
    print("site-mean MAE ratio vs alpha:", {k: round(v, 3) for k, v in curve.items()})
    nested = []
    for a, x in d.groupby("area"):
        rest = d[d.area != a]
        # choose alpha on the other sites (site-mean ratio), apply to held-out site
        sc = {al: np.mean([y[f'mae_a{al:.1f}'].mean() / y['mae_a0.0'].mean() for _, y in rest.groupby('area')]) for al in ALPHAS}
        al = min(sc, key=sc.get)
        nested.append((a, al, x[f"mae_a{al:.1f}"].mean() / x["mae_a0.0"].mean()))
    print("nested LOSO alpha:", [(a[-2:], al, round(r, 3)) for a, al, r in nested], " mean ratio", round(np.mean([r for _, _, r in nested]), 4))
    return t

if __name__ == "__main__":
    for tag in sys.argv[1:]:
        report(tag)
