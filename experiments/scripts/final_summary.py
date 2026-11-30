"""Summarise a final evaluation under protocol v2: merge the LOO-gate per-sample metrics with the registered models' per-sample metrics.

  python experiments/scripts/final_summary.py --gate C5_confirm_final --models confirm_registered_models --name confirm
  python experiments/scripts/final_summary.py --gate C5_test_final --models-csv runs/eval/test_final/per_sample.csv --name test

Writes experiments/results/FINAL_<name>.json (+ a markdown digest on stdout)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
from stdiff.analyze import cluster_bootstrap_diff  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gate", required=True)
ap.add_argument("--models", default=None, help="results dir with per_sample.csv of registered models (f1 output)")
ap.add_argument("--models-csv", default=None, help="explicit CSV path (e.g. runs/eval/test_final/per_sample.csv)")
ap.add_argument("--name", required=True)
ap.add_argument("--n-boot", type=int, default=10000)
args = ap.parse_args()

g = pd.read_csv(RES / args.gate / "per_sample.csv")
m = pd.read_csv(ROOT / args.models_csv if args.models_csv else RES / args.models / "per_sample.csv")
g = g.rename(columns={c: c for c in g.columns})
keep_g = ["sample_id"] + [c for c in g.columns if c.startswith("loo_gate__") or c.startswith("x_") or c in ("w_lin", "w_nw", "w_med", "n_loo_frames")]
g2 = g[keep_g].rename(columns={c: ("gate_" + c) for c in keep_g if c.startswith("x_")})
d = m.merge(g2, on="sample_id", how="inner")
assert len(d) == len(g) == len(g.sample_id.unique()), (len(d), len(g))
# the linear baseline must be identical in both files (same cache) -> consistency check of the shared metric code
chk = np.abs(d["linear__mae"].values - g.set_index("sample_id").loc[d.sample_id, "linear__mae"].values).max()
d["cluster"] = d.area + "|" + d.target_time.str[:10]
methods = [x for x in ("linear", "persistence", "regression", "diffusion_single", "diffusion_mean", "loo_gate") if f"{x}__mae" in d]
has_dif = d["diffusion_mean__mae"].notna() if "diffusion_mean__mae" in d else pd.Series(False, index=d.index)
out = {"name": args.name, "n_samples": int(len(d)), "n_clusters": int(d.cluster.nunique()), "areas": sorted(d.area.unique().tolist()),
       "max_abs_linear_mae_difference_between_files": float(chk), "methods": {}, "paired": {}}


def block(df, ms):
    res = {}
    for k in ms:
        mse = df[f"{k}__rmse"] ** 2
        res[k] = {"mae": float(df[f"{k}__mae"].mean()), "rmse": float(np.sqrt(mse.mean())), "psnr_mean_of_samples": float(df[f"{k}__psnr"].mean()),
                  "psnr_pooled_mse": float(10 * np.log10(0.4 ** 2 / mse.mean())), "ssim": float(df[f"{k}__ssim"].mean()),
                  "mae_by_band": {b: float(df[f"{k}__mae_{b}"].mean()) for b in BANDS}}
    return res


BANDS = ["B02", "B03", "B04", "B08"]
full_methods = [x for x in methods if x not in ("diffusion_single", "diffusion_mean")]
out["methods"]["all_samples"] = block(d, full_methods)


def paired(df, a, b, nb=args.n_boot):
    diff = df[f"{a}__mae"] - df[f"{b}__mae"]
    mean, lo, hi, nc = cluster_bootstrap_diff(diff.values, df.cluster.values, nb)
    return {"mean_mae_reduction": mean, "ci95": [lo, hi], "n_clusters": nc, "win_rate": float((diff > 0).mean()), "relative_reduction": mean / float(df[f"{a}__mae"].mean())}


for k in full_methods:
    if k != "linear":
        out["paired"][f"linear_minus_{k}"] = paired(d, "linear", k)
for k in ("persistence", "regression"):
    if k in full_methods:
        out["paired"][f"{k}_minus_loo_gate"] = paired(d, k, "loo_gate")
# per-area
per_area = {}
for a_, x in d.groupby("area"):
    per_area[a_] = {"n": int(len(x)), "clusters": int(x.cluster.nunique()), **{f"mae_{k}": float(x[f"{k}__mae"].mean()) for k in full_methods},
                    "linear_minus_gate": paired(x, "linear", "loo_gate", min(args.n_boot, 4000)),
                    "rmse_ratio_gate_over_linear": float(np.sqrt((x["loo_gate__rmse"] ** 2).mean() / (x["linear__rmse"] ** 2).mean()))}
out["per_area"] = per_area
out["areas_with_positive_gain"] = int(sum(v["linear_minus_gate"]["mean_mae_reduction"] > 0 for v in per_area.values()))
# gap and season strata
gb = pd.cut(d.nearest_ctx_gap_days, [0, 1.5, 3.5, 5.5, 10.5, 1000], labels=["<=1.5", "2-3", "4-5", "6-10", ">10"])
strata = {"gap": {}, "season": {}}
for lab, x in d.groupby(gb, observed=True):
    strata["gap"][str(lab)] = {"n": int(len(x)), "mae_linear": float(x.linear__mae.mean()), "mae_gate": float(x.loo_gate__mae.mean()), "ratio": float(x.loo_gate__mae.mean() / x.linear__mae.mean()),
                               "linear_minus_gate": paired(x, "linear", "loo_gate", 2000)}
season = d.month.map(lambda mo: {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA"}.get(int(mo), "SON"))
for lab, x in d.groupby(season):
    strata["season"][str(lab)] = {"n": int(len(x)), "ratio": float(x.loo_gate__mae.mean() / x.linear__mae.mean()), "linear_minus_gate": paired(x, "linear", "loo_gate", 2000)}
out["strata"] = strata
# diffusion subset comparison on identical samples
if has_dif.any():
    s = d[has_dif]
    ms = [k for k in methods]
    out["methods"]["diffusion_subset"] = {"n": int(len(s)), "clusters": int(s.cluster.nunique()), **block(s, ms)}
    out["paired_subset"] = {f"linear_minus_{k}": paired(s, "linear", k, 4000) for k in ms if k != "linear"}
    out["paired_subset"]["diffusion_mean_minus_loo_gate"] = paired(s, "diffusion_mean", "loo_gate", 4000)
    out["diffusion_calibration"] = {"coverage90_gaussian_nominal": float(s.x_cov90.mean()), "crps": float(s.x_crps.mean()), "mean_spread": float(s.x_spread.mean()),
                                    "mean_width_nominal90": float(2 * 1.645 * s.x_spread.mean())}
# gate uncertainty
out["gate_uncertainty"] = {"coverage90_overall": float(d.gate_x_cov90.mean()), "mean_width": float(d.gate_x_width90.mean()),
                           "coverage_by_band": {b: float(d[f"gate_x_cov90_{b}"].mean()) for b in BANDS},
                           "coverage_by_area": {a_: float(x.gate_x_cov90.mean()) for a_, x in d.groupby("area")},
                           "width_by_area": {a_: float(x.gate_x_width90.mean()) for a_, x in d.groupby("area")},
                           "mean_gate_weights": {"linear": float(d.w_lin.mean()), "kernel_means": float(d.w_nw.mean()), "medians": float(d.w_med.mean())}}
(RES / f"FINAL_{args.name}.json").write_text(json.dumps(out, indent=1))
print(f"== {args.name}: n={out['n_samples']} clusters={out['n_clusters']} areas={len(out['areas'])}  (linear-MAE consistency across files: {chk:.2e})")
for k, v in out["methods"]["all_samples"].items():
    print(f"{k:12s} MAE {v['mae']:.5f} RMSE {v['rmse']:.5f} PSNR(mean) {v['psnr_mean_of_samples']:.2f} PSNR(pooled) {v['psnr_pooled_mse']:.2f} SSIM {v['ssim']:.4f}")
for k, v in out["paired"].items():
    print(f"{k:34s} {v['mean_mae_reduction'] * 1e3:+.3f}e-3 [{v['ci95'][0] * 1e3:+.3f},{v['ci95'][1] * 1e3:+.3f}] win {v['win_rate']:.3f} rel {v['relative_reduction']:+.3f}")
print("areas with positive gate gain:", out["areas_with_positive_gain"], "/", len(per_area))
for a_, v in per_area.items():
    print(f"  {a_}: n={v['n']} lin {v['mae_linear']:.5f} gate {v['mae_loo_gate']:.5f} gain {v['linear_minus_gate']['mean_mae_reduction'] * 1e3:+.2f}e-3 [{v['linear_minus_gate']['ci95'][0] * 1e3:+.2f},{v['linear_minus_gate']['ci95'][1] * 1e3:+.2f}]")
print("gap strata:", {k: round(v["ratio"], 3) for k, v in strata["gap"].items()}, "season:", {k: round(v["ratio"], 3) for k, v in strata["season"].items()})
print("gate 90% coverage:", round(out["gate_uncertainty"]["coverage90_overall"], 4), "width", round(out["gate_uncertainty"]["mean_width"], 4))
if "diffusion_calibration" in out:
    print("diffusion:", out["diffusion_calibration"])
