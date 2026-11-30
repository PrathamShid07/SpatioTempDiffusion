"""Phase A2: re-derive every reported test metric from the saved per-sample CSV (no model inference) and compare with
summary.json. Also reports the weighting conventions (sample-mean vs pixel-weighted) so the headline numbers are unambiguous.

Run: .venv-model/bin/python experiments/scripts/a2_reproduce_metrics.py [eval_dir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stdiff.analyze import cluster_bootstrap_diff, read_csv  # noqa: E402

ev = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "runs/eval/test_final")
d = read_csv(ev / "per_sample.csv")
summ = json.loads((ev / "summary.json").read_text())
methods = ["linear", "persistence", "regression", "diffusion_single", "diffusion_mean"]
w = d["valid_frac"]  # fraction of the 128x128 patch that is valid -> pixel weights (pixels = 4 bands x valid px)
clusters = np.array([f"{a}|{t[:10]}" for a, t in zip(d["area"], d["target_time"])])
out = {"n": len(w), "valid_frac_min_mean": [float(w.min()), float(w.mean())], "methods": {}}
for m in methods:
    mae_s = d[f"{m}__mae"]; mse_s = d[f"{m}__rmse"] ** 2
    row = {
        "mae_sample_mean": float(mae_s.mean()),
        "mae_pixel_weighted": float((mae_s * w).sum() / w.sum()),
        "rmse_pooled_sample_weighted": float(np.sqrt(mse_s.mean())),
        "rmse_pooled_pixel_weighted": float(np.sqrt((mse_s * w).sum() / w.sum())),
        "rmse_mean_of_per_sample_rmse": float(d[f"{m}__rmse"].mean()),
        "psnr_mean_of_per_sample": float(d[f"{m}__psnr"].mean()),
        "psnr_from_pooled_mse": float(10 * np.log10(0.4 ** 2 / mse_s.mean())),
        "ssim": float(d[f"{m}__ssim"].mean()),
    }
    sm = summ["methods"][m]
    row["matches_summary_json"] = bool(abs(row["mae_sample_mean"] - sm["mae"]) < 1e-9 and abs(row["rmse_pooled_sample_weighted"] - sm["rmse"]) < 1e-9
                                       and abs(row["psnr_mean_of_per_sample"] - sm["psnr"]) < 1e-9)
    if m != "linear":
        diff = d["linear__mae"] - d[f"{m}__mae"]
        mean, lo, hi, nc = cluster_bootstrap_diff(diff, clusters, 10000)
        row["linear_minus_model_mae"] = {"mean": mean, "ci95": [lo, hi], "n_clusters": nc,
                                         "win_rate_samples": float((diff > 0).mean()),
                                         "win_rate_clusters": None}
        # cluster-level win rate: mean over the cluster of the difference
        u, inv = np.unique(clusters, return_inverse=True)
        cm = np.bincount(inv, weights=diff) / np.bincount(inv)
        row["linear_minus_model_mae"]["win_rate_clusters"] = float((cm > 0).mean())
        # median paired difference
        row["linear_minus_model_mae"]["median_sample_diff"] = float(np.median(diff))
        row["linear_minus_model_mae"]["matches_summary_json"] = bool(abs(mean - summ["paired_vs_linear"][m]["mae_reduction"]) < 1e-9
                                                                      and abs(lo - summ["paired_vs_linear"][m]["ci95"][0]) < 1e-9)
    out["methods"][m] = row
# per-area MAE
out["by_area"] = {a: {m: float(d[f"{m}__mae"][d["area"] == a].mean()) for m in methods} | {"n": int((d["area"] == a).sum())}
                  for a in sorted(set(d["area"]))}
# calibration re-derivation
if "x_cov90" in d:
    out["calibration"] = {"coverage90_gaussian_mean_over_samples": float(d["x_cov90"].mean()),
                          "coverage90_pixel_weighted": float((d["x_cov90"] * w).sum() / w.sum()),
                          "crps": float(d["x_crps"].mean()), "spread": float(d["x_spread"].mean()),
                          "spread_over_mae_ens_mean": float(d["x_spread"].mean() / d["diffusion_mean__mae"].mean())}
Path(ROOT / "experiments/results").mkdir(exist_ok=True, parents=True)
name = "A2_reproduce_" + ev.name + ".json"
(ROOT / "experiments/results" / name).write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
