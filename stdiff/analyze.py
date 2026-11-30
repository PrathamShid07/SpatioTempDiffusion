"""Summarise per-sample evaluation results under the registered protocol.

Paired comparisons use a cluster bootstrap over (area, target date) clusters: patches from the same date and
area are strongly correlated, so resampling individual patches would give over-confident intervals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METHOD_ORDER = ["linear", "persistence", "regression", "diffusion_single", "diffusion_mean"]
BANDS = ["B02", "B03", "B04", "B08"]


def read_csv(path: Path) -> dict[str, np.ndarray]:
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k in rows[0]:
        col = [r[k] for r in rows]
        try:
            out[k] = np.array(col, dtype=float)
        except ValueError:
            out[k] = np.array(col)
    return out


def cluster_bootstrap_diff(diff: np.ndarray, clusters: np.ndarray, n_boot: int = 10000, seed: int = 0):
    """Mean of diff with 95% CI by resampling clusters (ratio estimator: sum / count)."""
    u, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, weights=diff, minlength=len(u))
    n = np.bincount(inv, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), size=(n_boot, len(u)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return float(diff.mean()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)), int(len(u))


def summarize(d: dict, n_boot: int = 10000) -> dict:
    methods = [m for m in METHOD_ORDER if f"{m}__mae" in d]
    n = len(d["sample_id"])
    clusters = np.array([f"{a}|{t[:10]}" for a, t in zip(d["area"], d["target_time"])])
    out: dict = {"n_samples": n, "n_clusters": int(len(np.unique(clusters))), "methods": {}, "paired_vs_linear": {}}
    for m in methods:
        e = {"mae": float(d[f"{m}__mae"].mean()), "rmse": float(np.sqrt((d[f"{m}__rmse"] ** 2).mean())),
             "psnr": float(d[f"{m}__psnr"].mean()), "ssim": float(d[f"{m}__ssim"].mean()),
             "mae_by_band": {b: float(d[f"{m}__mae_{b}"].mean()) for b in BANDS}}
        out["methods"][m] = e
    for m in methods:
        if m == "linear":
            continue
        diff = d["linear__mae"] - d[f"{m}__mae"]
        mean, lo, hi, nc = cluster_bootstrap_diff(diff, clusters, n_boot)
        out["paired_vs_linear"][m] = {
            "mae_reduction": mean, "ci95": [lo, hi], "relative_reduction": mean / float(d["linear__mae"].mean()),
            "win_rate": float((diff > 0).mean()), "improved_by_registered_rule": bool(lo > 0)}
    if "crps" in {k[2:] for k in d if k.startswith("x_")}:
        out["calibration"] = {"crps_mean": float(d["x_crps"].mean()), "coverage_90_gaussian": float(d["x_cov90"].mean()),
                              "mean_spread": float(d["x_spread"].mean()),
                              "mean_abs_error_ensemble_mean": float(d["diffusion_mean__mae"].mean()),
                              "spread_over_error": float(d["x_spread"].mean() / d["diffusion_mean__mae"].mean())}
    strata = {}
    for name, keys in (("area", d["area"]),
                       ("gap_days", np.array(["<=5" if g <= 5.5 else "5-15" if g <= 15 else ">15" for g in d["nearest_ctx_gap_days"]])),
                       ("season", np.array([{12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA"}.get(int(m), "SON") for m in d["month"]]))):
        strata[name] = {}
        for g in sorted(set(keys)):
            sel = keys == g
            row = {"n": int(sel.sum())}
            for m in methods:
                row[m] = float(d[f"{m}__mae"][sel].mean())
            if sel.sum() > 5:
                for m in methods:
                    if m in ("linear",):
                        continue
                    diff = (d["linear__mae"] - d[f"{m}__mae"])[sel]
                    mean, lo, hi, _ = cluster_bootstrap_diff(diff, clusters[sel], min(n_boot, 4000))
                    row[f"{m}_reduction_ci95"] = [mean, lo, hi]
            strata[name][str(g)] = row
    out["strata"] = strata
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    d = read_csv(args.eval_dir / "per_sample.csv")
    res = summarize(d, args.n_boot)
    meta = json.loads((args.eval_dir / "meta.json").read_text())
    res["meta"] = meta
    (args.eval_dir / "summary.json").write_text(json.dumps(res, indent=2))
    print(f"n={res['n_samples']} clusters={res['n_clusters']}")
    for m, e in res["methods"].items():
        extra = res["paired_vs_linear"].get(m)
        tail = f"  vs linear: -{extra['mae_reduction']:.5f} CI[{extra['ci95'][0]:.5f},{extra['ci95'][1]:.5f}] win {extra['win_rate']:.2f}" if extra else ""
        print(f"{m:18s} MAE {e['mae']:.5f} RMSE {e['rmse']:.5f} PSNR {e['psnr']:.2f} SSIM {e['ssim']:.4f}{tail}")
    if "calibration" in res:
        print("calibration", res["calibration"])


if __name__ == "__main__":
    main()
