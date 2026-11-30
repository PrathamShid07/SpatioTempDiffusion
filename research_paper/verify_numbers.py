"""Independent re-computation of the numbers quoted in main.tex from project artifacts (read-only).

Run:  .venv-model/bin/python research_paper/verify_numbers.py > research_paper/verify_numbers.out
Each line is  [PASS|FAIL] description | recomputed | quoted-in-paper.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stdiff.analyze import cluster_bootstrap_diff, read_csv  # noqa: E402

TEX = (Path(__file__).resolve().parent / "main.tex").read_text()
n_fail = 0


def check(desc, got, quoted, tol=None, tex_token=None):
    """quoted: value written in the paper. tex_token: literal string that must occur in main.tex."""
    global n_fail
    ok = True
    if tol is not None:
        ok &= abs(got - quoted) <= tol
    else:
        ok &= got == quoted
    if tex_token is not None:
        ok &= tex_token in TEX
    n_fail += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {desc} | recomputed={got} | paper={quoted}" + (f" | tex has '{tex_token}'" if tex_token else ""))


rd = lambda n: [json.loads(l) for l in open(ROOT / "data/planetary_computer/manifests" / f"{n}.jsonl") if l.strip()]
tr, va, te = rd("train"), rd("validation"), rd("test")
check("manifest train", len(tr), 8217, tex_token="8{,}217")
check("manifest validation", len(va), 4949, tex_token="4{,}949")
check("manifest test", len(te), 2756, tex_token="2{,}756")
check("manifest total", len(tr) + len(va) + len(te), 15922, tex_token="15{,}922")
areas = {r["area_id"] for r in tr + va + te}
check("number of areas", len(areas), 8)
check("areas disjoint across splits", len({r["area_id"] for r in tr} & {r["area_id"] for r in te}) + len({r["area_id"] for r in va} & {r["area_id"] for r in te}) + len({r["area_id"] for r in tr} & {r["area_id"] for r in va}), 0)
check("clusters train/val/test", (len({(r["area_id"], r["target_time"][:10]) for r in tr}), len({(r["area_id"], r["target_time"][:10]) for r in va}), len({(r["area_id"], r["target_time"][:10]) for r in te})), (490, 225, 154))
check("target date never in context (index-level)", sum(r["target_index"] in set(r["context_indices"]) for r in tr + va + te), 0)

d = read_csv(ROOT / "runs/eval/test_final/per_sample.csv")
cl = np.array([f"{a}|{t[:10]}" for a, t in zip(d["area"], d["target_time"])])
quoted = {"linear": (0.01559, 0.02728, 27.13), "regression": (0.01755, 0.02473, 26.03), "diffusion_mean": (0.01762, 0.02462, 25.88), "diffusion_single": (0.01942, 0.02665, 24.72)}
for m, (mae, rmse, psnr) in quoted.items():
    check(f"{m} MAE", round(float(d[f"{m}__mae"].mean()), 5), mae, tol=1e-9)
    check(f"{m} RMSE (sqrt of mean per-sample MSE)", round(float(np.sqrt((d[f"{m}__rmse"] ** 2).mean())), 5), rmse, tol=1e-9)
    check(f"{m} PSNR (mean of per-sample)", round(float(d[f"{m}__psnr"].mean()), 2), psnr, tol=1e-9)
check("linear PSNR pooled", round(float(10 * np.log10(0.16 / (d["linear__rmse"] ** 2).mean())), 2), 23.32, tol=1e-9)
check("regression PSNR pooled", round(float(10 * np.log10(0.16 / (d["regression__rmse"] ** 2).mean())), 2), 24.18, tol=1e-9)
check("diffusion mean PSNR pooled", round(float(10 * np.log10(0.16 / (d["diffusion_mean__rmse"] ** 2).mean())), 2), 24.22, tol=1e-9)
for m, (est, lo, hi) in {"regression": (-1.96, -3.23, -0.63), "diffusion_mean": (-2.03, -3.29, -0.70), "diffusion_single": (-3.83, -5.04, -2.54)}.items():
    e, l, h, _ = cluster_bootstrap_diff(d["linear__mae"] - d[f"{m}__mae"], cl)
    check(f"paired CI {m} (x1e-3)", tuple(round(x * 1e3, 2) for x in (e, l, h)), (est, lo, hi))
e, l, h, _ = cluster_bootstrap_diff(d["regression__mae"] - d["diffusion_mean__mae"], cl)
check("regression - diffusion-mean MAE (x1e-3)", tuple(round(x * 1e3, 2) for x in (e, l, h)), (-0.07, -0.19, 0.05))
e, l, h, _ = cluster_bootstrap_diff(d["diffusion_single__mae"] - d["diffusion_mean__mae"], cl)
check("single - mean MAE (x1e-3)", tuple(round(x * 1e3, 2) for x in (e, l, h)), (1.80, 1.65, 1.95))
check("win rate regression / diffusion mean", (round(float((d["linear__mae"] > d["regression__mae"]).mean()), 2), round(float((d["linear__mae"] > d["diffusion_mean__mae"]).mean()), 2)), (0.41, 0.38))
check("nominal-90 coverage", round(float(d["x_cov90"].mean()), 3), 0.536, tex_token="53.6")
check("CRPS", round(float(d["x_crps"].mean()), 4), 0.0136)
check("spread/error", round(float(d["x_spread"].mean() / d["diffusion_mean__mae"].mean()), 2), 0.56)
g = d["nearest_ctx_gap_days"]
check("share of test samples with gap <= 5 d", (int((g <= 5.5).sum()), round(float((g <= 5.5).mean()) * 100, 1)), (2404, 87.2))
lin = d["linear__mae"]; q90 = np.quantile(lin, 0.9)
top = lin > q90
check("top-10% linear-error stratum n", int(top.sum()), 276)
check("top-10% stratum MAE linear/regression/diffusion mean", tuple(round(float(d[f"{m}__mae"][top].mean()), 4) for m in ("linear", "regression", "diffusion_mean")), (0.0411, 0.0275, 0.0272))
check("top-10% share of summed MSE (linear, regression, diff. mean)", tuple(round(float((d[f"{m}__rmse"][top] ** 2).sum() / (d[f"{m}__rmse"] ** 2).sum()), 2) for m in ("linear", "regression", "diffusion_mean")), (0.59, 0.30, 0.29))
meta = json.load(open(ROOT / "runs/eval/test_final/meta.json"))
check("test inference seconds", round(meta["inference_seconds"]["diffusion_total"]), 3234, tex_token="3{,}234")

fc, ft = json.load(open(ROOT / "experiments/results/FINAL_confirm.json")), json.load(open(ROOT / "experiments/results/FINAL_test.json"))
check("C: n / clusters", (fc["n_samples"], fc["n_clusters"]), (10682, 691))
check("C: linear/regression/gate MAE", tuple(round(fc["methods"]["all_samples"][m]["mae"], 5) for m in ("linear", "regression", "loo_gate")), (0.01579, 0.01398, 0.01263))
p = fc["paired"]["linear_minus_loo_gate"]
check("C: linear-gate gain and CI (x1e-3)", (round(p["mean_mae_reduction"] * 1e3, 2),) + tuple(round(x * 1e3, 2) for x in p["ci95"]), (3.16, 2.33, 4.14))
check("C: areas with positive gate gain", fc["areas_with_positive_gain"], 7)
check("C: gate coverage", round(fc["gate_uncertainty"]["coverage90_overall"], 3), 0.909)
check("T: gate MAE", round(ft["methods"]["all_samples"]["loo_gate"]["mae"], 5), 0.01311)
check("T: gate coverage", round(ft["gate_uncertainty"]["coverage90_overall"], 3), 0.909)
e2 = json.load(open(ROOT / "experiments/results/E2_diffusion_scaled_planetary_computer_confirm.json"))
check("C subset: diffusion nominal / rescaled coverage", (round(e2["nominal"]["coverage"], 3), round(e2["rescaled"]["coverage"], 3)), (0.602, 0.767))

sha = lambda p: hashlib.sha256(Path(ROOT / p).read_bytes()).hexdigest()
rec = dict(l.split()[::-1] for l in open(ROOT / "runs/CHECKPOINT_HASHES.txt") if l.strip() and "registered" not in l)
check("stage-1 checkpoint sha256 prefix", sha("runs/reg_v2_s1b/best.pt")[:8], "b464e76f", tex_token="b464e76f")
check("stage-2 checkpoint sha256 prefix", sha("runs/dif_v2_s2/best.pt")[:8], "57159f93", tex_token="57159f93")
check("checkpoint hashes equal CHECKPOINT_HASHES.txt", (sha("runs/reg_v2_s1b/best.pt") == rec["runs/reg_v2_s1b/best.pt"], sha("runs/dif_v2_s2/best.pt") == rec["runs/dif_v2_s2/best.pt"]), (True, True))
check("protocol v1 sha256 prefix", sha("docs/evaluation_protocol.md")[:8], "7e44f003", tex_token="7e44f003")
check("protocol v2 sha256 prefix", sha("docs/evaluation_protocol_v2_confirmatory.md")[:8], "bb260890", tex_token="bb260890")

try:
    import torch  # noqa: F401
    from stdiff.model import SpatioTempDenoiser, count_params
    check("parameter count", count_params(SpatioTempDenoiser(base=64, diffusion=True)), 11449209, tex_token="11{,}449{,}209")
except Exception as ex:  # pragma: no cover
    print("[SKIP] parameter count (torch unavailable):", ex)
print("FAILURES:", n_fail)
