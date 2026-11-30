"""Figures for the follow-up report/website (read from result JSON/CSV only)."""
import json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "experiments/scripts"); sys.path.insert(0, ".")
from common import RES, ROOT, AREA_NAME
OUTS = [ROOT / "docs" / "figures", ROOT / "website" / "assets"]
C = {"linear": "#6b6b6b", "gate": "#2a78d6", "nn": "#eb6834", "alt": "#1baf7a"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "figure.dpi": 140})
def save(fig, name):
    for o in OUTS: fig.savefig(o / name, bbox_inches="tight")
    plt.close(fig)

# 1. per-area gain forest (confirm + test): gate vs linear, with registered regression point
fc, ft = json.load(open(RES / "FINAL_confirm.json")), json.load(open(RES / "FINAL_test.json"))
rows = []
for tag, f in (("C", fc), ("T", ft)):
    for a, v in f["per_area"].items():
        rows.append((f"{tag}:{a}", v["linear_minus_gate"]["mean_mae_reduction"], *v["linear_minus_gate"]["ci95"], (v["mae_linear"] - v["mae_regression"]), v["n"]))
    p = f["paired"]["linear_minus_loo_gate"]; rows.append((f"{tag}:ALL", p["mean_mae_reduction"], *p["ci95"], f["methods"]["all_samples"]["linear"]["mae"] - f["methods"]["all_samples"]["regression"]["mae"], f["n_samples"]))
names = {"C:confirm_01": "Iowa corn belt", "C:confirm_02": "Po valley", "C:confirm_03": "N. China plain", "C:confirm_04": "California C. Valley", "C:confirm_05": "São Paulo cane",
         "C:confirm_06": "Lincolnshire (n=238)", "C:confirm_07": "Black Forest (n=242)", "C:confirm_08": "Madrid peri-urban", "T:study_area_01": "Punjab (test)", "T:study_area_02": "Flevoland (test)",
         "C:ALL": "ALL confirmatory", "T:ALL": "ALL original test"}
fig, ax = plt.subplots(figsize=(7.6, 5.2)); y = np.arange(len(rows))[::-1]
for yi, (k, m, lo, hi, reg, n) in zip(y, rows):
    bold = k.endswith("ALL")
    ax.plot([lo * 1e3, hi * 1e3], [yi, yi], color=C["gate"], lw=3 if bold else 2, solid_capstyle="round")
    ax.plot(m * 1e3, yi, "o", color=C["gate"], ms=8 if bold else 6, mec="white", mew=1.2)
    ax.plot(reg * 1e3, yi, "D", color=C["nn"], ms=5, mec="white", mew=1)
ax.axvline(0, color="k", lw=1); ax.set_yticks(y); ax.set_yticklabels([names[r[0]] for r in rows]); ax.set_xlabel("MAE gain over linear interpolation (×10⁻³ reflectance; right = better)")
ax.plot([], [], "o", color=C["gate"], label="LOO-gate (95 % cluster-bootstrap CI)"); ax.plot([], [], "D", color=C["nn"], label="registered regression net (point)"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8)
ax.set_title("Gain vs linear: new areas (C) and original test sites (T)", loc="left", fontsize=11); save(fig, "fig_followup_gain_by_area.png")

# 2. LOSO: network (existing recipe) vs gate on the six development sites
v0 = pd.concat([pd.read_csv(ROOT / "runs/loso" / f"v0__study_area_0{i}" / "heldout_samples.csv") for i in (3, 4, 5, 6, 7, 8)])
c3 = pd.read_csv(RES / "C3_adaptive_samples.csv")
sites = [f"study_area_0{i}" for i in (3, 4, 5, 6, 7, 8)]
nn = [v0[v0.area == s]["mae_a1.0"].mean() / v0[v0.area == s]["mae_a0.0"].mean() for s in sites]
gt = [c3[c3.area == s]["mae_rule_tau0.05"].mean() / c3[c3.area == s]["mae_lin"].mean() for s in sites]
fig, ax = plt.subplots(figsize=(7.6, 3.8)); x = np.arange(6); w = .38
ax.bar(x - w / 2, nn, w - .04, color=C["nn"], label="registered recipe, held-out site (network, LOSO)"); ax.bar(x + w / 2, gt, w - .04, color=C["gate"], label="LOO-gate (no training)")
ax.axhline(1, color="k", lw=1); ax.set_xticks(x); ax.set_xticklabels([AREA_NAME[s].replace(" (val)", "") for s in sites], rotation=20); ax.set_ylim(.6, 1.1)
ax.set_ylabel("MAE ratio to linear (<1 better)"); ax.legend(frameon=False, loc="upper left", fontsize=8); ax.set_title("Development sites: leave-one-site-out", loc="left", fontsize=11); save(fig, "fig_followup_loso.png")

# 3. input ablation of the registered regression network (Phoenix, validation)
ab = json.load(open(RES / "B3_input_ablation.json"))["validation"]["study_area_05"]
keys = ["linear", "full", "shuf_tgt_date(year+phase)", "const_tgt_date", "shuf_ctx_dt", "shuf_ctx_phase", "zero_ctx_frames"]
lab = ["linear\nbaseline", "network\n(intact)", "target date\nshuffled", "target date\nconstant", "ctx time\noffsets\nshuffled", "ctx season\nphase\nshuffled", "ctx frames\nzeroed"]
fig, ax = plt.subplots(figsize=(7.6, 3.6)); vals = [ab[k] for k in keys]
ax.bar(range(len(keys)), vals, color=[C["linear"], C["nn"]] + ["#f2b49a"] * 5); ax.set_xticks(range(len(keys))); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel("Phoenix MAE (reflectance)")
for i, v in enumerate(vals): ax.text(i, v + .0003, f"{v:.4f}", ha="center", fontsize=8)
ax.set_title("Inference-time ablation of the registered regression network (validation site)", loc="left", fontsize=10); save(fig, "fig_followup_ablation.png")

# 4. coverage by area: gate (frozen conformal) vs diffusion nominal (confirm subset only overall)
cov = fc["gate_uncertainty"]["coverage_by_area"]; covt = ft["gate_uncertainty"]["coverage_by_area"]
labs = [names["C:" + k] for k in cov] + [names["T:" + k] for k in covt]; vals = list(cov.values()) + list(covt.values())
fig, ax = plt.subplots(figsize=(7.6, 3.6)); ax.bar(range(len(vals)), vals, color=[C["gate"]] * len(cov) + ["#8db6e8"] * len(covt))
ax.axhline(.9, color="k", lw=1, ls="--"); ax.set_ylim(.5, 1); ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, rotation=35, ha="right", fontsize=8); ax.set_ylabel("empirical coverage of 90 % interval")
dc = fc.get("diffusion_calibration", {}).get("coverage90_gaussian_nominal"); 
if dc: ax.axhline(dc, color=C["nn"], lw=1.5); ax.text(-.4, dc - .035, f"registered diffusion nominal-90 % interval (C subset): {dc:.2f}", ha="left", color=C["nn"], fontsize=8, bbox=dict(fc="white", ec="none", pad=1.5))
ax.set_title("LOO-gate frozen 90 % intervals: coverage per area (dashed = target)", loc="left", fontsize=10); save(fig, "fig_followup_coverage.png")
print("ok")
