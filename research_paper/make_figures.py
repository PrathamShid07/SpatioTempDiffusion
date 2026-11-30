"""Generate the data-driven figures of the paper from existing project artifacts (read-only).

Run from anywhere:  .venv-model/bin/python research_paper/make_figures.py
Inputs  : runs/eval/test_final/per_sample.csv, experiments/results/{FINAL_test,FINAL_confirm,C5_test_final}/...,
          website/data/examples.json and website/data/dl/ex*.npz (the five fixed-rule examples)
Outputs : research_paper/figures/*.pdf
Nothing under runs/, experiments/ or data/ is modified.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "font.family": "serif", "mathtext.fontset": "cm"})
# colour-blind-safe palette (Okabe-Ito)
C = {"linear": "#000000", "regression": "#0072B2", "diffusion_mean": "#D55E00", "diffusion_single": "#E69F00", "gate": "#009E73"}
LAB = {"linear": "Linear interp.", "regression": "Regression", "diffusion_mean": "Diffusion (ens. mean)",
       "diffusion_single": "Diffusion (1 sample)", "gate": "LOO-gate"}


def save(fig, name, **kw):
    fig.savefig(OUT / f"{name}.pdf", **kw)
    import os
    if os.environ.get("PNG_PREVIEW_DIR"):  # optional low-res previews for visual checking only
        fig.savefig(Path(os.environ["PNG_PREVIEW_DIR"]) / f"{name}.png", dpi=170)


def read_csv(p: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(p)))
    out = {}
    for k in rows[0]:
        col = [r[k] for r in rows]
        try:
            out[k] = np.array(col, float)
        except ValueError:
            out[k] = np.array(col)
    return out


# ------------------------------------------------------------------ Fig: metric comparison (registered test split)
def fig_metrics():
    d = json.load(open(ROOT / "experiments/results/FINAL_test.json"))["methods"]["diffusion_subset"]
    keys = ["linear", "regression", "diffusion_mean", "diffusion_single"]
    ft = json.load(open(ROOT / "experiments/results/FINAL_test.json"))["methods"]["all_samples"]["loo_gate"]
    vals = {k: d[k] for k in keys}
    vals["gate"] = ft
    order = keys + ["gate"]
    panels = [("mae", "MAE (reflectance)", 1e3, "$\\times10^{-3}$"), ("rmse", "RMSE (reflectance)", 1e3, "$\\times10^{-3}$"),
              ("psnr_mean_of_samples", "PSNR, mean of samples (dB)", 1, ""), ("psnr_pooled_mse", "PSNR, pooled MSE (dB)", 1, "")]
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.85))
    for ax, (k, ttl, sc, unit) in zip(axs, panels):
        v = [vals[m][k] * sc for m in order]
        ax.bar(range(len(order)), v, color=[C[m] for m in order], width=0.72)
        for i, x in enumerate(v):
            ax.text(i, x, f"{x:.2f}" if sc == 1 else f"{x:.2f}", ha="center", va="bottom", fontsize=5.5)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["Lin.", "Reg.", "Diff.\nmean", "Diff.\n1 samp.", "LOO\ngate"], fontsize=5.8)
        ax.set_title(ttl + (f" {unit}" if unit else ""))
        lo, hi = min(v), max(v)
        pad = (hi - lo) * 0.25 + 1e-9
        ax.set_ylim(lo - 3 * pad if "psnr" in k else 0, hi + pad)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.4, w_pad=0.8)
    save(fig, "fig_metrics")
    plt.close(fig)


# ------------------------------------------------------------------ Fig: MAE vs nearest-context gap (post hoc, exploratory)
def fig_gap():
    d = read_csv(ROOT / "runs/eval/test_final/per_sample.csv")
    g = read_csv(ROOT / "experiments/results/C5_test_final/per_sample.csv")
    assert (d["sample_id"] == g["sample_id"]).all()
    gap = d["nearest_ctx_gap_days"]
    bins = [(0, 2.5, "$\\leq$2"), (2.5, 3.5, "3"), (3.5, 5.5, "4-5"), (5.5, 10.5, "6-10"), (10.5, 1e9, ">10")]
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    x = np.arange(len(bins))
    ns = [int(((gap > lo) & (gap <= hi)).sum()) for lo, hi, _ in bins]
    for j, (m, src, key) in enumerate([("linear", d, "linear__mae"), ("regression", d, "regression__mae"),
                                       ("diffusion_mean", d, "diffusion_mean__mae"), ("gate", g, "loo_gate__mae")]):
        y = [src[key][(gap > lo) & (gap <= hi)].mean() * 1e3 if ((gap > lo) & (gap <= hi)).any() else np.nan for lo, hi, _ in bins]
        ax.plot(x, y, "o-", color=C[m], label=LAB[m], ms=3, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b[2]}\n(n={n})" for b, n in zip(bins, ns)])
    ax.set_xlabel("Days to nearest context acquisition")
    ax.set_ylabel("MAE ($\\times10^{-3}$)")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.5, columnspacing=0.8, handletextpad=0.3)
    ax.set_ylim(top=30)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_gap")
    plt.close(fig)


# ------------------------------------------------------------------ Fig: nominal-90% interval coverage
def fig_coverage():
    ft = json.load(open(ROOT / "experiments/results/FINAL_test.json"))
    fc = json.load(open(ROOT / "experiments/results/FINAL_confirm.json"))
    e2 = json.load(open(ROOT / "experiments/results/E2_diffusion_scaled_planetary_computer_confirm.json"))
    items = [("Diff. $\\pm1.645\\sigma$\ntest\n(n=2756)", ft["diffusion_calibration"]["coverage90_gaussian_nominal"], C["diffusion_mean"]),
             ("Diff. $\\pm1.645\\sigma$\nnew areas\n(n=1187)", fc["diffusion_calibration"]["coverage90_gaussian_nominal"], C["diffusion_mean"]),
             ("Diff. $\\pm2.646\\sigma$\nnew areas\n(n=1187)", e2["rescaled"]["coverage"], C["diffusion_mean"]),
             ("LOO-gate\ntest\n(n=2756)", ft["gate_uncertainty"]["coverage90_overall"], C["gate"]),
             ("LOO-gate\nnew areas\n(n=10682)", fc["gate_uncertainty"]["coverage90_overall"], C["gate"])]
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    ax.bar(range(len(items)), [i[1] for i in items], color=[i[2] for i in items], width=0.65)
    for i, it in enumerate(items):
        ax.text(i, it[1] - 0.07, f"{it[1]:.3f}", ha="center", fontsize=6, color="w")
    ax.axhline(0.9, color="k", ls="--", lw=0.7)
    ax.text(-0.45, 0.92, "nominal 0.90", ha="left", va="bottom", fontsize=6)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([i[0] for i in items], fontsize=5.3)
    ax.set_ylabel("Empirical coverage")
    ax.set_ylim(0, 1.05)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_coverage")
    plt.close(fig)


# ------------------------------------------------------------------ Fig: temporal context-to-target formulation (real sample)
def fig_timeline():
    ex = json.load(open(ROOT / "website/data/examples.json"))["examples"][0]
    off = np.array([c["days_from_target"] for c in ex["context"]], float)
    clear = np.array([c["clear_fraction"] for c in ex["context"]], float)
    fig, ax = plt.subplots(figsize=(3.45, 1.35))
    ax.axhline(0, color="0.6", lw=0.8)
    ax.scatter(off, np.zeros_like(off), s=18 + 60 * clear, c="#0072B2", zorder=3, label="context $t_i$ (marker size: clear fraction)")
    ax.scatter([0], [0], marker="*", s=90, c="#D55E00", zorder=4, label="target $t^\\ast$ (withheld)")
    lo, hi = off[off < 0].max(), off[off > 0].min()
    ax.annotate("", xy=(hi, 0.35), xytext=(lo, 0.35), arrowprops=dict(arrowstyle="<->", lw=0.7))
    ax.text((lo + hi) / 2, 0.42, "bracketing pair used by linear interp.", ha="center", fontsize=6)
    ax.set_yticks([])
    ax.set_xlabel("Days relative to target (sample " + ex["sample_id"] + ")")
    ax.set_ylim(-0.75, 0.85)
    ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05), fontsize=5.5, handletextpad=0.2, columnspacing=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_timeline")
    plt.close(fig)


# ------------------------------------------------------------------ Fig: qualitative examples (fixed-rule, unfiltered)
def fig_visual():
    meta = json.load(open(ROOT / "website/data/examples.json"))
    n = len(meta["examples"])
    cols = ["Reference", "Linear", "Regression", "Diffusion mean", "Ensemble std"]
    fig, axs = plt.subplots(n, 5, figsize=(7.1, 1.18 * n + 0.2))

    def rgb(a):
        im = np.clip(a[[2, 1, 0]].transpose(1, 2, 0) / 0.30, 0, 1)
        return im

    for r, e in enumerate(meta["examples"]):
        z = np.load(ROOT / f"website/data/dl/{e['id']}.npz")
        valid = z["valid_mask"].astype(bool)
        ref = z["reference"]
        pan = {"Reference": ref, "Linear": z["linear"], "Regression": z["regression"], "Diffusion mean": z["diffusion_mean"]}
        mm = {"Linear": e["metrics"]["linear"]["mae"], "Regression": e["metrics"]["regression"]["mae"],
              "Diffusion mean": e["metrics"]["diffusion_mean"]["mae"]}
        for c, name in enumerate(cols[:4]):
            ax = axs[r, c]
            ax.imshow(rgb(pan[name]))
            if name in mm:
                ax.text(2, 125, f"MAE {mm[name] * 1e3:.1f}e-3", color="w", fontsize=5.5, va="bottom",
                        bbox=dict(facecolor="k", alpha=0.55, pad=0.8, lw=0))
        sd = z["diffusion_samples"].std(0, ddof=1).mean(0)
        im = axs[r, 4].imshow(np.where(valid, sd, np.nan), cmap="magma", vmin=0, vmax=0.03)
        axs[r, 0].set_ylabel(f"{e['area_name'].split('_')[0].capitalize()}\n{e['target_date']}", fontsize=5.8)
        for c in range(5):
            axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
            if r == 0:
                axs[r, c].set_title(cols[c])
    fig.tight_layout(pad=0.2, h_pad=0.2, w_pad=0.2, rect=(0, 0, 0.935, 1))
    cax = fig.add_axes([0.945, 0.12, 0.010, 0.76])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=5)
    cb.set_label("std (reflectance)", fontsize=5.5)
    save(fig, "fig_visual", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_metrics(); fig_gap(); fig_coverage(); fig_timeline(); fig_visual()
    print("figures written to", OUT)
