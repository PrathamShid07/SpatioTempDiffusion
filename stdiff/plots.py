"""Figures for the report/website, generated from real logs and evaluation summaries."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"linear": "#8a8f98", "persistence": "#c9b79c", "regression": "#2a9d8f", "diffusion_single": "#e9a23b", "diffusion_mean": "#3a6ea5"}
LABEL = {"linear": "Linear interpolation", "persistence": "Persistence", "regression": "Regression base",
         "diffusion_single": "Diffusion (1 sample)", "diffusion_mean": "Diffusion (ensemble mean)"}


def _rows(path: Path):
    with open(path) as f:
        return list(csv.DictReader(f))


def smooth(x, k=15):
    x = np.asarray(x, float)
    if len(x) < k:
        return x
    c = np.convolve(x, np.ones(k) / k, mode="valid")
    return np.concatenate([x[: k - 1], c])


def training_curves(runs: dict[str, Path], out: Path, linear_val: float | None = None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for name, run in runs.items():
        tr = _rows(run / "train_log.csv")
        va = _rows(run / "val_log.csv")
        axes[0].plot([int(r["step"]) for r in tr], smooth([float(r["loss"]) for r in tr]), label=name, lw=1.4)
        axes[1].plot([int(r["step"]) for r in va], [float(r["val_mae_model"]) for r in va], marker="o", ms=3, label=name, lw=1.4)
        if "val_mae_single_sample" in va[0]:
            axes[1].plot([int(r["step"]) for r in va], [float(r["val_mae_single_sample"]) for r in va], ls=":", lw=1.2,
                         label=f"{name} (single sample)")
        line = axes[1].lines[-2] if "val_mae_single_sample" in va[0] else axes[1].lines[-1]
        axes[1].axhline(float(va[0]["val_mae_linear"]), color=line.get_color(), ls="--", lw=0.9, alpha=0.7,
                        label=f"linear on {name}'s validation subset")
    axes[0].set_title("Training loss (smoothed)", fontsize=10); axes[0].set_xlabel("step")
    axes[1].set_title("Validation MAE (reflectance, fixed validation subsets)", fontsize=10); axes[1].set_xlabel("step")
    for a in axes:
        a.grid(alpha=0.25); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def results_bars(summary: dict, out: Path):
    methods = [m for m in COL if m in summary["methods"]]
    areas = sorted(summary["strata"]["area"])
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        vals = [summary["strata"]["area"][a][m] for a in areas] + [summary["methods"][m]["mae"]]
        ax.bar(np.arange(len(vals)) + i * w, vals, w, color=COL[m], label=LABEL[m])
    ax.set_xticks(np.arange(len(areas) + 1) + 0.4 - w / 2)
    ax.set_xticklabels(areas + ["all test"], fontsize=8)
    ax.set_ylabel("MAE (reflectance)"); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7, ncol=2)
    ax.set_title("Held-out test MAE by study area (lower is better)", fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    training_curves({kv.split("=")[0]: Path(kv.split("=")[1]) for kv in a.runs}, a.out / "training_curves.png")
    if a.summary:
        results_bars(json.loads(a.summary.read_text()), a.out / "test_mae_by_area.png")


if __name__ == "__main__":
    main()
