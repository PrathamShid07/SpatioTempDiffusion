"""Shared helpers for the follow-up research experiments (read-only use of the project's data and checkpoints)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stdiff.ds import SampleSet, to_device  # noqa: E402,F401
from stdiff.engine import x_to_refl  # noqa: E402,F401

FEAT = ROOT / "experiments" / "cache"
RES = ROOT / "experiments" / "results"
RES.mkdir(parents=True, exist_ok=True)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
AREAS = [f"study_area_0{i}" for i in range(1, 9)]
AREA_NAME = {"study_area_01": "Punjab (test)", "study_area_02": "Flevoland (test)", "study_area_03": "Balaton",
             "study_area_04": "Berlin", "study_area_05": "Phoenix (val)", "study_area_06": "Landes forest",
             "study_area_07": "Nile delta", "study_area_08": "Pampas"}

GAP_EDGES = [1.5, 3.5, 5.5, 10.5, 15.5]            # bins: <=1, 2-3, 4-5, 6-10, 11-15, >15 days  (pixel-level nearest valid side)
GAP_LABELS = ["<=1d", "2-3d", "4-5d", "6-10d", "11-15d", ">15d", "none"]
BND_EDGES = [5.5, 10.5, 20.5]
BND_LABELS = ["<=5px", "6-10px", "11-20px", ">20px"]
CHG_EDGES = [0.01, 0.02, 0.04, 0.08]
CHG_LABELS = ["<0.01", "0.01-0.02", "0.02-0.04", "0.04-0.08", ">0.08"]
ERR_EDGES = [0.005, 0.01, 0.02, 0.04]
ERR_LABELS = ["<0.005", "0.005-0.01", "0.01-0.02", "0.02-0.04", ">0.04"]
KIND_LABELS = ["both", "before-only", "after-only", "none"]


def load_feats(split: str):
    return {k: np.load(FEAT / f"{split}_{k}.npy", mmap_mode="r") for k in ("gb", "ga", "db", "da", "chg")}


def batch_features(f, ids):
    """Return per-pixel category maps (B,H,W) int for the given sample ids."""
    ids = np.asarray(ids)
    gb, ga = f["gb"][ids].astype(np.int16), f["ga"][ids].astype(np.int16)
    db, da = f["db"][ids].astype(np.int16), f["da"][ids].astype(np.int16)
    chg = f["chg"][ids].astype(np.float32)
    gap = np.minimum(np.where(gb == 255, 999, gb), np.where(ga == 255, 999, ga)).astype(np.float32)
    gapc = np.where(gap > 900, len(GAP_EDGES) + 1, np.digitize(gap, GAP_EDGES))
    both = (gb != 255) & (ga != 255)
    dmin = np.where(both, np.minimum(db, da), np.where(gb != 255, db, da))
    bndc = np.digitize(dmin, BND_EDGES)
    chgc = np.digitize(chg, CHG_EDGES)
    kind = np.where(both, 0, np.where(gb != 255, 1, np.where(ga != 255, 2, 3)))
    gsum = np.where(both, gb + ga, 0)
    return {"gap": gapc, "bnd": bndc, "chg": chgc, "kind": kind, "gapdays": gap, "chgval": chg, "both": both,
            "gb": gb, "ga": ga}


class Acc:
    """Accumulate masked per-pixel error sums by (area, category) for several methods."""

    def __init__(self, methods, cats: dict[str, int]):
        self.methods = list(methods)
        self.S = {c: {} for c in cats}
        self.cats = cats

    def add(self, area: str, cat: str, cid: np.ndarray, valid: np.ndarray, errs: dict[str, np.ndarray], extra: dict | None = None):
        n = self.cats[cat]
        key = area
        if key not in self.S[cat]:
            self.S[cat][key] = {"n": np.zeros(n)}
            for m in self.methods:
                self.S[cat][key][f"ae_{m}"] = np.zeros(n); self.S[cat][key][f"se_{m}"] = np.zeros(n)
            for e in (extra or {}):
                self.S[cat][key][e] = np.zeros(n)
        s = self.S[cat][key]
        c = cid[valid]
        s["n"] += np.bincount(c, minlength=n)
        for m in self.methods:
            e = errs[m][valid]
            s[f"ae_{m}"] += np.bincount(c, weights=e, minlength=n)
            s[f"se_{m}"] += np.bincount(c, weights=e ** 2, minlength=n)
        for k, v in (extra or {}).items():
            s[k] += np.bincount(c, weights=v[valid], minlength=n)

    def table(self, cat, labels, areas=None, combine=False):
        out = {}
        groups = {a: [a] for a in self.S[cat]} if not combine else {"all": list(self.S[cat])}
        for g, aa in groups.items():
            if areas and g not in areas and not combine:
                continue
            tot = {}
            for a in aa:
                for k, v in self.S[cat][a].items():
                    tot[k] = tot.get(k, 0) + v
            rows = {}
            for i, lab in enumerate(labels):
                n = tot["n"][i]
                if n == 0:
                    continue
                rows[lab] = {"n_px": int(n), **{k[3:] + ("_mae" if k.startswith("ae_") else "_rmse2"): float(tot[k][i] / n) for k in tot if k.startswith("ae_")},
                             **{k: float(tot[k][i] / n) for k in tot if not k.startswith(("ae_", "se_", "n"))}}
                for m in self.methods:
                    rows[lab][f"{m}_rmse"] = float(np.sqrt(tot[f"se_{m}"][i] / n))
            out[g] = rows
        return out


def collate(ds: SampleSet, ids):
    items = [ds.__getitem__(int(j), rng=None) for j in ids]
    return torch.utils.data.default_collate(items)
