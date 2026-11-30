"""B7 (dev sites): what is left after the LOO-gate? Oracle low-frequency decomposition of the gate residual (target - gate) vs linear."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "experiments/scripts"); sys.path.insert(0, ".")
from common import *
from stdiff.data import Archive, read_jsonl
GC = ROOT / "experiments" / "cache" / "gate_cache"
arc = Archive(); rows_out = []
for split in ("validation", "train"):
    rows = read_jsonl(ROOT / "data/planetary_computer/manifests" / f"{split}.jsonl")
    g = np.load(GC / f"{split}_linear.npy", mmap_mode="r"); l = np.load(ROOT / "data/ml_cache" / f"{split}_linear.npy", mmap_mode="r"); t = np.load(ROOT / "data/ml_cache" / f"{split}_target.npy", mmap_mode="r")
    for i in range(0, len(rows), 3):
        r = rows[i]
        _, tv = arc.frame(r["area_id"], r["target_index"], r["y0"], r["x0"])
        tg = np.clip(t[i].astype(np.float32), 0, .4)
        rec = dict(area=r["area_id"], date=r["target_time"][:10])
        for nm, arr in (("lin", l), ("gate", g)):
            res = (tg - np.clip(arr[i].astype(np.float32), 0, .4))[:, tv]
            rec[f"mae_{nm}"] = np.abs(res).mean()
            rec[f"mae_{nm}_minus_patchmean"] = np.abs(res - res.mean(1, keepdims=True)).mean()
            rec[f"off_{nm}"] = np.abs(res.mean(1)).mean()
        rows_out.append(rec)
d = pd.DataFrame(rows_out)
g = d.groupby("area")[[c for c in d.columns if c not in ("area", "date")]].mean()
g["lin_offset_share%"] = (1 - g.mae_lin_minus_patchmean / g.mae_lin) * 100
g["gate_offset_share%"] = (1 - g.mae_gate_minus_patchmean / g.mae_gate) * 100
pd.set_option("display.width", 250); print(g.round(4).to_string())
print("mean |patch-mean offset| lin %.4f gate %.4f ; share of MAE removable by oracle patch offset: lin %.1f%% gate %.1f%%" % (g.off_lin.mean(), g.off_gate.mean(), g["lin_offset_share%"].mean(), g["gate_offset_share%"].mean()))
g.to_csv(RES / "B7_gate_residual_structure.csv")
