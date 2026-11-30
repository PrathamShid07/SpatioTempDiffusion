"""A4: does the [0, 0.4] clipping of the evaluation scale change the comparison? Linear vs LOO-gate (and, where available, the registered regression)
with (i) the registered clipped scale, (ii) pixels excluded where any band of the (unclipped) target exceeds 0.38, (iii) unclipped target vs linear unclipped.
Dev sites use the gate cache; the original test split uses the saved predictions of the one-time gate run (audit of the metric only)."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "experiments/scripts"); sys.path.insert(0, ".")
from common import *
from stdiff.data import Archive, read_jsonl
arc = Archive(); GC = ROOT / "experiments" / "cache" / "gate_cache"
rows_out = []
def run(split, gate_get, stride):
    rows = read_jsonl(ROOT / "data/planetary_computer/manifests" / f"{split}.jsonl")
    l = np.load(ROOT / "data/ml_cache" / f"{split}_linear.npy", mmap_mode="r"); t = np.load(ROOT / "data/ml_cache" / f"{split}_target.npy", mmap_mode="r")
    for i in range(0, len(rows), stride):
        r = rows[i]
        _, tv = arc.frame(r["area_id"], r["target_index"], r["y0"], r["x0"])
        tu = t[i].astype(np.float32); lu = l[i].astype(np.float32); g = gate_get(i, r).astype(np.float32)
        tc, lc = np.clip(tu, 0, .4), np.clip(lu, 0, .4)
        sat = (tu > 0.38).any(0)
        m2 = tv & ~sat
        rec = dict(split=split, area=r["area_id"], frac_sat=float((tv & sat).sum() / tv.sum()),
                   lin_clip=np.abs(lc - tc)[:, tv].mean(), gate_clip=np.abs(g - tc)[:, tv].mean(),
                   lin_nosat=np.abs(lc - tc)[:, m2].mean() if m2.sum() > 100 else np.nan, gate_nosat=np.abs(g - tc)[:, m2].mean() if m2.sum() > 100 else np.nan,
                   lin_unclip=np.abs(lu - tu)[:, tv].mean(), gate_vs_unclipped_target=np.abs(g - tu)[:, tv].mean())
        rows_out.append(rec)
gcache = {s: np.load(GC / f"{s}_linear.npy", mmap_mode="r") for s in ("validation", "train")}
for s in ("validation", "train"):
    run(s, lambda i, r, s=s: np.clip(gcache[s][i], 0, .4), 4)
pt = np.load(RES / "C5_test_final" / "predictions.npz")
rows_t = read_jsonl(ROOT / "data/planetary_computer/manifests/test.jsonl")
run("test", lambda i, r: pt[r["sample_id"]], 4)
d = pd.DataFrame(rows_out)
g = d.groupby(["split", "area"]).mean(numeric_only=True)
g["ratio_clip"] = g.gate_clip / g.lin_clip; g["ratio_nosat"] = g.gate_nosat / g.lin_nosat; g["ratio_unclipped_target"] = g.gate_vs_unclipped_target / g.lin_unclip
pd.set_option("display.width", 250); print(g[["frac_sat", "lin_clip", "gate_clip", "ratio_clip", "ratio_nosat", "ratio_unclipped_target"]].round(4).to_string())
g.to_csv(RES / "A4_clipping_sensitivity.csv")
