"""B6 (dev sites, exploratory): linear vs LOO-gate errors stratified by the target pixel's SCL class (vegetation / not-vegetated / water: the only
land-cover-like labels available, weak) and by season; reads the gate cache (experiments/cache/gate_cache) so nothing is recomputed."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "experiments/scripts"); sys.path.insert(0, ".")
from common import *
from stdiff.data import Archive, read_jsonl
GC = ROOT / "experiments" / "cache" / "gate_cache"
arc = Archive()
scl = {aid: np.load(ROOT / "data/planetary_computer/processed" / aid / "time_series" / "scl.npy", mmap_mode="r") for aid in arc.areas}
names = {4: "vegetation", 5: "not_vegetated", 6: "water"}
rec = []
for split in ("validation", "train"):
    if not (GC / f"{split}_linear.npy").exists(): continue
    rows = read_jsonl(ROOT / "data/planetary_computer/manifests" / f"{split}.jsonl")
    g = np.load(GC / f"{split}_linear.npy", mmap_mode="r"); l = np.load(ROOT / "data/ml_cache" / f"{split}_linear.npy", mmap_mode="r"); t = np.load(ROOT / "data/ml_cache" / f"{split}_target.npy", mmap_mode="r")
    stride = 2 if split == "train" else 2
    for i in range(0, len(rows), stride):
        r = rows[i]
        if split == "train" and not np.any(g[i][0, :4, :4]): pass
        _, tv = arc.frame(r["area_id"], r["target_index"], r["y0"], r["x0"])
        s = np.asarray(scl[r["area_id"]][r["target_index"], r["y0"]:r["y0"] + 128, r["x0"]:r["x0"] + 128])
        tg = np.clip(t[i].astype(np.float32), 0, .4); lg = np.clip(l[i].astype(np.float32), 0, .4); gg = np.clip(g[i].astype(np.float32), 0, .4)
        for c, nm in names.items():
            m = tv & (s == c)
            if m.sum() < 50: continue
            rec.append(dict(area=r["area_id"], cls=nm, n=int(m.sum()), lin=float(np.abs(lg - tg)[:, m].mean()), gate=float(np.abs(gg - tg)[:, m].mean())))
        mo = int(r["target_time"][5:7]); season = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA"}.get(mo, "SON")
        rec.append(dict(area=r["area_id"], cls="season_" + season, n=int(tv.sum()), lin=float(np.abs(lg - tg)[:, tv].mean()), gate=float(np.abs(gg - tg)[:, tv].mean())))
d = pd.DataFrame(rec)
d["wl"] = d.lin * d.n; d["wg"] = d.gate * d.n
tab = d.groupby(["cls"]).apply(lambda x: pd.Series({"n_px": x.n.sum(), "lin": x.wl.sum() / x.n.sum(), "gate": x.wg.sum() / x.n.sum()}), include_groups=False)
tab["ratio"] = tab.gate / tab.lin; print(tab.round(4).to_string())
tab2 = d.groupby(["area", "cls"]).apply(lambda x: pd.Series({"n_px": x.n.sum(), "ratio": x.wg.sum() / x.wl.sum()}), include_groups=False).unstack("cls")["ratio"]
print(tab2.round(3).to_string()); d.to_csv(RES / "B6_scl_season_strata.csv", index=False)
