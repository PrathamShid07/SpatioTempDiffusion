"""B2 (exploratory, dev splits only): how much of the linear-interpolation error is low-frequency (acquisition-level)?
Oracle corrections use the target and are NOT achievable predictors; they bound what offset-type corrections could do."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "experiments/scripts")
from common import *
pd.set_option("display.width", 200)
out = {}
rows = []
for split in ("train", "validation"):
    ds = SampleSet(split, train=False)
    tg = np.load(ROOT / "data/ml_cache" / f"{split}_target.npy", mmap_mode="r")
    ln = np.load(ROOT / "data/ml_cache" / f"{split}_linear.npy", mmap_mode="r")
    for i, r in enumerate(ds.rows):
        _, v = ds.arc.frame(r["area_id"], r["target_index"], r["y0"], r["x0"])
        t = np.clip(tg[i].astype(np.float32), 0, .4); l = np.clip(ln[i].astype(np.float32), 0, .4)
        res_ = (t - l)[:, v]
        e0 = np.abs(res_).mean()
        pm = res_.mean(1, keepdims=True)                              # per-band patch-mean offset (oracle)
        e1 = np.abs(res_ - pm).mean()
        med = np.median(res_, axis=1, keepdims=True)
        e1m = np.abs(res_ - med).mean()
        # 4x4 grid of 32px block means (oracle smooth field)
        rr = (t - l); blk = np.zeros_like(rr)
        for by in range(4):
            for bx in range(4):
                sl = (slice(None), slice(by * 32, by * 32 + 32), slice(bx * 32, bx * 32 + 32))
                vv = v[sl[1], sl[2]]
                if vv.any():
                    blk[sl] = rr[sl][:, vv].mean(1)[:, None, None]
        e2 = np.abs(rr - blk)[:, v].mean()
        rows.append(dict(split=split, area=r["area_id"], date=r["target_time"][:10], pid=r["patch_id"], mae0=e0, mae_patchmean=e1, mae_patchmedian=e1m, mae_block32=e2,
                         off=pm[:, 0].tolist()))
d = pd.DataFrame(rows)
g = d.groupby("area")[["mae0", "mae_patchmean", "mae_patchmedian", "mae_block32"]].mean()
g["patchmean_reduction%"] = (1 - g.mae_patchmean / g.mae0) * 100
g["block32_reduction%"] = (1 - g.mae_block32 / g.mae0) * 100
print(g.round(4))
# date-level share: variance of patch-mean offsets explained by the date (area,date) mean offset
offs = np.stack(d.off.values)                                       # (N,4)
d["o_b04"] = offs[:, 2]
share = {}
for a, x in d.groupby("area"):
    dm = x.groupby("date").o_b04.transform("mean")
    share[a] = float(1 - ((x.o_b04 - dm) ** 2).sum() / ((x.o_b04 - x.o_b04.mean()) ** 2).sum())
print("share of patch-offset (B04) variance that is date-level (shared by 25 patches):", {k: round(v, 3) for k, v in share.items()})
g.assign(date_level_share_B04=pd.Series(share)).to_csv(RES / "B2_oracle_lowfreq.csv")
d.drop(columns=["off"]).assign(**{f"off_{b}": offs[:, k] for k, b in enumerate(["B02", "B03", "B04", "B08"])}).to_csv(RES / "B2_patch_offsets.csv", index=False)
