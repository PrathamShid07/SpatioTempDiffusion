"""B3 (exploratory, dev splits only): which inputs does the registered regression model rely on?
Each ablation replaces one input group at inference time; large degradation => reliance. Compared with the unablated model and linear."""
import sys, json
import numpy as np, torch
sys.path.insert(0, "experiments/scripts")
from common import *
from stdiff.engine import load_predictor

pred = load_predictor(ROOT / "runs/reg_v2_s1b/best.pt", DEVICE)
rng = np.random.default_rng(0)

def run(split, stride):
    ds = SampleSet(split, train=False)
    ids = np.arange(0, len(ds), stride)
    names = ["linear", "full", "shuf_tgt_date(year+phase)", "const_tgt_date", "shuf_ctx_dt", "shuf_ctx_phase", "zero_ctx_frames", "ctx_reversed_order",
             "shuf_ctx_clear", "no_kind1h"]
    S = {n: [] for n in names}; A = []
    for k in range(0, len(ids), 32):
        sel = ids[k:k + 32]
        b0 = to_device(torch.utils.data.default_collate([ds.__getitem__(int(j), rng=None) for j in sel]), DEVICE)
        B = len(sel)
        perm = torch.randperm(B, device=DEVICE)
        def mae(x):
            return masked(x)
        def masked(x):
            e = (x_to_refl(x) - x_to_refl(b0["tgt"])).abs().mean(1)
            v = b0["tvalid"].float()
            return ((e * v).sum((1, 2)) / v.sum((1, 2))).cpu().numpy()
        def go(mod):
            b = {k_: (dict(v) if isinstance(v, dict) else v) for k_, v in b0.items()}
            mod(b)
            return masked(pred(b, 1)[0][:, 0])
        S["linear"].append(masked(b0["lin"]))
        S["full"].append(go(lambda b: None))
        def shuf_date(b): b["meta"]["tgt_year"] = b["meta"]["tgt_year"][perm]; b["meta"]["tgt_phase"] = b["meta"]["tgt_phase"][perm]
        S["shuf_tgt_date(year+phase)"].append(go(shuf_date))
        def const_date(b): b["meta"]["tgt_year"] = torch.full_like(b["meta"]["tgt_year"], float(b0["meta"]["tgt_year"].mean())); b["meta"]["tgt_phase"] = torch.full_like(b["meta"]["tgt_phase"], 0.5)
        S["const_tgt_date"].append(go(const_date))
        def shuf_dt(b): b["meta"]["ctx_dt"] = b["meta"]["ctx_dt"][perm]
        S["shuf_ctx_dt"].append(go(shuf_dt))
        def shuf_ph(b): b["meta"]["ctx_phase"] = b["meta"]["ctx_phase"][perm]
        S["shuf_ctx_phase"].append(go(shuf_ph))
        def zero_ctx(b): b["ctx"] = torch.zeros_like(b["ctx"]); b["ctx_valid"] = torch.zeros_like(b["ctx_valid"])
        S["zero_ctx_frames"].append(go(zero_ctx))
        def rev(b):
            b["ctx"] = b["ctx"].flip(1); b["ctx_valid"] = b["ctx_valid"].flip(1)
            for kk in ("ctx_dt", "ctx_phase", "ctx_clear"): b["meta"][kk] = b["meta"][kk].flip(1)
        S["ctx_reversed_order"].append(go(rev))
        def shuf_cl(b): b["meta"]["ctx_clear"] = b["meta"]["ctx_clear"][perm]
        S["shuf_ctx_clear"].append(go(shuf_cl))
        def nok(b): b["kind1h"] = torch.zeros_like(b["kind1h"]); b["kind1h"][:, 0] = 1
        S["no_kind1h"].append(go(nok))
        A += [ds.rows[int(j)]["area_id"] for j in sel]
    A = np.array(A)
    out = {}
    for a in sorted(set(A)):
        out[a] = {n: float(np.concatenate(v)[A == a].mean()) for n, v in S.items()}
    return out
res = {"validation": run("validation", 4), "train": run("train", 8)}
json.dump(res, open(RES / "B3_input_ablation.json", "w"), indent=1)
import pandas as pd
pd.set_option("display.width", 250)
for s, o in res.items():
    print(s); print(pd.DataFrame(o).round(5).to_string())
