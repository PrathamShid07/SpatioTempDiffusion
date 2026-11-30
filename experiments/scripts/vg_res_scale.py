"""std of (target - gate) in model space over valid pixels of a deterministic subset of TRAIN-site samples (same recipe as stdiff.train.estimate_res_scale)."""
import sys, numpy as np, torch
sys.path.insert(0, "experiments/scripts")
from common import *
from variants import GATE_CACHE
ds = SampleSet("train", k=6, train=False, cache=GATE_CACHE)
sub = np.linspace(0, len(ds) - 1, 600).astype(int)
acc = []
for j in sub:
    b = ds.__getitem__(int(j), rng=np.random.default_rng(0))
    d = (b["tgt"] - b["lin"])[:, b["tvalid"]]
    acc.append(d.flatten()[::7])
print(float(torch.cat(acc).std()))
