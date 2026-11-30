"""E2: development-derived rescaling of the registered diffusion ensemble's interval. On the VALIDATION subset used in E1 (every 50th sample, Phoenix, S=6, 25 DDIM steps,
seed 11) collect z = |y - ensemble mean| / ensemble std on valid pixels and take k90 = its 0.9 quantile; the rescaled interval is mean +/- k90 * std. Optionally evaluates
coverage of k in {1.645, k90} on another root's subset (the protocol-v2 comparison; k is NOT re-estimated there).
  e2_diffusion_zfactor.py --calibrate
  e2_diffusion_zfactor.py --apply data/planetary_computer_confirm --stride 9 --k <k90>"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import stdiff.data as D, stdiff.ds as DS
from stdiff.engine import load_predictor
ap = argparse.ArgumentParser(); ap.add_argument("--calibrate", action="store_true"); ap.add_argument("--apply"); ap.add_argument("--stride", type=int, default=9); ap.add_argument("--k", type=float)
a = ap.parse_args()
pred = load_predictor(ROOT / "runs/dif_v2_s2/best.pt", DEVICE)
if a.calibrate:
    ds = SampleSet("validation", train=False); ids = np.arange(0, len(ds), 50); gen = torch.Generator(device=DEVICE).manual_seed(11); zs = []
    for k in range(0, len(ids), 8):
        b = to_device(torch.utils.data.default_collate([ds.__getitem__(int(j), rng=None) for j in ids[k:k + 8]]), DEVICE)
        out, _ = pred(b, 6, 25, gen); s = x_to_refl(out).cpu().numpy(); t = x_to_refl(b["tgt"]).cpu().numpy(); v = b["tvalid"].cpu().numpy().astype(bool)
        for i in range(len(s)):
            sd = s[i].std(0, ddof=1)[:, v[i]]; zs.append((np.abs(t[i][:, v[i]] - s[i].mean(0)[:, v[i]]) / np.maximum(sd, 1e-6)).ravel()[::5])
    z = np.concatenate(zs); k90 = float(np.quantile(z, 0.9))
    json.dump({"k90": k90, "n_z": int(z.size), "source": "validation (Phoenix) every 50th sample, S=6, 25 steps, seed 11"}, open(RES / "E2_diffusion_k90.json", "w"))
    print("k90 =", k90, "(Gaussian nominal 1.645)")
else:
    root = ROOT / a.apply; cache = root.parent / (root.name + "_ml_cache"); DS.ROOT = root
    ds = DS.SampleSet("test", train=False, arc=D.Archive(root), cache=cache); ids = np.arange(0, len(ds), a.stride); gen = torch.Generator(device=DEVICE).manual_seed(2024)
    cov = {"nominal": [], "rescaled": []}; wid = {"nominal": [], "rescaled": []}; area = []
    for k in range(0, len(ids), 8):
        sel = ids[k:k + 8]; b = to_device(torch.utils.data.default_collate([ds.__getitem__(int(j), rng=None) for j in sel]), DEVICE)
        out, _ = pred(b, 6, 25, gen); s = x_to_refl(out).cpu().numpy(); t = x_to_refl(b["tgt"]).cpu().numpy(); v = b["tvalid"].cpu().numpy().astype(bool)
        for i in range(len(s)):
            sd = s[i].std(0, ddof=1); m = s[i].mean(0); err = np.abs(t[i] - m)
            for nm, kk in (("nominal", 1.645), ("rescaled", a.k)):
                cov[nm].append(float((err <= kk * sd)[:, v[i]].mean())); wid[nm].append(float(2 * kk * sd[:, v[i]].mean()))
            area.append(ds.rows[int(sel[i])]["area_id"])
    area = np.array(area)
    res = {nm: {"coverage": float(np.mean(cov[nm])), "mean_width": float(np.mean(wid[nm])), "coverage_by_area": {x: float(np.mean(np.array(cov[nm])[area == x])) for x in sorted(set(area))}} for nm in cov}
    res.update({"k": a.k, "n": int(len(area)), "root": a.apply})
    json.dump(res, open(RES / f"E2_diffusion_scaled_{Path(a.apply).name}.json", "w"), indent=1); print(json.dumps(res, indent=1))
