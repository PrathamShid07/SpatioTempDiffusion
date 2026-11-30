"""EXP-F: derived caches for the confirmatory areas (new files only; nothing existing is touched).
  * data/ml_cache/patches/confirm_XX/rRRcCC_{opt,mask}.npy       (same layout/semantics as the original patch cache)
  * data/planetary_computer_confirm_ml_cache/test_{target,linear,kind}.npy + test_index.json  (same as stdiff.precompute_baseline)
Run: .venv-model/bin/python experiments/scripts/f0_build_confirm_cache.py
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stdiff.data import Archive, PATCH, PATCH_CACHE, read_jsonl, linear_interp

CROOT = ROOT / "data" / "planetary_computer_confirm"
COUT = ROOT / "data" / "planetary_computer_confirm_ml_cache"
arc = Archive(CROOT)
assert all(a.startswith("confirm_") for a in arc.areas), arc.areas.keys()
# 1. patch cache
for aid, a in arc.areas.items():
    T, _, H, W = a["opt"].shape
    d = PATCH_CACHE / aid
    d.mkdir(parents=True, exist_ok=True)
    for py in range(H // PATCH):
        for px in range(W // PATCH):
            f = d / f"r{py:02d}c{px:02d}"
            if (d / f"r{py:02d}c{px:02d}_mask.npy").exists():
                continue
            y0, x0 = py * PATCH, px * PATCH
            np.save(f"{f}_opt.npy", np.ascontiguousarray(a["opt"][:, :, y0:y0 + PATCH, x0:x0 + PATCH]))
            np.save(f"{f}_mask.npy", np.ascontiguousarray(a["mask"][:, y0:y0 + PATCH, x0:x0 + PATCH]))
    print("patch cache", aid, T, flush=True)
# 2. baseline cache (identical algorithm to stdiff.precompute_baseline; fill constants identical)
COUT.mkdir(exist_ok=True)
fill = np.array([0.10, 0.12, 0.13, 0.25], np.float32)
rows = read_jsonl(CROOT / "manifests" / "test.jsonl")
N = len(rows)
tgt = np.lib.format.open_memmap(COUT / "test_target.npy", "w+", np.float16, (N, 4, 128, 128))
lin = np.lib.format.open_memmap(COUT / "test_linear.npy", "w+", np.float16, (N, 4, 128, 128))
kind = np.lib.format.open_memmap(COUT / "test_kind.npy", "w+", np.uint8, (N, 128, 128))
t0 = time.time()
for i, r in enumerate(rows):
    a = arc.areas[r["area_id"]]
    ctx = r["context_indices"]
    assert r["target_index"] not in ctx
    refl, valid = zip(*(arc.frame(r["area_id"], t, r["y0"], r["x0"]) for t in ctx))
    pred, k = linear_interp(np.stack(refl), np.stack(valid), a["days"][ctx], a["days"][r["target_index"]], fill)
    tr, tv = arc.frame(r["area_id"], r["target_index"], r["y0"], r["x0"])
    tgt[i] = tr.astype(np.float16); lin[i] = pred.astype(np.float16); kind[i] = k
    if i % 1000 == 0:
        print(f"baseline {i}/{N} {time.time() - t0:.0f}s", flush=True)
for arr in (tgt, lin, kind):
    arr.flush()
(COUT / "test_index.json").write_text(json.dumps([r["sample_id"] for r in rows]))
print("done", N)
