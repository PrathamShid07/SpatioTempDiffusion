"""Write the LOO-gate prediction for every sample of a split into a cache directory laid out like data/ml_cache
(`{split}_linear.npy` holds the GATE prediction; `{split}_target.npy` and `{split}_kind.npy` are symlinks to the originals), so the existing
SampleSet/network code can use the gate as its baseline without modification.  Dev splits by default; test/confirm only for the final run.
usage: c7_build_gate_cache.py --split train [--root ... --src-cache ...] --out experiments/cache/gate_cache
"""
import argparse, sys, os, time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
import s2lib
from c5_loo_gate_run import PARAMS, eval_scale, window
from stdiff.data import Archive, read_jsonl
from temporal import loo_gate


def work(job):
    root, split, aid, y0, x0, ids, out = job
    arc = Archive(root)
    rows = read_jsonl(root / "manifests" / f"{split}.jsonl")
    a = arc.areas[aid]; days = a["days"]
    opt, msk = arc._patch_arrays(aid, y0, x0)
    opt = np.asarray(opt); msk = np.asarray(msk)
    valid_all = s2lib.mask_bit(msk, "clear_eroded") & (opt != 0).all(1)
    mm = np.load(out / f"{split}_linear.npy", mmap_mode="r+")
    for i in ids:
        refl, v, d, _ = window(arc, aid, y0, x0, rows[i], valid_all, opt, days)
        pred, _, _ = loo_gate(refl, v, d, **PARAMS)
        mm[i] = eval_scale(pred).astype(np.float16)
    mm.flush()
    return len(ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "planetary_computer")
    ap.add_argument("--src-cache", type=Path, default=ROOT / "data" / "ml_cache")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "cache" / "gate_cache")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(a.root / "manifests" / f"{a.split}.jsonl")
    N = len(rows)
    tgt = a.out / f"{a.split}_linear.npy"
    if tgt.exists():
        raise SystemExit(f"{tgt} exists")
    np.lib.format.open_memmap(tgt, "w+", np.float16, (N, 4, 128, 128)).flush()
    for nm in ("target", "kind"):
        link = a.out / f"{a.split}_{nm}.npy"
        if not link.exists():
            os.symlink(a.src_cache / f"{a.split}_{nm}.npy", link)
    idx = a.out / f"{a.split}_index.json"
    if not idx.exists():
        os.symlink(a.src_cache / f"{a.split}_index.json", idx)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[(r["area_id"], r["y0"], r["x0"])].append(i)
    jobs = [(a.root, a.split, k[0], k[1], k[2], ids, a.out) for k, ids in by.items()]
    t0, done = time.time(), 0
    with Pool(a.procs) as p:
        for n in p.imap_unordered(work, jobs):
            done += n
            if done % 500 < n:
                print(f"{a.split} {done}/{N} {time.time() - t0:.0f}s", flush=True)
    print("done", a.split, N, f"{time.time() - t0:.0f}s")
