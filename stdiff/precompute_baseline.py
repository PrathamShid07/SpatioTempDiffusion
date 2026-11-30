"""Precompute the per-pixel linear temporal interpolation baseline (and target) for every manifest sample.

Outputs go to a NEW directory (default data/ml_cache): for each split
  {split}_target.npy   float16 (N,4,128,128) target reflectance (clear_eroded target, no nodata by construction)
  {split}_linear.npy   float16 (N,4,128,128) linear-interpolation prediction (reflectance)
  {split}_kind.npy     uint8   (N,128,128)   0 both sides, 1 before only, 2 after only, 3 no valid context
and an index file {split}_index.json listing sample ids in the same order.
The baseline uses ONLY context_indices from the manifest (target date excluded by construction).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from stdiff.data import ROOT, Archive, linear_interp, read_jsonl

FILL = None  # per-band train-median fill, computed once from the train targets' area medians


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT.parents[0] / "ml_cache")
    ap.add_argument("--splits", nargs="*", default=["train", "validation", "test"])
    args = ap.parse_args()
    for split in args.splits:
        if (args.out / f"{split}_target.npy").exists():
            raise FileExistsError(f"{args.out}/{split}_* already exist; choose a new --out (never overwrite)")
    args.out.mkdir(parents=True, exist_ok=True)
    arc = Archive()
    fill = np.array([0.10, 0.12, 0.13, 0.25], np.float32)  # global fallback reflectance (used for kind==3 only)
    for split in args.splits:
        rows = read_jsonl(ROOT / "manifests" / f"{split}.jsonl")
        N = len(rows)
        tgt = np.lib.format.open_memmap(args.out / f"{split}_target.npy", "w+", np.float16, (N, 4, 128, 128))
        lin = np.lib.format.open_memmap(args.out / f"{split}_linear.npy", "w+", np.float16, (N, 4, 128, 128))
        kind = np.lib.format.open_memmap(args.out / f"{split}_kind.npy", "w+", np.uint8, (N, 128, 128))
        t0 = time.time()
        for i, r in enumerate(rows):
            a = arc.areas[r["area_id"]]
            y0, x0 = r["y0"], r["x0"]
            ctx = r["context_indices"]
            assert r["target_index"] not in ctx
            refl, valid = zip(*(arc.frame(r["area_id"], t, y0, x0) for t in ctx))
            pred, k = linear_interp(np.stack(refl), np.stack(valid), a["days"][ctx], a["days"][r["target_index"]], fill)
            tr, tv = arc.frame(r["area_id"], r["target_index"], y0, x0)
            tgt[i] = tr.astype(np.float16); lin[i] = pred.astype(np.float16); kind[i] = k
            if i % 1000 == 0:
                print(f"{split} {i}/{N} ({time.time() - t0:.0f}s)", flush=True)
        for arr in (tgt, lin, kind):
            arr.flush()
        (args.out / f"{split}_index.json").write_text(json.dumps([r["sample_id"] for r in rows]))
        print(f"{split}: done {N} in {time.time() - t0:.0f}s; kind fractions "
              f"{[round(float((kind == v).mean()), 4) for v in range(4)]}")


if __name__ == "__main__":
    main()
