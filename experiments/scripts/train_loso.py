"""Leave-one-site-out (LOSO) training / evaluation on the six development sites (train 03,04,06,07,08 + validation 05).
The registered test sites (01, 02) are never read.

Recipe parity with stdiff.train (regression mode): same network, bs 16, AdamW(wd 1e-2, betas .9/.99), warmup 100, cosine to 5 %,
grad-clip 1, EMA 0.999 (with warm-up), masked L1 on the residual in model space / res_scale.  Only the number of steps and the
variant-specific options differ.

  python experiments/scripts/train_loso.py --variant v0 --fold study_area_05 --steps 2000
"""
from __future__ import annotations

import argparse
import copy
import csv
import functools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
from variants import build_variant  # noqa: E402

DEV_AREAS = ["study_area_03", "study_area_04", "study_area_05", "study_area_06", "study_area_07", "study_area_08"]
RES_SCALE = 0.1427699625492096     # the value used by the registered stage-1 run (std of train residuals)


def _seed_worker(worker_id: int, base: int = 0):
    np.random.seed((base + worker_id) % 2**31)


def s2lib_norm(refl):
    import s2lib
    return s2lib.normalize_reflectance(np.nan_to_num(refl, nan=0.2))


def area_ids(ds: SampleSet, areas):
    return [i for i, r in enumerate(ds.rows) if r["area_id"] in areas]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="v0")
    ap.add_argument("--fold", required=True, help="held-out development area, or 'none' to train on all six")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--opt", default="", help="variant options as k=v,k=v")
    args = ap.parse_args()
    assert args.fold in DEV_AREAS + ["none"]
    name = f"{args.variant}{('_' + args.tag) if args.tag else ''}__{args.fold}"
    run = ROOT / "runs" / "loso" / name
    if run.exists():
        sys.exit(f"{run} exists; not overwriting")
    run.mkdir(parents=True)
    train_areas = [a for a in DEV_AREAS if a != args.fold]
    opts = dict(kv.split("=") for kv in args.opt.split(",") if kv)
    V = build_variant(args.variant, DEVICE, **opts)
    global RES_SCALE
    RES_SCALE = getattr(V, "res_scale", RES_SCALE)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    sets = []
    for split in ("train", "validation"):
        ds = V.make_dataset(split, train=True)
        ds.ids = area_ids(ds, train_areas)
        if ds.ids:
            sets.append(ds)
    train_ds = ConcatDataset(sets)
    model = V.build_model().to(DEVICE)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.99))
    g = torch.Generator(); g.manual_seed(args.seed)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                        persistent_workers=args.workers > 0, generator=g,
                        worker_init_fn=functools.partial(_seed_worker, base=args.seed * 1000))
    cfg = {**vars(args), "train_areas": train_areas, "n_train": len(train_ds), "res_scale": RES_SCALE,
           "params": sum(p.numel() for p in model.parameters()), "torch": torch.__version__, "variant_opts": opts}
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    logf = open(run / "train_log.csv", "w", newline=""); logw = csv.writer(logf); logw.writerow(["step", "loss", "lr", "gn", "s_per_step"])
    print(f"[{name}] n_train={len(train_ds)} params={cfg['params'] / 1e6:.2f}M device={DEVICE}", flush=True)
    step, t0, tl = 0, time.time(), time.time()
    model.train()
    done = False
    while not done:
        for batch in loader:
            if step >= args.steps:
                done = True
                break
            lr = args.lr * min(1.0, (step + 1) / args.warmup) * (0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))) * 0.95 + 0.05)
            for pg in opt.param_groups:
                pg["lr"] = lr
            b = to_device(batch, DEVICE)
            loss = V.loss(model, b, RES_SCALE)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                opt.zero_grad(set_to_none=True); continue
            opt.step(); step += 1
            d = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            if step % 50 == 0:
                now = time.time()
                logw.writerow([step, f"{loss.item():.5f}", f"{lr:.2e}", f"{gn.item():.3f}", f"{(now - tl) / 50:.3f}"]); logf.flush(); tl = now
                if step % 250 == 0:
                    print(f"[{name}] step {step} loss {loss.item():.4f} {(time.time() - t0) / 60:.1f}min", flush=True)
    torch.save({"ema": ema.state_dict(), "step": step, "cfg": cfg}, run / "ema.pt")
    print(f"[{name}] trained {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)
    if args.no_eval or args.fold == "none":
        return
    evaluate_fold(V, ema, args.fold, run)


@torch.no_grad()
def evaluate_fold(V, ema, area, run: Path, bs: int = 32):
    """Held-out-site evaluation: stores per-sample metrics for a grid of shrinkage factors and the correction field."""
    alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rows, corr_store, ids_store = [], [], []
    for split in ("train", "validation"):
        ds = V.make_dataset(split, train=False)
        ids = area_ids(ds, [area])
        if not ids:
            continue
        for k in range(0, len(ids), bs):
            sel = ids[k:k + bs]
            batch = to_device(torch.utils.data.default_collate([ds.__getitem__(j, rng=None) for j in sel]), DEVICE)
            lin = x_to_refl(batch["lin"]); tgt = x_to_refl(batch["tgt"])
            pred_x = V.predict(ema, batch, RES_SCALE)                        # model space, B,4,H,W
            reg = x_to_refl(pred_x)
            corr = (reg - lin)
            valid = batch["tvalid"].bool()
            if hasattr(V, "orig_lin_cache"):                                  # also score the project's original linear baseline
                ol = np.load(V.orig_lin_cache / f"{split}_linear.npy", mmap_mode="r")
                olin = x_to_refl(torch.from_numpy(np.stack([s2lib_norm(ol[j].astype(np.float32)) for j in sel])).to(DEVICE))
            for i in range(len(sel)):
                v = valid[i]
                c = corr[i][:, v]; r = (tgt[i] - lin[i])[:, v]
                row = {"split": split, "idx": int(sel[i]), "sample_id": ds.rows[sel[i]]["sample_id"], "area": area,
                       "target_time": ds.rows[sel[i]]["target_time"], "npx": int(c.numel()),
                       "dot_cr": float((c * r).sum()), "dot_cc": float((c * c).sum()), "dot_rr": float((r * r).sum()),
                       "abs_corr": float(c.abs().mean())}
                if hasattr(V, "orig_lin_cache"):
                    row["mae_origlin"] = float((tgt[i] - olin[i])[:, v].abs().mean()); row["mse_origlin"] = float(((tgt[i] - olin[i])[:, v] ** 2).mean())
                for a in alphas:
                    e = (r - a * c)
                    row[f"mae_a{a:.1f}"] = float(e.abs().mean()); row[f"mse_a{a:.1f}"] = float((e ** 2).mean())
                rows.append(row)
            corr_store.append(corr.cpu().numpy().astype(np.float16)); ids_store.append(np.array([(0 if split == 'train' else 1, j) for j in sel]))
    with open(run / "heldout_samples.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    np.save(run / "heldout_corr.npy", np.concatenate(corr_store)); np.save(run / "heldout_ids.npy", np.concatenate(ids_store))
    m0 = np.mean([r["mae_a0.0"] for r in rows]); m1 = np.mean([r["mae_a1.0"] for r in rows])
    print(f"[heldout {area}] n={len(rows)} MAE linear {m0:.5f} model {m1:.5f} ratio {m1 / m0:.3f}", flush=True)


if __name__ == "__main__":
    main()
