"""Train SpatioTempDiff v2 (residual conditional diffusion, or its deterministic regression ablation).

Uses the TRAIN split for gradient updates and a fixed subset of the VALIDATION split for model selection.
The test split is never read here.  Interrupt-safe (SIGINT/SIGTERM -> checkpoint), resumable.
"""
from __future__ import annotations

import argparse
import copy
import functools
import csv
import hashlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from stdiff.diffusion import Diffusion, T_TRAIN
from stdiff.ds import SampleSet, to_device
from stdiff.engine import Predictor, load_predictor, masked_mae_refl, predict_residual, reconstruct
from stdiff.model import SpatioTempDenoiser, count_params

RUNS = Path(__file__).resolve().parents[1] / "runs"
STOP = False


def _sig(*_):
    global STOP
    STOP = True


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def estimate_res_scale(ds: SampleSet, n: int = 600, base: Predictor | None = None, device="cpu") -> float:
    """std of (target - base) in model space over valid pixels of a deterministic subset. base=None: linear
    baseline (stage 1, estimated on train). With a regression base (stage 2) it is estimated on VALIDATION
    samples so it reflects out-of-sample residuals (the base is slightly over-fitted on train)."""
    sub = np.linspace(0, len(ds) - 1, n).astype(int)
    acc = []
    for j in sub:
        b = ds.__getitem__(int(j), rng=np.random.default_rng(0))
        ref = b["lin"]
        if base is not None:
            bt = to_device(torch.utils.data.default_collate([b]), device)
            ref = base(bt, 1)[0][0, 0].cpu()
        d = (b["tgt"] - ref)[:, b["tvalid"]]
        acc.append(d.flatten()[:: 7])
    return float(torch.cat(acc).std())


def _seed_worker(worker_id: int, base: int = 0):
    np.random.seed((base + worker_id) % 2**31)


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def validate(pred: Predictor, val_ds, ids, device, steps, members, bs=16):
    """Returns (MAE of ensemble mean, MAE of single sample, MAE of the base/linear) in reflectance units."""
    gen = torch.Generator(device=device).manual_seed(1234)
    m_mean, m_single, m_base = [], [], []
    for k in range(0, len(ids), bs):
        items = [val_ds.__getitem__(int(i), rng=np.random.default_rng(0)) for i in ids[k:k + bs]]
        batch = to_device(torch.utils.data.default_collate(items), device)
        out, base_x = pred(batch, members, steps, gen)
        m_mean.append(masked_mae_refl(out.mean(1), batch["tgt"], batch["tvalid"]).cpu())
        m_single.append(masked_mae_refl(out[:, 0], batch["tgt"], batch["tvalid"]).cpu())
        m_base.append(masked_mae_refl(batch["lin"], batch["tgt"], batch["tvalid"]).cpu())
    return tuple(float(torch.cat(x).mean()) for x in (m_mean, m_single, m_base))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["diffusion", "regression"], default="diffusion")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-n", type=int, default=192)
    ap.add_argument("--val-steps", type=int, default=20)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--diag", action="store_true", help="diagnostic run (tiny)")
    ap.add_argument("--base-ckpt", type=Path, default=None, help="stage 2: frozen regression checkpoint (best.pt)")
    ap.add_argument("--val-members", type=int, default=4)
    args = ap.parse_args()

    run = RUNS / args.name
    if run.exists() and not args.resume:
        sys.exit(f"{run} exists; pass --resume to continue it or choose a new --name (never overwrite)")
    run.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, _sig); signal.signal(signal.SIGTERM, _sig)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    train_ds = SampleSet("train", k=args.k, train=True)
    val_ds = SampleSet("validation", k=args.k, train=False)
    val_ids = np.random.default_rng(777).choice(len(val_ds), args.val_n, replace=False)
    cfg_path = run / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
    else:
        base_tmp = load_predictor(args.base_ckpt, device) if args.base_ckpt else None
        res_scale = estimate_res_scale(val_ds if base_tmp else train_ds, base=base_tmp, device=device)
        del base_tmp
        manifests = Path(__file__).resolve().parents[1] / "data/planetary_computer/manifests"
        cfg = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "base_ckpt": str(args.base_ckpt) if args.base_ckpt else None,
               "base_ckpt_sha256": sha(args.base_ckpt) if args.base_ckpt else None, "res_scale": res_scale, "device": device, "code_hash": code_hash(),
               "manifest_sha256": {n: sha(manifests / f"{n}.jsonl") for n in ("train", "validation", "test")},
               "torch": torch.__version__, "t_train": T_TRAIN, "schedule": "cosine", "prediction": "v", "min_snr_gamma": 5.0}
        cfg_path.write_text(json.dumps(cfg, indent=2))
    res_scale = cfg["res_scale"]

    diffusion = Diffusion(device) if args.mode == "diffusion" else None
    model = SpatioTempDenoiser(base=args.base, diffusion=args.mode == "diffusion").to(device)
    base_pred = load_predictor(Path(cfg["base_ckpt"]), device) if cfg.get("base_ckpt") else None
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.99))
    step, best, rng_state = 0, float("inf"), None
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print(f"resumed at step {step}", flush=True)
    print(f"mode={args.mode} params={count_params(model) / 1e6:.2f}M device={device} res_scale={res_scale:.4f}", flush=True)

    g = torch.Generator(); g.manual_seed(args.seed + step)
    loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                        persistent_workers=args.workers > 0, generator=g,
                        worker_init_fn=functools.partial(_seed_worker, base=args.seed * 1000 + step))
    logf = open(run / "train_log.csv", "a", newline=""); logw = csv.writer(logf)
    valf = open(run / "val_log.csv", "a", newline=""); valw = csv.writer(valf)
    if step == 0:
        logw.writerow(["step", "loss", "lr", "grad_norm", "sec_per_step"]); valw.writerow(["step", "val_mae_model", "val_mae_linear", "ratio", "val_mae_single_sample"])
    t_start, t_last, skipped = time.time(), time.time(), 0
    model.train()
    done = False
    while not done:
        for batch in loader:
            if STOP or step >= args.steps or (args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes):
                done = True
                break
            lr = args.lr * min(1.0, (step + 1) / args.warmup) * (0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))) * 0.95 + 0.05)
            for pg in opt.param_groups:
                pg["lr"] = lr
            b = to_device(batch, device)
            if base_pred is not None:  # stage 2: residual is taken w.r.t. the frozen regression prediction
                b["lin"] = base_pred(b, 1)[0][:, 0]
            r0 = (b["tgt"] - b["lin"]) / res_scale  # scaled residual target
            mask = b["tvalid"].unsqueeze(1).float()
            if diffusion is not None:
                t = torch.randint(0, T_TRAIN, (r0.shape[0],), device=device)
                noise = torch.randn_like(r0)
                x_t = diffusion.q_sample(r0, t, noise)
                pred = model(x_t, t.float(), b["lin"], b["kind1h"], b["ctx"], b["ctx_valid"], b["meta"])
                w = diffusion.weight(t).view(-1, 1, 1, 1)
                loss = (w * (pred - diffusion.v_target(r0, t, noise)).pow(2) * mask).sum() / (mask.sum() * 4 + 1e-6)
            else:
                pred = predict_residual(model, b, None, 0)
                loss = ((pred - r0).abs() * mask).sum() / (mask.sum() * 4 + 1e-6)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}: {loss.item()} (aborting, checkpoint untouched)")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                if skipped > 20:
                    raise RuntimeError("too many non-finite gradients")
                continue
            opt.step()
            step += 1
            d = min(0.999, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            if step % 25 == 0:
                now = time.time()
                logw.writerow([step, f"{loss.item():.5f}", f"{lr:.2e}", f"{gn.item():.3f}", f"{(now - t_last) / 25:.3f}"]); logf.flush()
                t_last = now
                if step % 100 == 0:
                    print(f"step {step} loss {loss.item():.4f} gn {gn.item():.2f} {(time.time() - t_start) / 60:.1f}min", flush=True)
            if step % args.val_every == 0 or step == args.steps:
                ema_pred = Predictor(ema, cfg, device, base_pred)
                M = args.val_members if args.mode == "diffusion" else 1
                vm, v1, vl = validate(ema_pred, val_ds, val_ids, device, args.val_steps, M)
                valw.writerow([step, f"{vm:.5f}", f"{vl:.5f}", f"{vm / vl:.4f}", f"{v1:.5f}"]); valf.flush()
                print(f"[val] step {step}: ens-mean MAE {vm:.5f} (single {v1:.5f}) vs linear {vl:.5f} (ratio {vm / vl:.3f})", flush=True)
                if vm < best:
                    best = vm
                    atomic_save({"ema": ema.state_dict(), "step": step, "val_mae": vm, "config": cfg}, run / "best.pt")
            if step % args.ckpt_every == 0:
                atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                             "step": step, "best": best, "config": cfg}, run / "last.pt")
    atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                 "step": step, "best": best, "config": cfg}, run / "last.pt")
    print(f"stopped at step {step} (best val MAE {best:.5f}); skipped_nonfinite={skipped}", flush=True)


if __name__ == "__main__":
    main()
