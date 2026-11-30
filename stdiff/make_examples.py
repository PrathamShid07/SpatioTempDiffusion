"""Generate the website examples with the REAL trained checkpoints and inference pipeline.

Selection rule (fixed before any prediction is looked at; metadata only, never uses model output or target error):
  * rank every TEST sample by sha256("stdiff-web-v1|" + sample_id)
  * routine examples: the 2 best-ranked samples of each test study area  (4 examples)
  * challenging example: the test sample with the LARGEST gap between the target date and its nearest usable
    context date (ties broken by rank), i.e. the hardest temporal-extrapolation case.
Everything shown (context frames, dates, reference, predictions) comes from the pipeline, not from mock-ups.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from stdiff.data import ROOT
from stdiff.ds import SampleSet, to_device
from stdiff.engine import load_predictor, x_to_refl
from stdiff.evaluate import per_sample_metrics

SALT = "stdiff-web-v1|"
SCALE = 3  # 128 px -> 384 px nearest-neighbour upscale (no interpolation of data)


def rank(sample_id: str) -> str:
    return hashlib.sha256((SALT + sample_id).encode()).hexdigest()


def select(ds: SampleSet) -> list[tuple[int, str]]:
    by_area: dict[str, list[int]] = {}
    gaps = {}
    for j, r in enumerate(ds.rows):
        by_area.setdefault(r["area_id"], []).append(j)
        a = ds.arc.areas[r["area_id"]]
        ctx = np.array(r["context_indices"])
        gaps[j] = float(np.abs(a["days"][ctx] - a["days"][r["target_index"]]).min())
    chosen: list[tuple[int, str]] = []
    for area in sorted(by_area):
        for j in sorted(by_area[area], key=lambda j: rank(ds.rows[j]["sample_id"]))[:2]:
            chosen.append((j, f"routine ({area})"))
    taken = {j for j, _ in chosen}
    hard = sorted((j for j in gaps if j not in taken), key=lambda j: (-gaps[j], rank(ds.rows[j]["sample_id"])))[0]
    chosen.append((hard, f"challenging: largest gap to nearest context ({gaps[hard]:.1f} days)"))
    return chosen


def rgb(refl: np.ndarray) -> np.ndarray:  # (4,H,W) B02,B03,B04,B08 -> true colour, stretch refl 0..0.30
    img = np.stack([refl[2], refl[1], refl[0]], -1) / 0.30
    return (np.clip(np.nan_to_num(img), 0, 1) * 255).astype(np.uint8)


def fcc(refl: np.ndarray) -> np.ndarray:  # false colour NIR,R,G, stretch 0..0.5
    img = np.stack([refl[3], refl[2], refl[1]], -1) / 0.50
    return (np.clip(np.nan_to_num(img), 0, 1) * 255).astype(np.uint8)


def heat(v: np.ndarray, vmax: float) -> np.ndarray:  # simple perceptual-ish ramp dark->yellow
    t = np.clip(v / vmax, 0, 1)[..., None]
    c0, c1, c2 = np.array([20, 20, 60]), np.array([200, 60, 120]), np.array([252, 230, 120])
    img = np.where(t < 0.5, c0 + (c1 - c0) * (t / 0.5), c1 + (c2 - c1) * ((t - 0.5) / 0.5))
    return img.astype(np.uint8)


def save(img: np.ndarray, path: Path):
    Image.fromarray(img).resize((img.shape[1] * SCALE, img.shape[0] * SCALE), Image.NEAREST).save(path, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diffusion", type=Path, required=True)
    ap.add_argument("--regression", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--members", type=int, default=6)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new --out")
    (args.out / "img").mkdir(parents=True)
    (args.out / "dl").mkdir()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ds = SampleSet("test", train=False)
    chosen = select(ds)
    pred = load_predictor(args.diffusion, device)
    sync = (lambda: torch.mps.synchronize()) if device == "mps" else (lambda: None)
    areas = {a["id"]: a for a in json.loads((ROOT / "config" / "extraction.resolved.json").read_text())["areas"]}
    # warm-up so timings exclude one-off kernel compilation
    wb = to_device(torch.utils.data.default_collate([ds.__getitem__(0)]), device)
    pred(wb, args.members, args.steps, torch.Generator(device=device).manual_seed(0)); sync()
    out = []
    for n, (j, why) in enumerate(chosen, start=1):
        r = ds.rows[j]
        a = ds.arc.areas[r["area_id"]]
        item = ds.__getitem__(j)
        batch = to_device(torch.utils.data.default_collate([item]), device)
        gen = torch.Generator(device=device).manual_seed(args.seed + j)
        sync(); t0 = time.time()
        samples, base_x = pred(batch, args.members, args.steps, gen)
        sync(); t_ens = time.time() - t0
        gen1 = torch.Generator(device=device).manual_seed(args.seed + j)
        sync(); t0 = time.time()
        pred(batch, 1, args.steps, gen1)
        sync(); t_one = time.time() - t0
        t_reg = None
        if pred.base is not None:
            sync(); t0 = time.time(); pred.base(batch, 1); sync(); t_reg = time.time() - t0
        S = x_to_refl(samples[0]).cpu().numpy()  # (S,4,H,W)
        reg = x_to_refl(base_x[0]).cpu().numpy()
        lin = x_to_refl(batch["lin"][0]).cpu().numpy()
        ref = x_to_refl(batch["tgt"][0]).cpu().numpy()
        valid = batch["tvalid"][0].cpu().numpy().astype(bool)
        mean = S.mean(0); sd = S.std(0, ddof=1).mean(0)
        panels = {"reference": ref, "linear": lin, "regression": reg, "diffusion_mean": mean, "diffusion_sample": S[0]}
        metrics = {k: per_sample_metrics(v, ref, valid) for k, v in panels.items() if k != "reference"}
        sid = f"ex{n}"
        sel = ds.context_choice(r, None)
        ctx_info = []
        for m, t in enumerate(sel):
            refl, v = ds.arc.frame(r["area_id"], t, r["y0"], r["x0"])
            save(rgb(refl), args.out / "img" / f"{sid}_ctx{m}_rgb.png"); save(fcc(refl), args.out / "img" / f"{sid}_ctx{m}_fcc.png")
            ctx_info.append({"date": a["scenes"][t]["datetime"][:10], "scene_id": a["scenes"][t]["item_id"],
                             "days_from_target": round(float(a["days"][t] - a["days"][r["target_index"]]), 1),
                             "clear_fraction": round(float(v.mean()), 3), "img": f"{sid}_ctx{m}"})
        for k, v in panels.items():
            save(rgb(v), args.out / "img" / f"{sid}_{k}_rgb.png"); save(fcc(v), args.out / "img" / f"{sid}_{k}_fcc.png")
        for k in ("linear", "regression", "diffusion_mean"):
            save(heat(np.abs(panels[k] - ref).mean(0), 0.06), args.out / "img" / f"{sid}_{k}_err.png")
        save(heat(sd, 0.03), args.out / "img" / f"{sid}_uncertainty.png")
        np.savez_compressed(args.out / "dl" / f"{sid}.npz", reference=ref, linear=lin, regression=reg, diffusion_mean=mean,
                            diffusion_samples=S, valid_mask=valid, band_order=np.array(["B02", "B03", "B04", "B08"]),
                            context_dates=np.array([c["date"] for c in ctx_info]),
                            context=np.stack([ds.arc.frame(r["area_id"], t, r["y0"], r["x0"])[0] for t in sel]),
                            units=np.array("surface reflectance (DN-1000)/10000"))
        bb = areas[r["area_id"]]
        out.append({
            "id": sid, "sample_id": r["sample_id"], "why_selected": why, "area_id": r["area_id"], "area_name": bb["name"],
            "landscape": bb["landscape"], "target_date": r["target_time"][:10], "target_scene_id": r["target_item_id"],
            "patch": {"row": r["y0"], "col": r["x0"], "size": 128},
            "context": ctx_info, "n_context_total": r["n_context"], "valid_fraction": float(valid.mean()),
            "metrics": metrics, "ensemble_spread_mean": float(sd[valid].mean()),
            "timing_seconds": {"diffusion_ensemble": t_ens, "ensemble_members": args.members, "diffusion_single_sample": t_one,
                               "regression_only": t_reg, "ddim_steps": args.steps, "device": device},
        })
        print(sid, why, {k: round(v["mae"], 4) for k, v in metrics.items()}, flush=True)
    meta = {"selection_rule": __doc__.split("Selection rule")[1].split("Everything shown")[0].strip(),
            "checkpoint": pred.ckpt, "base_checkpoint": pred.base.ckpt if pred.base else None,
            "checkpoint_sha256": hashlib.sha256(args.diffusion.read_bytes()).hexdigest(),
            "display": {"rgb": "B04,B03,B02 linear stretch reflectance 0-0.30", "false_colour": "B08,B04,B03 stretch 0-0.50",
                        "error_map": "mean abs error over bands, 0-0.06", "uncertainty": "ensemble std, 0-0.03",
                        "upscale": f"{SCALE}x nearest neighbour"},
            "members": args.members, "ddim_steps": args.steps, "seed": args.seed, "examples": out}
    (args.out / "examples.json").write_text(json.dumps(meta, indent=2))
    print("wrote", args.out / "examples.json")


if __name__ == "__main__":
    main()
