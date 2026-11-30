"""Shared prediction code used by training, evaluation and the website inference script."""
from __future__ import annotations

import torch

import s2lib
from stdiff.diffusion import Diffusion

RMAX = s2lib.REFLECTANCE_MAX


def x_to_refl(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(-1, 1) + 1.0) * 0.5 * RMAX


def predict_residual(model, batch: dict, diffusion: Diffusion | None, steps: int, generator=None):
    """Return the scaled-residual estimate r_hat (B,4,H,W) (model space units / res_scale)."""
    lin, kind1h, ctx, cvalid, meta = batch["lin"], batch["kind1h"], batch["ctx"], batch["ctx_valid"], batch["meta"]
    B = lin.shape[0]
    if diffusion is None:  # regression variant
        zeros = torch.zeros_like(lin)
        return model(zeros, torch.zeros(B, device=lin.device), lin, kind1h, ctx, cvalid, meta)

    def fn(x_t, t):
        return model(x_t, t, lin, kind1h, ctx, cvalid, meta)

    return diffusion.ddim(fn, lin.shape, lin.device, steps=steps, generator=generator)


def reconstruct(model, batch: dict, diffusion, steps: int, res_scale: float, generator=None) -> torch.Tensor:
    """Predicted target in model space [-1,1]: clip(lin + res_scale * r_hat)."""
    r = predict_residual(model, batch, diffusion, steps, generator)
    return (batch["lin"] + res_scale * r).clamp(-1, 1)


def masked_mae_refl(pred_x: torch.Tensor, tgt_x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-sample MAE in reflectance units over valid target pixels. valid (B,H,W) bool."""
    err = (x_to_refl(pred_x) - x_to_refl(tgt_x)).abs().mean(1)  # mean over bands (B,H,W)
    v = valid.float()
    return (err * v).sum((1, 2)) / v.sum((1, 2)).clamp(min=1)


class Predictor:
    """Chains an optional frozen base (regression) model with the main model.

    mode 'regression': x_hat = clip(lin + s * f(ctx))            (deterministic, 1 member)
    mode 'diffusion' : base_x = base prediction if a base exists else the linear baseline;
                       x_hat = clip(base_x + s * DDIM-sample)      (S members, stochastic)
    Returns model-space predictions (B,S,4,H,W) and the base prediction actually used (B,4,H,W)."""

    def __init__(self, model, cfg: dict, device, base: "Predictor | None" = None):
        self.model, self.cfg, self.device, self.base = model, cfg, device, base
        self.diffusion = Diffusion(device) if cfg["mode"] == "diffusion" else None
        self.res_scale = cfg["res_scale"]

    @torch.no_grad()
    def __call__(self, batch: dict, members: int = 1, steps: int = 25, generator=None):
        if self.base is not None:
            base_x = self.base(batch, 1)[0][:, 0]
        else:
            base_x = batch["lin"]
        b = dict(batch); b["lin"] = base_x
        if self.diffusion is None:
            return reconstruct(self.model, b, None, 0, self.res_scale).unsqueeze(1), base_x
        S = members
        rep = {k: (v.repeat_interleave(S, 0) if not isinstance(v, dict) else {a: c.repeat_interleave(S, 0) for a, c in v.items()})
               for k, v in b.items()}
        out = reconstruct(self.model, rep, self.diffusion, steps, self.res_scale, generator)
        return out.view(-1, S, *out.shape[1:]), base_x


def load_predictor(path, device, _depth: int = 0) -> Predictor:
    from pathlib import Path
    from stdiff.model import SpatioTempDenoiser
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = SpatioTempDenoiser(base=cfg["base"], diffusion=cfg["mode"] == "diffusion").to(device)
    model.load_state_dict(ck["ema"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base = load_predictor(Path(cfg["base_ckpt"]), device, _depth + 1) if cfg.get("base_ckpt") else None
    pr = Predictor(model, cfg, device, base)
    pr.ckpt = {"path": str(path), "step": ck["step"], "val_mae": ck.get("val_mae")}
    return pr
