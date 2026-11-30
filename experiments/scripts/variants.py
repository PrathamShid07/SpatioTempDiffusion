"""Model / loss variants for the follow-up experiments.  v0 is the project's registered stage-1 regression recipe, unchanged
(imports the original network and prediction code); other variants add exactly one documented change each."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
from stdiff.engine import predict_residual  # noqa: E402
from stdiff.model import SpatioTempDenoiser  # noqa: E402


class V0:
    """Registered regression recipe: residual to linear, masked L1, nothing else."""
    name = "v0"

    def __init__(self, device, **opts):
        self.device, self.opts = device, opts

    def make_dataset(self, split, train):
        return SampleSet(split, k=6, train=train)

    def build_model(self):
        return SpatioTempDenoiser(base=64, diffusion=False)

    def _resid(self, model, b):
        return predict_residual(model, b, None, 0)

    def loss(self, model, b, res_scale):
        r0 = (b["tgt"] - b["lin"]) / res_scale
        mask = b["tvalid"].unsqueeze(1).float()
        pred = self._resid(model, b)
        return ((pred - r0).abs() * mask).sum() / (mask.sum() * 4 + 1e-6)

    @torch.no_grad()
    def predict(self, model, b, res_scale):
        model.eval()
        return (b["lin"] + res_scale * self._resid(model, b)).clamp(-1, 1)


class V1(V0):
    """Same network and loss as v0 (identical parameter count); absolute-date inputs are replaced by constants so that only
    *relative* time (ctx_dt, |ctx_dt|, ctx clear fraction) reaches the network.
      date=none   : tgt_year, tgt_phase, ctx_phase -> constants      (v1a)
      date=season : tgt_year -> constant; season phases kept          (v1s)"""
    name = "v1"

    def _resid(self, model, b):
        mode = self.opts.get("date", "none")
        m = dict(b["meta"])
        m["tgt_year"] = torch.zeros_like(m["tgt_year"])
        if mode == "none":
            m["tgt_phase"] = torch.zeros_like(m["tgt_phase"]); m["ctx_phase"] = torch.zeros_like(m["ctx_phase"])
        b = {**b, "meta": m}
        return super()._resid(model, b)


GATE_CACHE = ROOT / "experiments" / "cache" / "gate_cache"


class VG(V1):
    """Residual network on top of the LOO-gate baseline: identical network/loss/schedule to v1 (relative-time-only inputs), but
    the baseline `lin` fed to the network and added back to the output is the LOO-gate prediction (experiments/cache/gate_cache).
    `orig_lin_cache` lets the evaluation also score the project's original linear interpolation on the same samples."""
    name = "vg"
    orig_lin_cache = ROOT / "data" / "ml_cache"
    res_scale = float(__import__("os").environ.get("VG_RES_SCALE", "0.1"))

    def make_dataset(self, split, train):
        return SampleSet(split, k=6, train=train, cache=GATE_CACHE)


def build_variant(name, device, **opts):
    if name == "v0":
        return V0(device, **opts)
    if name == "v1":
        return V1(device, **opts)
    if name == "vg":
        return VG(device, **opts)
    raise KeyError(name)
