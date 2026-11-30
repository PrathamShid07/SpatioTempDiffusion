"""Gaussian diffusion on the scaled residual r = (x_target - x_linear) / RES_SCALE (model space).

Cosine noise schedule, v-prediction, min-SNR weighting (gamma=5, as in the DiffusionSat 'snr5' checkpoints),
deterministic DDIM sampling (the sampler used in the paper, A.1)."""
from __future__ import annotations

import math

import torch

T_TRAIN = 1000


def cosine_alpha_bar(T: int = T_TRAIN, s: float = 0.008) -> torch.Tensor:
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = (f / f[0])[1:]
    ab = ab.clamp(min=1e-8)  # keeps SNR finite; terminal SNR ~ 1e-8 (effectively zero)
    return ab.float()


class Diffusion:
    def __init__(self, device, gamma: float = 5.0):
        self.ab = cosine_alpha_bar().to(device)
        self.gamma = gamma

    def q_sample(self, x0, t, noise):
        ab = self.ab[t].view(-1, 1, 1, 1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def v_target(self, x0, t, noise):
        ab = self.ab[t].view(-1, 1, 1, 1)
        return ab.sqrt() * noise - (1 - ab).sqrt() * x0

    def weight(self, t):
        ab = self.ab[t]
        snr = ab / (1 - ab)
        return torch.minimum(snr, torch.full_like(snr, self.gamma)) / (snr + 1)  # min-SNR for v-prediction

    @torch.no_grad()
    def ddim(self, model_fn, shape, device, steps: int = 20, generator=None):
        """model_fn(x_t, t_float(B,)) -> v. Returns x0 estimate (B,*shape)."""
        B = shape[0]
        x = torch.randn(shape, device=device, generator=generator)
        ts = torch.linspace(T_TRAIN - 1, 0, steps, device=device).round().long()
        for i, t in enumerate(ts):
            tt = t.repeat(B)
            v = model_fn(x, tt.float())
            ab = self.ab[t]
            x0 = ab.sqrt() * x - (1 - ab).sqrt() * v
            eps = (1 - ab).sqrt() * x + ab.sqrt() * v
            if i == len(ts) - 1:
                x = x0
            else:
                ab_n = self.ab[ts[i + 1]]
                x = ab_n.sqrt() * x0 + (1 - ab_n).sqrt() * eps
        return x
