"""SpatioTempDiff v2 network: sequence-aware conditional residual denoiser (about 10-15 M parameters).

Ideas transferred from DiffusionSat (see docs/diffusionsat_analysis.md):
  * numeric metadata -> per-scalar sinusoidal embedding -> separate MLPs -> summed (sat_unet.py)
  * target metadata enters the denoiser's time embedding; per-frame (context) metadata enters a per-frame
    encoder (controlnet_3d.py: cond_metadata is embedded per frame)
  * context frames are processed per frame, mixed over time by attention, and injected through
    zero-initialised convolutions (3D ControlNet with temporal transformer + zero convs)
  * v-prediction, min-SNR weighting, DDIM sampler (train_*.py / paper A.1)
Deliberate differences: no pretrained weights, no VAE (pixel space, 4 bands), residual w.r.t. the linear
temporal-interpolation baseline, periodic (Fourier) day-of-year embedding, no raw lon/lat.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal(x: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """x (...,) -> (..., dim) classic transformer/DDPM sinusoidal features."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = x.float().unsqueeze(-1) * freqs
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


def fourier_periodic(phase: torch.Tensor, n_harm: int = 4) -> torch.Tensor:
    """phase in [0,1) (e.g. season day-of-year / 365.25) -> (..., 2*n_harm) periodic features."""
    k = torch.arange(1, n_harm + 1, device=phase.device, dtype=torch.float32)
    ang = 2 * math.pi * phase.float().unsqueeze(-1) * k
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


def zero_(m: nn.Module) -> nn.Module:
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class MetaEmbed(nn.Module):
    """DiffusionSat-style: each numeric scalar gets its own sinusoidal embedding + MLP; outputs are summed.
    Periodic quantities (season phase) use Fourier features instead of a raw sinusoid."""

    def __init__(self, n_scalar: int, n_periodic: int, dim: int, sin_dim: int = 64):
        super().__init__()
        self.sin_dim = sin_dim
        self.scalar_mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(sin_dim, dim), nn.SiLU(), nn.Linear(dim, dim)) for _ in range(n_scalar)])
        self.periodic_mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(8, dim), nn.SiLU(), nn.Linear(dim, dim)) for _ in range(n_periodic)])

    def forward(self, scalars: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
        """scalars (B,n_scalar) pre-scaled to O(1..1000); phases (B,n_periodic) in [0,1)."""
        out = 0
        for i, mlp in enumerate(self.scalar_mlps):
            out = out + mlp(sinusoidal(scalars[:, i], self.sin_dim))
        for i, mlp in enumerate(self.periodic_mlps):
            out = out + mlp(fourier_periodic(phases[:, i]))
        return out


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.e = nn.Linear(emb, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.e(emb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class SelfAttn(nn.Module):
    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.n, self.qkv, self.o, self.h = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads

    def forward(self, x):
        b, c, hh, ww = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(b, 3, self.h, c // self.h, hh * ww).permute(1, 0, 2, 4, 3)
        a = F.scaled_dot_product_attention(q, k, v)  # (b,h,hw,c/h)
        return x + self.o(a.permute(0, 1, 3, 2).reshape(b, c, hh, ww))


class FrameEncoder(nn.Module):
    """Shared per-frame encoder (applied to every context frame). Emits features at 3 scales.
    Per-frame metadata embedding modulates features (FiLM)."""

    def __init__(self, cin: int, chans=(32, 64, 128), emb: int = 128):
        super().__init__()
        self.stem = nn.Conv2d(cin, chans[0], 3, stride=2, padding=1)  # 128 -> 64
        self.b0 = ResBlock(chans[0], chans[0], emb)
        self.d1 = nn.Conv2d(chans[0], chans[1], 3, stride=2, padding=1)
        self.b1 = ResBlock(chans[1], chans[1], emb)
        self.d2 = nn.Conv2d(chans[1], chans[2], 3, stride=2, padding=1)
        self.b2 = ResBlock(chans[2], chans[2], emb)
        self.logit = nn.ModuleList([nn.Conv2d(c, 1, 1) for c in chans])

    def forward(self, x, e):
        f0 = self.b0(self.stem(x), e)
        f1 = self.b1(self.d1(f0), e)
        f2 = self.b2(self.d2(f1), e)
        return [f0, f1, f2]


class ContextMixer(nn.Module):
    """Attention pooling across the K context frames, per pixel and per scale (temporal mixing).
    logit_k(p) = w(f_k(p)) + g(e_k, e_target); invalid context pixels are masked out."""

    def __init__(self, chans=(32, 64, 128), emb: int = 128):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(2 * emb, emb), nn.SiLU(), nn.Linear(emb, len(chans)))
        self.logit = nn.ModuleList([nn.Conv2d(c, 1, 1) for c in chans])

    def forward(self, feats, e_frames, e_tgt, valid):
        """feats: list over scales of (B*K,C,h,w); e_frames (B,K,emb); e_tgt (B,emb); valid (B,K,H,W)."""
        B, K = e_frames.shape[:2]
        bias = self.pair(torch.cat([e_frames, e_tgt[:, None].expand(-1, K, -1)], -1))  # (B,K,scales)
        out = []
        for s, f in enumerate(feats):
            _, C, h, w = f.shape
            lg = self.logit[s](f).view(B, K, h, w) + bias[:, :, s, None, None]
            v = F.adaptive_max_pool2d(valid.view(B * K, 1, *valid.shape[-2:]).float(), (h, w)).view(B, K, h, w) > 0.5
            lg = lg.masked_fill(~v, -1e4)
            att = lg.softmax(dim=1)  # over frames; all-invalid pixels become uniform (their features are ~0)
            out.append((att.unsqueeze(2) * f.view(B, K, C, h, w)).sum(1))
        return out


class SpatioTempDenoiser(nn.Module):
    def __init__(self, base: int = 64, emb: int = 256, ctx_emb: int = 128, mix=(1, 2, 4), diffusion: bool = True):
        super().__init__()
        self.diffusion = diffusion
        ch = [base * m for m in mix]  # 64,128,256
        fch = (32, 64, 128)
        self.t_dim = emb
        self.time_mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.tgt_meta = MetaEmbed(n_scalar=1, n_periodic=1, dim=emb)       # target: season phase + year
        self.frame_meta = MetaEmbed(n_scalar=3, n_periodic=1, dim=ctx_emb)  # ctx: dt, |dt|, clear-fraction + season
        self.tgt_meta_ctx = MetaEmbed(n_scalar=1, n_periodic=1, dim=ctx_emb)
        self.frame_enc = FrameEncoder(cin=5, chans=fch, emb=ctx_emb)
        self.mixer = ContextMixer(fch, ctx_emb)
        # input: noisy residual (4) + linear baseline (4) + baseline-kind one-hot (4) + pooled ctx level0 (32)
        self.inp = nn.Conv2d(4 + 4 + 4, ch[0], 2, stride=2)  # 2x2 patchify: U-Net runs at 64x64
        self.down = nn.ModuleList()
        c = ch[0]
        self.enc = nn.ModuleList()
        self.inject = nn.ModuleList([zero_(nn.Conv2d(fch[i], ch[i], 1)) for i in range(3)])
        for i, co in enumerate(ch):
            self.enc.append(nn.ModuleList([ResBlock(c, co, emb), ResBlock(co, co, emb)]))
            self.down.append(nn.Conv2d(co, co, 3, stride=2, padding=1) if i < len(ch) - 1 else nn.Identity())
            c = co
        self.mid = nn.ModuleList([ResBlock(ch[2], ch[2], emb), SelfAttn(ch[2]), ResBlock(ch[2], ch[2], emb)])
        self.dec = nn.ModuleList()
        self.up = nn.ModuleList()
        for i in reversed(range(len(ch))):
            self.dec.append(nn.ModuleList([ResBlock(c + ch[i], ch[i], emb), ResBlock(ch[i], ch[i], emb)]))
            self.up.append(nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity())
            c = ch[i]
        self.out = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), zero_(nn.Conv2d(ch[0], 16, 3, padding=1)), nn.PixelShuffle(2))

    # -- metadata -> embeddings -------------------------------------------------------------
    def embed(self, t, meta):
        """meta: dict with tgt_phase (B,), tgt_year (B,), ctx_dt (B,K) days, ctx_phase (B,K), ctx_clear (B,K)."""
        e_t = self.time_mlp(sinusoidal(t, self.t_dim)) if self.diffusion else 0
        e_t = e_t + self.tgt_meta(meta["tgt_year"][:, None], meta["tgt_phase"][:, None])
        B, K = meta["ctx_dt"].shape
        sc = torch.stack([meta["ctx_dt"] / 90.0 * 100.0, meta["ctx_dt"].abs() / 90.0 * 100.0,
                          meta["ctx_clear"] * 100.0], -1).view(B * K, 3)
        e_f = self.frame_meta(sc, meta["ctx_phase"].view(B * K, 1)).view(B, K, -1)
        e_tc = self.tgt_meta_ctx(meta["tgt_year"][:, None], meta["tgt_phase"][:, None])
        return e_t, e_f, e_tc

    def forward(self, x_t, t, lin, kind1h, ctx, ctx_valid, meta):
        """x_t (B,4,H,W) noisy scaled residual; t (B,) in [0,1000); lin (B,4,H,W) baseline (model space);
        kind1h (B,4,H,W); ctx (B,K,4,H,W) context frames (model space, zero where invalid); ctx_valid (B,K,H,W)."""
        B, K = ctx.shape[:2]
        e, e_f, e_tc = self.embed(t, meta)
        fin = torch.cat([ctx, ctx_valid.unsqueeze(2).to(ctx.dtype)], 2).view(B * K, 5, *ctx.shape[-2:])
        feats = self.frame_enc(fin, e_f.reshape(B * K, -1))
        p0, p1, p2 = self.mixer(feats, e_f, e_tc, ctx_valid)
        h = self.inp(torch.cat([x_t, lin, kind1h], 1))
        skips = []
        for i, (blocks, down) in enumerate(zip(self.enc, self.down)):
            h = blocks[0](h, e)
            h = h + self.inject[i]((p0, p1, p2)[i])  # zero-initialised injection of pooled context (ControlNet-style)
            h = blocks[1](h, e)
            skips.append(h)
            h = down(h)
        h = self.mid[0](h, e); h = self.mid[1](h); h = self.mid[2](h, e)
        for blocks, up, skip in zip(self.dec, self.up, reversed(skips)):
            h = torch.cat([h, skip], 1)
            for b in blocks:
                h = b(h, e)
            h = up(h)
        return self.out(h)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
