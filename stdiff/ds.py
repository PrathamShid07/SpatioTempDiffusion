"""Torch dataset over the verified manifests + precomputed baseline cache.

Leakage rules enforced here: context frames come ONLY from the manifest's context_indices (which exclude the
target date); the target frame is used only as the training label / evaluation reference.
Context-selection rule (documented): the K context dates nearest in |time| to the target (eval, deterministic);
at training time K dates are sampled at random from the 2K nearest (augmentation).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

import s2lib
from stdiff.data import ROOT, Archive, read_jsonl, season_doy

CACHE = ROOT.parents[0] / "ml_cache"
K_CTX = 6


def to_x(refl: np.ndarray) -> np.ndarray:
    """reflectance -> model space [-1,1] (nodata/NaN -> reflectance 0.2 i.e. 0.0; masked separately)."""
    r = np.nan_to_num(refl, nan=0.5 * s2lib.REFLECTANCE_MAX)
    return s2lib.normalize_reflectance(r)


class SampleSet(Dataset):
    def __init__(self, split: str, k: int = K_CTX, train: bool = False, arc: Archive | None = None,
                 cache=CACHE, limit_ids: list[int] | None = None):
        self.split, self.k, self.train = split, k, train
        self.rows = read_jsonl(ROOT / "manifests" / f"{split}.jsonl")
        self.cache = cache
        self._arc = arc
        self._tgt = self._lin = self._kind = None
        self.ids = list(range(len(self.rows))) if limit_ids is None else list(limit_ids)

    # memory-mapped files are opened lazily so DataLoader workers never pickle large arrays
    def __getstate__(self):
        d = dict(self.__dict__); d["_arc"] = d["_tgt"] = d["_lin"] = d["_kind"] = None
        return d

    @property
    def arc(self):
        if self._arc is None:
            self._arc = Archive()
        return self._arc

    def _arrays(self):
        if self._tgt is None:
            self._tgt = np.load(self.cache / f"{self.split}_target.npy", mmap_mode="r")
            self._lin = np.load(self.cache / f"{self.split}_linear.npy", mmap_mode="r")
            self._kind = np.load(self.cache / f"{self.split}_kind.npy", mmap_mode="r")
        return self._tgt, self._lin, self._kind

    def __len__(self):
        return len(self.ids)

    def context_choice(self, r: dict, rng: np.random.Generator | None) -> list[int]:
        a = self.arc.areas[r["area_id"]]
        ctx = np.array(r["context_indices"])
        dt = a["days"][ctx] - a["days"][r["target_index"]]
        order = np.argsort(np.abs(dt), kind="stable")
        if self.train and rng is not None:
            pool = order[: min(2 * self.k, len(order))]
            pick = rng.choice(pool, size=min(self.k, len(pool)), replace=False)
        else:
            pick = order[: self.k]
        return [int(ctx[i]) for i in pick]

    def __getitem__(self, j: int, rng: np.random.Generator | None = None):
        i = self.ids[j]
        r = self.rows[i]
        a = self.arc.areas[r["area_id"]]
        rng = rng or (np.random.default_rng() if self.train else None)
        sel = self.context_choice(r, rng)
        K = self.k
        ctx = np.zeros((K, 4, 128, 128), np.float32)
        cvalid = np.zeros((K, 128, 128), bool)
        dts, phases, clears = np.zeros(K, np.float32), np.zeros(K, np.float32), np.zeros(K, np.float32)
        t_day = a["days"][r["target_index"]]
        for m, t in enumerate(sel):
            refl, valid = self.arc.frame(r["area_id"], t, r["y0"], r["x0"])
            x = to_x(refl)
            x[:, ~valid] = 0.0
            ctx[m], cvalid[m] = x, valid
            dts[m] = a["days"][t] - t_day
            phases[m] = season_doy(a["days"][t], a["lat"]) / 365.25
            clears[m] = valid.mean()
        # pad if fewer than K frames (never happens with min_context_dates >= 4 and K=6 only if n<6): zero frames
        # with valid=False and dt=0 are ignored by the attention mask
        _, tvalid = self.arc.frame(r["area_id"], r["target_index"], r["y0"], r["x0"])
        tg, ln, kd = self._arrays()
        tgt = to_x(tg[i].astype(np.float32))
        lin = to_x(ln[i].astype(np.float32))
        kind = np.asarray(kd[i])
        kind1h = np.eye(4, dtype=np.float32)[kind].transpose(2, 0, 1)
        if self.train:  # identical dihedral augmentation on every spatial tensor
            kk, flip = int(rng.integers(4)), bool(rng.integers(2))
            def aug(z):
                z = np.rot90(z, kk, axes=(-2, -1))
                return np.ascontiguousarray(z[..., ::-1] if flip else z)
            tgt, lin, kind1h, ctx, cvalid, tvalid = map(aug, (tgt, lin, kind1h, ctx, cvalid, tvalid))
        meta = {
            "tgt_phase": np.float32(season_doy(t_day, a["lat"]) / 365.25),
            "tgt_year": np.float32((t_day / 365.25 - 9.0) * 500.0),
            "ctx_dt": dts, "ctx_phase": phases, "ctx_clear": clears,
        }
        out = {"tgt": tgt, "lin": lin, "kind1h": kind1h, "ctx": ctx, "ctx_valid": cvalid, "tvalid": tvalid,
               "idx": np.int64(i)}
        out = {k: torch.from_numpy(np.asarray(v)) for k, v in out.items()}
        out["meta"] = {k: torch.from_numpy(np.asarray(v)) for k, v in meta.items()}
        return out


def to_device(batch: dict, dev) -> dict:
    return {k: (to_device(v, dev) if isinstance(v, dict) else v.to(dev)) for k, v in batch.items()}
