"""Dataset access for SpatioTempDiff (reads the verified Sentinel-2 dataset; never writes to it).

Radiometry: stored uint16 DN, reflectance = (DN - 1000) / 10000, DN 0 = nodata. Model space is
x = 2 * clip(refl, 0, 0.4) / 0.4 - 1  (s2lib.normalize_reflectance). Band order: B02, B03, B04, B08.
Time: days since 2015-01-01T00:00Z (float, keeps the time of day).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s2lib  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "data" / "planetary_computer"
EPOCH = datetime(2015, 1, 1, tzinfo=timezone.utc)
BANDS = ["B02", "B03", "B04", "B08"]
RMAX = s2lib.REFLECTANCE_MAX
PATCH = 128
PATCH_CACHE = ROOT.parents[0] / "ml_cache" / "patches"


def to_days(iso: str) -> float:
    return (datetime.fromisoformat(iso) - EPOCH).total_seconds() / 86400.0


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


class Archive:
    """Memory-mapped per-area time series."""

    def __init__(self, root: Path = ROOT):
        self.root = root
        self.areas: dict[str, dict] = {}
        self._pcache: dict = {}
        inv = json.loads((root / "inventory" / "scenes.json").read_text())
        for aid, a in inv["areas"].items():
            p = root / "processed" / aid
            if not (p / "time_series" / "scenes.json").exists():
                continue
            scenes = json.loads((p / "time_series" / "scenes.json").read_text())
            lon = (a["bbox"][0] + a["bbox"][2]) / 2
            lat = (a["bbox"][1] + a["bbox"][3]) / 2
            self.areas[aid] = {
                "opt": np.load(p / "time_series" / "optical_dn.npy", mmap_mode="r"),
                "mask": np.load(p / "masks" / "quality_mask.npy", mmap_mode="r"),
                "scenes": scenes,
                "days": np.array([to_days(s["datetime"]) for s in scenes]),
                "lon": lon, "lat": lat, "name": a["name"],
            }

    def _patch_arrays(self, aid: str, y0: int, x0: int):
        key = (aid, y0, x0)
        if key not in self._pcache:
            d = PATCH_CACHE / aid / f"r{y0 // PATCH:02d}c{x0 // PATCH:02d}"
            self._pcache[key] = (np.load(f"{d}_opt.npy", mmap_mode="r"), np.load(f"{d}_mask.npy", mmap_mode="r"))
        return self._pcache[key]

    def frame(self, aid: str, t: int, y0: int, x0: int, size: int = PATCH):
        """Return (refl float32 (4,s,s) NaN at nodata, clear_eroded bool (s,s)).
        Reads the contiguous patch cache when the window is a grid-aligned 128 px patch (identical values;
        verified in tests), otherwise the memory-mapped area arrays."""
        a = self.areas[aid]
        if size == PATCH and y0 % PATCH == 0 and x0 % PATCH == 0 and (PATCH_CACHE / aid).exists():
            opt, mk = self._patch_arrays(aid, y0, x0)
            dn, m = np.asarray(opt[t]), np.asarray(mk[t])
        else:
            dn = np.asarray(a["opt"][t, :, y0:y0 + size, x0:x0 + size])
            m = np.asarray(a["mask"][t, y0:y0 + size, x0:x0 + size])
        return s2lib.dn_to_reflectance(dn), s2lib.mask_bit(m, "clear_eroded")


def to_model_space(refl: np.ndarray) -> np.ndarray:
    return s2lib.normalize_reflectance(refl)


def season_doy(day: float, lat: float) -> float:
    """Day-of-year in the local *season* sense: shifted by half a year in the southern hemisphere."""
    dt = EPOCH.timestamp() + day * 86400.0
    doy = datetime.fromtimestamp(dt, tz=timezone.utc).timetuple().tm_yday
    return (doy + (182.6 if lat < 0 else 0.0)) % 365.25


def linear_interp(ctx_refl: np.ndarray, ctx_valid: np.ndarray, ctx_days: np.ndarray, target_day: float,
                  fill: np.ndarray):
    """Per-pixel temporal linear interpolation using only valid (clear_eroded) context pixels.

    ctx_refl (n,4,h,w), ctx_valid (n,h,w) bool, ctx_days (n,). For each pixel: latest valid observation
    before the target and earliest valid after it; interpolate linearly in time. One-sided pixels use
    that side (nearest-observation hold); pixels with no valid context at all use ``fill`` (4,) and are
    flagged. Returns (pred (4,h,w), kind (h,w) uint8: 0=both sides,1=before only,2=after only,3=none).
    """
    n, _, h, w = ctx_refl.shape
    order = np.argsort(ctx_days)
    t_b = np.full((h, w), -np.inf, np.float64); v_b = np.zeros((4, h, w), np.float32); has_b = np.zeros((h, w), bool)
    t_a = np.full((h, w), np.inf, np.float64); v_a = np.zeros((4, h, w), np.float32); has_a = np.zeros((h, w), bool)
    for i in order:  # ascending time: later 'before' frames overwrite earlier ones
        d = ctx_days[i]
        ok = ctx_valid[i] & np.isfinite(ctx_refl[i]).all(axis=0)
        if d < target_day:
            t_b[ok] = d; v_b[:, ok] = ctx_refl[i][:, ok]; has_b |= ok
    for i in order[::-1]:  # descending time: earlier 'after' frames overwrite later ones
        d = ctx_days[i]
        ok = ctx_valid[i] & np.isfinite(ctx_refl[i]).all(axis=0)
        if d > target_day:
            t_a[ok] = d; v_a[:, ok] = ctx_refl[i][:, ok]; has_a |= ok
    both = has_b & has_a
    w_a = np.zeros((h, w), np.float32)
    w_a[both] = ((target_day - t_b[both]) / (t_a[both] - t_b[both])).astype(np.float32)
    pred = (1 - w_a) * v_b + w_a * v_a
    pred[:, ~has_b & has_a] = v_a[:, ~has_b & has_a]
    kind = np.full((h, w), 3, np.uint8)
    kind[both] = 0; kind[has_b & ~has_a] = 1; kind[~has_b & has_a] = 2
    none = ~(has_b | has_a)
    pred[:, none] = fill[:, None]
    return pred, kind
