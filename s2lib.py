"""Shared helpers for the SpatioTempDiff Sentinel-2 pipeline (no network access in this module)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from scipy import ndimage

# --- Sentinel-2 L2A reflectance encoding -----------------------------------------------------
# Verified from product-metadata XML on Planetary Computer (BOA_QUANTIFICATION_VALUE=10000,
# BOA_ADD_OFFSET=-1000 for processing baseline >= 04.00). DN 0 is nodata.
DN_SCALE = 10000.0
DN_OFFSET = -1000.0
DN_NODATA = 0

# Display / model normalisation (documented in the dataset README and normalization.json).
REFLECTANCE_MAX = 0.4  # clip surface reflectance to [0, 0.4]; maps to model range [-1, 1]

# --- SCL classes -----------------------------------------------------------------------------
SCL_NAMES = {
    0: "no_data", 1: "saturated_or_defective", 2: "dark_area_pixels", 3: "cloud_shadows",
    4: "vegetation", 5: "not_vegetated", 6: "water", 7: "unclassified",
    8: "cloud_medium_probability", 9: "cloud_high_probability", 10: "thin_cirrus", 11: "snow_or_ice",
}

# Bit layout of the stored uint8 quality mask.
MASK_BITS = {
    "clear": 1,         # SCL in clear_classes and valid optical data
    "cloud": 2,         # SCL cloud / cirrus
    "shadow": 4,        # SCL cloud shadow
    "snow_ice": 8,
    "invalid": 16,      # SCL no-data/defective, or any optical DN == 0
    "uncertain": 32,    # SCL dark area / unclassified: never treated as a clean target
    "clear_eroded": 64, # clear AND further than dilation_px from cloud/shadow/invalid
}


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("collection", "optical_bands", "areas", "datetime", "mask_policy", "split"):
        if key not in cfg:
            raise KeyError(f"config is missing '{key}'")
    ids = [a["id"] for a in cfg["areas"]]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate area ids in config")
    for a in cfg["areas"]:
        w, s, e, n = a["bbox"]
        if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
            raise ValueError(f"{a['id']}: bbox must be [west, south, east, north] in lon/lat degrees")
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --- Atomic IO -------------------------------------------------------------------------------
def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


# --- STAC helpers ----------------------------------------------------------------------------
def parse_baseline(value: str | None) -> float:
    """'05.10' -> 5.10. Missing/invalid baselines sort lowest and are rejected by the caller."""
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1.0


def dedupe_items(items: Iterable[Any]) -> tuple[list[Any], list[dict]]:
    """Keep one item per (MGRS tile, sensing datetime): the highest processing baseline, then
    the latest item id. Reprocessed products share the sensing time but differ in baseline/id."""
    groups: dict[tuple, list[Any]] = {}
    for it in items:
        key = (it.properties.get("s2:mgrs_tile"), it.datetime.isoformat() if it.datetime else it.id)
        groups.setdefault(key, []).append(it)
    kept, dropped = [], []
    for key in sorted(groups, key=lambda k: (str(k[1]), str(k[0]))):
        ranked = sorted(
            groups[key],
            key=lambda it: (parse_baseline(it.properties.get("s2:processing_baseline")), it.id),
        )
        kept.append(ranked[-1])
        for it in ranked[:-1]:
            dropped.append({
                "item_id": it.id, "reason": "duplicate_reprocessed_product",
                "kept_item_id": ranked[-1].id,
                "baseline": it.properties.get("s2:processing_baseline"),
                "kept_baseline": ranked[-1].properties.get("s2:processing_baseline"),
            })
    return kept, dropped


def snap_window_to_native_grid(
    bbox_lonlat: list[float], crs: str, transform: list[float], patch: int, res: float = 10.0
) -> dict[str, Any]:
    """Snap a lon/lat bbox to the native pixel grid of a tile (affine = proj:transform).

    The lon/lat corners are transformed into the tile CRS (never interpreted as projected metres),
    the enclosing pixel window is computed on the native grid, then cropped about its centre to a
    multiple of ``patch``. Returns CRS bounds, shape and affine for the output grid."""
    from pyproj import Transformer

    w, s, e, n = bbox_lonlat
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = zip(*[tr.transform(lon, lat) for lon in (w, e) for lat in (s, n)])
    x0, y0 = transform[2], transform[5]  # upper-left of the tile; transform = [res,0,x0,0,-res,y0]
    if not (abs(transform[0] - res) < 1e-6 and abs(transform[4] + res) < 1e-6):
        raise ValueError(f"unexpected tile transform {transform}")
    c0 = math.floor((min(xs) - x0) / res)
    c1 = math.ceil((max(xs) - x0) / res)
    r0 = math.floor((y0 - max(ys)) / res)
    r1 = math.ceil((y0 - min(ys)) / res)
    width = ((c1 - c0) // patch) * patch
    height = ((r1 - r0) // patch) * patch
    if width < patch or height < patch:
        raise ValueError("AOI smaller than one patch")
    c0 += ((c1 - c0) - width) // 2
    r0 += ((r1 - r0) - height) // 2
    left, top = x0 + c0 * res, y0 - r0 * res
    return {
        "crs": crs, "width": width, "height": height, "resolution_m": res,
        "affine": [res, 0.0, left, 0.0, -res, top],
        "bounds_crs": [left, top - height * res, left + width * res, top],
    }


def bounds_inside(bounds: list[float], container: list[float], margin: float = 0.0) -> bool:
    return (bounds[0] >= container[0] + margin and bounds[1] >= container[1] + margin
            and bounds[2] <= container[2] - margin and bounds[3] <= container[3] - margin)


# --- Reflectance -----------------------------------------------------------------------------
def dn_to_reflectance(dn: np.ndarray) -> np.ndarray:
    """uint16 DN -> float32 surface reflectance (DN + offset) / scale. DN==0 (nodata) -> NaN.
    Values can be slightly negative/above 1; no clipping here."""
    out = (dn.astype(np.float32) + np.float32(DN_OFFSET)) / np.float32(DN_SCALE)
    out[dn == DN_NODATA] = np.nan
    return out


def normalize_reflectance(refl: np.ndarray) -> np.ndarray:
    """reflectance -> model range [-1, 1]: clip to [0, REFLECTANCE_MAX], then 2*x/max - 1.
    NaN (nodata) -> -1 (the caller must carry the validity mask separately)."""
    x = np.nan_to_num(refl, nan=0.0)
    x = np.clip(x, 0.0, REFLECTANCE_MAX)
    return (2.0 * x / REFLECTANCE_MAX - 1.0).astype(np.float32)


def denormalize_reflectance(x: np.ndarray) -> np.ndarray:
    """Inverse of normalize_reflectance (up to the [0, REFLECTANCE_MAX] clipping)."""
    return ((x + 1.0) * 0.5 * REFLECTANCE_MAX).astype(np.float32)


def normalization_record() -> dict[str, Any]:
    return {
        "stored_dtype": "uint16 digital numbers (DN), nodata=0",
        "dn_to_reflectance": "reflectance = (DN + (-1000)) / 10000   (processing baseline >= 04.00)",
        "model_normalization": f"x = 2 * clip(reflectance, 0, {REFLECTANCE_MAX}) / {REFLECTANCE_MAX} - 1",
        "model_denormalization": f"reflectance = (x + 1) / 2 * {REFLECTANCE_MAX}  (values above {REFLECTANCE_MAX} were clipped)",
        "nodata_handling": "DN==0 pixels are flagged 'invalid' in the quality mask; never use them as targets",
    }


# --- Quality masks ---------------------------------------------------------------------------
def build_quality_mask(scl: np.ndarray, optical_dn: np.ndarray, policy: dict[str, Any]) -> np.ndarray:
    """Return the uint8 bitfield (see MASK_BITS) from SCL (H,W) and optical DN (C,H,W).

    SCL is a quality indicator. Dark-area and unclassified pixels are 'uncertain' and are never
    clear. 'clear_eroded' additionally removes pixels within dilation_px of cloud/shadow/invalid
    (SCL misses cloud edges and thin cloud)."""
    invalid = np.isin(scl, policy["invalid_classes"]) | (optical_dn == DN_NODATA).any(axis=0)
    clear = np.isin(scl, policy["clear_classes"]) & ~invalid
    cloud = np.isin(scl, policy["cloud_classes"]) & ~invalid
    shadow = np.isin(scl, policy["shadow_classes"]) & ~invalid
    snow = np.isin(scl, policy["snow_ice_classes"]) & ~invalid
    uncertain = np.isin(scl, policy["uncertain_classes"]) & ~invalid
    bad = cloud | shadow | invalid
    k = int(policy["dilation_px"])
    if k > 0 and bad.any():
        bad = ndimage.binary_dilation(bad, structure=np.ones((3, 3), bool), iterations=k)
    clear_eroded = clear & ~bad
    mask = np.zeros(scl.shape, np.uint8)
    for name, arr in (("clear", clear), ("cloud", cloud), ("shadow", shadow), ("snow_ice", snow),
                      ("invalid", invalid), ("uncertain", uncertain), ("clear_eroded", clear_eroded)):
        mask[arr] |= MASK_BITS[name]
    return mask


def mask_bit(mask: np.ndarray, name: str) -> np.ndarray:
    return (mask & MASK_BITS[name]) != 0


# --- Synthetic missing-data experiments ------------------------------------------------------
def make_synthetic_mask(shape: tuple[int, int], missing_fraction: float, seed: int, blob_px: int = 16) -> np.ndarray:
    """Blobby boolean mask (True = hidden) for synthetic cloud experiments. Apply it to a COPY of a
    verified clear target and score against the untouched original; never relabel real data."""
    rng = np.random.default_rng(seed)
    noise = ndimage.gaussian_filter(rng.standard_normal(shape), sigma=blob_px / 2.0)
    thresh = np.quantile(noise, 1.0 - missing_fraction)
    return noise >= thresh


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()
