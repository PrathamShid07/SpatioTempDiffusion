"""Build the SpatioTempDiff temporal dataset from extracted Sentinel-2 GeoTIFFs.

  process  : per area, stack scenes by time into memory-mappable arrays + SCL-derived quality masks,
             write quality statistics and preview images.
  patches  : per-patch/per-date statistics, valid target/context selection, geographic split,
             manifests (all_samples/train/validation/test/excluded .jsonl) and reports.

Raw GeoTIFFs under raw/ are only ever read. Processed outputs are derived and refuse to overwrite
an existing populated directory unless --overwrite-processed is given.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

import s2lib

R2 = 4  # decimals kept for fractions written to JSON


def _scene_records(raw_dir: Path) -> list[dict]:
    recs = [json.loads(p.read_text()) for p in sorted(raw_dir.glob("*.json"))]
    recs.sort(key=lambda r: (r["datetime"], r["item_id"]))
    return recs


def _read_scene(raw_dir: Path, rec: dict) -> tuple[np.ndarray, np.ndarray]:
    import rasterio
    opt_name, scl_name = rec["files"]
    with rasterio.open(raw_dir / opt_name) as a:
        optical = a.read()
    with rasterio.open(raw_dir / scl_name) as b:
        scl = b.read(1)
    return optical, scl


# ----------------------------------------------------------------------------------------------
def process(cfg: dict, root: Path, only_areas: list[str] | None, overwrite: bool) -> None:
    inventory = json.loads((root / "inventory" / "scenes.json").read_text())
    quality: dict[str, Any] = {}
    for area_id, area in inventory["areas"].items():
        if only_areas and area_id not in only_areas:
            continue
        raw_dir = root / "raw" / area_id
        if not raw_dir.exists():
            continue
        recs = _scene_records(raw_dir)
        if not recs:
            continue
        grid = area["grid"]
        H, W, T = grid["height"], grid["width"], len(recs)
        out = root / "processed" / area_id
        if out.exists() and any(out.iterdir()):
            if not overwrite:
                raise FileExistsError(f"{out} already populated; pass --overwrite-processed to rebuild derived data")
            shutil.rmtree(out)
        (out / "time_series").mkdir(parents=True)
        (out / "masks").mkdir()
        (out / "previews").mkdir()

        nb = len(cfg["optical_bands"])
        opt = np.lib.format.open_memmap(out / "time_series" / "optical_dn.npy", "w+", np.uint16, (T, nb, H, W))
        scl_arr = np.lib.format.open_memmap(out / "time_series" / "scl.npy", "w+", np.uint8, (T, H, W))
        mask_arr = np.lib.format.open_memmap(out / "masks" / "quality_mask.npy", "w+", np.uint8, (T, H, W))
        rng = np.random.default_rng(0)
        samples = [[] for _ in range(nb)]
        scene_stats = []
        for t, rec in enumerate(recs):
            optical, scl = _read_scene(raw_dir, rec)
            if optical.shape != (nb, H, W) or scl.shape != (H, W):
                raise RuntimeError(f"{rec['item_id']}: shape mismatch {optical.shape} vs grid {(nb, H, W)}")
            mask = s2lib.build_quality_mask(scl, optical, cfg["mask_policy"])
            opt[t], scl_arr[t], mask_arr[t] = optical, scl, mask
            fr = {name: float(s2lib.mask_bit(mask, name).mean()) for name in s2lib.MASK_BITS}
            scene_stats.append({"index": t, "item_id": rec["item_id"], "datetime": rec["datetime"],
                                "eo_cloud_cover_tile_percent": rec["eo_cloud_cover_percent"],
                                **{f"frac_{k}": round(v, R2) for k, v in fr.items()}})
            ce = s2lib.mask_bit(mask, "clear_eroded")
            if ce.sum() > 200:
                idx = rng.choice(ce.sum(), 200, replace=False)
                for b in range(nb):
                    samples[b].append(s2lib.dn_to_reflectance(optical[b][ce][idx]))
        for arr in (opt, scl_arr, mask_arr):
            arr.flush()
        del opt, scl_arr, mask_arr

        s2lib.write_json(out / "time_series" / "scenes.json", [
            {"index": s["index"], "item_id": s["item_id"], "datetime": s["datetime"],
             "processing_baseline": r["processing_baseline"], "mgrs_tile": r["mgrs_tile"],
             "raw_files": r["files"], "assets_used": r["assets_used"]}
            for s, r in zip(scene_stats, recs)])
        s2lib.write_json(out / "time_series" / "grid.json", grid)
        s2lib.write_json(out / "time_series" / "normalization.json",
                         {**s2lib.normalization_record(), "mask_bits": s2lib.MASK_BITS,
                          "scl_classes": s2lib.SCL_NAMES, "mask_policy": cfg["mask_policy"],
                          "band_order": cfg["optical_bands"]})
        refl = {}
        for b, name in enumerate(cfg["optical_bands"]):
            v = np.concatenate(samples[b]) if samples[b] else np.array([np.nan])
            refl[name] = {f"p{q}": round(float(np.nanpercentile(v, q)), 4) for q in (0.5, 5, 50, 95, 99.5)}
        quality[area_id] = {"scenes": T, "grid": [H, W], "clear_eroded_reflectance_percentiles": refl,
                            "per_scene": scene_stats}
        _contact_sheet(cfg, out, recs, scene_stats)
        _availability_plot(out, area_id, scene_stats)
        print(f"[process] {area_id}: {T} scenes -> {out}")

    q_path = root / "reports" / "data_quality.json"
    if q_path.exists():
        old = json.loads(q_path.read_text())
        old.update(quality)
        quality = old
    s2lib.write_json(q_path, quality)


def _rgb_display(optical: np.ndarray, cfg: dict) -> np.ndarray:
    """Display stretch: linear reflectance 0..0.30 -> 0..255 (B04,B03,B02), nodata = black."""
    names = cfg["optical_bands"]
    rgb = np.stack([optical[names.index(b)] for b in ("B04", "B03", "B02")], axis=-1)
    refl = (rgb.astype(np.float32) - 1000.0) / 10000.0
    img = np.clip(refl / 0.30, 0, 1)
    img[(rgb == 0).any(axis=-1)] = 0
    return (img * 255).astype(np.uint8)


MASK_COLORS = {  # priority order, later overrides earlier
    "clear": (170, 220, 140), "clear_eroded": (40, 140, 60), "uncertain": (240, 220, 80),
    "snow_ice": (120, 220, 250), "shadow": (120, 60, 160), "cloud": (255, 255, 255), "invalid": (0, 0, 0),
}


def _mask_rgb(mask: np.ndarray) -> np.ndarray:
    img = np.full(mask.shape + (3,), 90, np.uint8)
    for name, color in MASK_COLORS.items():
        img[s2lib.mask_bit(mask, name)] = color
    return img


def _contact_sheet(cfg: dict, out: Path, recs: list[dict], stats: list[dict], n_max: int = 12) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = len(recs)
    idx = np.unique(np.linspace(0, T - 1, min(n_max, T)).round().astype(int))
    mask_arr = np.load(out / "masks" / "quality_mask.npy", mmap_mode="r")
    opt_arr = np.load(out / "time_series" / "optical_dn.npy", mmap_mode="r")
    fig, axes = plt.subplots(2, len(idx), figsize=(2.3 * len(idx), 4.9), squeeze=False)
    for j, t in enumerate(idx):
        axes[0, j].imshow(_rgb_display(np.asarray(opt_arr[t]), cfg))
        axes[1, j].imshow(_mask_rgb(np.asarray(mask_arr[t])))
        s = stats[t]
        axes[0, j].set_title(f"{s['datetime'][:10]}\nclear_er={s['frac_clear_eroded']:.2f} cld={s['frac_cloud']:.2f}", fontsize=7)
        for i in (0, 1):
            axes[i, j].axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(c) / 255) for c in MASK_COLORS.values()]
    fig.legend(handles, list(MASK_COLORS), loc="lower center", ncol=len(MASK_COLORS), fontsize=8, frameon=False)
    fig.suptitle(f"{out.name}: RGB (B04/B03/B02, linear stretch refl 0-0.30) and SCL-derived quality masks", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out / "previews" / "contact_sheet.png", dpi=90)
    plt.close(fig)


def _availability_plot(out: Path, area_id: str, stats: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from datetime import datetime

    d = [datetime.fromisoformat(s["datetime"]) for s in stats]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.bar(d, [s["frac_clear_eroded"] for s in stats], width=3, color="#2c8c3c", label="clear (eroded)")
    ax.bar(d, [s["frac_cloud"] for s in stats], width=3, bottom=[s["frac_clear_eroded"] for s in stats],
           color="#bbbbbb", label="cloud")
    ax.set_ylim(0, 1)
    ax.set_ylabel("AOI fraction")
    ax.set_title(f"{area_id}: per-acquisition clear / cloud fraction", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "previews" / "availability.png", dpi=90)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
def _patch_fractions(mask: np.ndarray, bit: str, ps: int) -> np.ndarray:
    """(T,H,W) uint8 bitfield -> (T,Py,Px) float32 fraction of pixels with the bit set per patch."""
    T, H, W = mask.shape
    out = np.zeros((T, H // ps, W // ps), np.float32)
    for t in range(T):
        b = s2lib.mask_bit(np.asarray(mask[t]), bit)
        out[t] = b.reshape(H // ps, ps, W // ps, ps).mean(axis=(1, 3))
    return out


def _patch_haze(proc: Path, mask: np.ndarray, ps: int, min_clear_obs: int = 3) -> np.ndarray:
    """Per patch/date blue-band haze excess: median over the patch's clear_eroded pixels of
    (B02 reflectance - per-pixel temporal median of B02 over all clear_eroded observations).
    SCL does not detect fog/haze, so this screens clean-target candidates. NaN = not computable."""
    opt = np.load(proc / "time_series" / "optical_dn.npy", mmap_mode="r")
    T, _, H, W = opt.shape
    out = np.full((T, H // ps, W // ps), np.nan, np.float32)
    for r0 in range(0, H, ps):
        blue = (np.asarray(opt[:, 0, r0:r0 + ps, :]).astype(np.float32) - 1000.0) / 10000.0
        ce = s2lib.mask_bit(np.asarray(mask[:, r0:r0 + ps, :]), "clear_eroded")
        blue[~ce] = np.nan
        enough = ce.sum(axis=0) >= min_clear_obs
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ref = np.nanmedian(blue, axis=0)
        ref[~enough] = np.nan
        excess = blue - ref
        for c in range(W // ps):
            blk = excess[:, :, c * ps:(c + 1) * ps].reshape(T, -1)
            valid = np.isfinite(blk)
            for t in range(T):
                if valid[t].sum() >= 0.10 * blk.shape[1]:
                    out[t, r0 // ps, c] = np.median(blk[t][valid[t]])
    return out


def _lonlat_bbox(crs: str, bounds: list[float]) -> list[float]:
    from pyproj import Transformer
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    xs, ys = zip(*[tr.transform(x, y) for x in (bounds[0], bounds[2]) for y in (bounds[1], bounds[3])])
    return [round(min(xs), 6), round(min(ys), 6), round(max(xs), 6), round(max(ys), 6)]


def _haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    (lo1, la1), (lo2, la2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def assign_splits(cfg: dict, area_ids: list[str]) -> dict[str, str]:
    counts = cfg["split"]["fractions"]
    if sum(counts.values()) != len(area_ids):
        # Pilot / partial runs: no meaningful geographic split is possible.
        return {a: "unsplit" for a in area_ids}
    rng = np.random.default_rng(int(cfg["split"]["seed"]))
    order = [area_ids[i] for i in rng.permutation(len(area_ids))]
    split, k = {}, 0
    for name in ("train", "validation", "test"):
        for a in order[k:k + counts[name]]:
            split[a] = name
        k += counts[name]
    return split


def patches(cfg: dict, root: Path, only_areas: list[str] | None) -> None:
    ps, stride = int(cfg["patch_size"]), int(cfg["patch_stride"])
    if stride != ps:
        raise ValueError("overlapping patches (stride != patch_size) are disabled: they leak across a split")
    hmax = float(cfg["max_target_haze_excess_b02"])
    tmin, cmin, kmin = cfg["target_min_clear_fraction"], cfg["context_min_valid_fraction"], cfg["min_context_dates"]
    inventory = json.loads((root / "inventory" / "scenes.json").read_text())
    area_ids = [a for a in inventory["areas"] if (root / "processed" / a / "time_series" / "scenes.json").exists()
                and (not only_areas or a in only_areas)]
    if not area_ids:
        raise RuntimeError("no processed areas; run 'process' first")
    split_of = assign_splits(cfg, area_ids)

    man = root / "manifests"
    man.mkdir(parents=True, exist_ok=True)
    samples, patch_rows, excluded = [], [], []
    area_summary: dict[str, Any] = {}
    reject_counts: dict[str, dict[str, int]] = {}

    for area_id in area_ids:
        proc = root / "processed" / area_id
        scenes = json.loads((proc / "time_series" / "scenes.json").read_text())
        grid = json.loads((proc / "time_series" / "grid.json").read_text())
        mask = np.load(proc / "masks" / "quality_mask.npy", mmap_mode="r")
        T, H, W = mask.shape
        Py, Px = H // ps, W // ps
        frac = {b: _patch_fractions(mask, b, ps) for b in ("clear", "clear_eroded", "cloud", "invalid")}
        frac["haze_b02"] = _patch_haze(proc, mask, ps)
        np.savez_compressed(proc / "time_series" / "patch_stats.npz", **frac)

        # Scene-level exclusions: acquisitions that barely cover the AOI are not usable at all.
        scene_ok = np.ones(T, bool)
        for t in range(T):
            inv = float(frac["invalid"][t].mean())
            if inv > 0.5:
                scene_ok[t] = False
                excluded.append({"level": "scene", "area_id": area_id, "index": t,
                                 "item_id": scenes[t]["item_id"], "reason": "more_than_50_percent_invalid_pixels",
                                 "invalid_fraction": round(inv, R2)})
        rc = reject_counts.setdefault(area_id, {})
        n_targets = 0
        patches_with_target = 0
        a = grid["affine"]
        for py in range(Py):
            for px in range(Px):
                pid = f"{area_id}_r{py:02d}c{px:02d}"
                left, top = a[2] + px * ps * 10.0, a[5] - py * ps * 10.0
                bounds = [left, top - ps * 10.0, left + ps * 10.0, top]
                patch_rows.append({"patch_id": pid, "area_id": area_id, "split": split_of[area_id],
                                   "row": py, "col": px, "y0": py * ps, "x0": px * ps, "size": ps,
                                   "crs": grid["crs"], "bounds_crs": bounds,
                                   "bbox_lonlat": _lonlat_bbox(grid["crs"], bounds)})
                ce, cl, iv = frac["clear_eroded"][:, py, px], frac["clear"][:, py, px], frac["invalid"][:, py, px]
                ctx_ok = scene_ok & (cl >= cmin) & (iv < 0.5)
                hz = frac["haze_b02"][:, py, px]
                haze_ok = np.isfinite(hz) & (hz <= hmax)
                tgt_ok = scene_ok & (ce >= tmin) & (iv == 0) & haze_ok
                n_here = 0
                for t in range(T):
                    if not tgt_ok[t]:
                        reason = ("scene_excluded" if not scene_ok[t] else "invalid_pixels" if iv[t] > 0
                                  else "below_clear_fraction_threshold" if ce[t] < tmin else "haze_suspected")
                        rc[reason] = rc.get(reason, 0) + 1
                        continue
                    ctx = [int(u) for u in np.flatnonzero(ctx_ok) if u != t]
                    if len(ctx) < kmin:
                        rc["too_few_context_dates"] = rc.get("too_few_context_dates", 0) + 1
                        excluded.append({"level": "target", "patch_id": pid, "index": t, "reason": "too_few_context_dates"})
                        continue
                    samples.append({
                        "sample_id": f"{pid}_t{t:04d}", "area_id": area_id, "patch_id": pid, "split": split_of[area_id],
                        "y0": py * ps, "x0": px * ps, "size": ps,
                        "target_index": t, "target_time": scenes[t]["datetime"], "target_item_id": scenes[t]["item_id"],
                        "target_clear_eroded_fraction": round(float(ce[t]), R2),
                        "context_indices": ctx, "n_context": len(ctx),
                    })
                    n_here += 1
                n_targets += n_here
                patches_with_target += n_here > 0
                if n_here == 0:
                    excluded.append({"level": "patch", "patch_id": pid, "reason": "no_valid_target_with_enough_context"})
        area_summary[area_id] = {"split": split_of[area_id], "dates": T, "scene_excluded_dates": int((~scene_ok).sum()),
                                 "patches": Py * Px, "patches_with_targets": int(patches_with_target),
                                 "target_samples": n_targets, "rejected_patch_dates_by_reason": rc}
        print(f"[patches] {area_id} ({split_of[area_id]}): {n_targets} target samples, "
              f"{patches_with_target}/{Py * Px} patches usable")

    _write_jsonl(man / "all_samples.jsonl", samples)
    for name in ("train", "validation", "test"):
        _write_jsonl(man / f"{name}.jsonl", [s for s in samples if s["split"] == name])
    _write_jsonl(man / "excluded.jsonl", excluded)
    _write_jsonl(man / "patches.jsonl", patch_rows)

    # Geographic separation between AOIs of different splits (buffer check)
    centers = {a: tuple(np.mean(np.array([[p["bbox_lonlat"][0], p["bbox_lonlat"][1]] for p in patch_rows
                                          if p["area_id"] == a] +
                                         [[p["bbox_lonlat"][2], p["bbox_lonlat"][3]] for p in patch_rows
                                          if p["area_id"] == a]), axis=0)) for a in area_ids}
    seps = [{"a": x, "b": y, "split_a": split_of[x], "split_b": split_of[y],
             "distance_km": round(_haversine_km(centers[x], centers[y]), 1)}
            for i, x in enumerate(area_ids) for y in area_ids[i + 1:] if split_of[x] != split_of[y]]
    s2lib.write_json(root / "reports" / "split_validation.json", {
        "seed": cfg["split"]["seed"], "split_unit": "study area (whole AOI)", "assignment": split_of,
        "landscape_by_area": {a["id"]: a["landscape"] for a in cfg["areas"] if a["id"] in split_of},
        "patch_policy": {"size": ps, "stride": stride, "overlap": False},
        "min_required_separation_km": cfg["split"]["min_split_separation_km"],
        "cross_split_area_distances_km": seps,
        "min_cross_split_distance_km": min((s["distance_km"] for s in seps), default=None),
        "counts": {n: {"areas": sum(1 for v in split_of.values() if v == n),
                       "samples": sum(1 for s in samples if s["split"] == n),
                       "patches_used": len({s["patch_id"] for s in samples if s["split"] == n}),
                       "dates": sum(area_summary[a]["dates"] for a in area_ids if split_of[a] == n)}
                   for n in ("train", "validation", "test", "unsplit")},
        "note": "Run validate_dataset.py for the executable leakage checks.",
    })
    s2lib.write_json(root / "reports" / "target_summary.json", {
        "config": {k: cfg[k] for k in ("patch_size", "target_min_clear_fraction", "max_target_haze_excess_b02", "context_min_valid_fraction",
                                       "min_context_dates", "mask_policy")},
        "areas": area_summary, "total_samples": len(samples)})
    print(f"[patches] total target samples: {len(samples)}")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    s2lib.atomic_write_text(path, "".join(json.dumps(r) + "\n" for r in rows))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["process", "patches"])
    p.add_argument("--config", type=Path, default=Path("config/extraction.yaml"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--areas", nargs="*")
    p.add_argument("--overwrite-processed", action="store_true")
    args = p.parse_args()
    cfg = s2lib.load_config(args.config)
    root = args.root.expanduser().resolve()
    if args.command == "process":
        process(cfg, root, args.areas, args.overwrite_processed)
    else:
        patches(cfg, root, args.areas)


if __name__ == "__main__":
    sys.exit(main())
