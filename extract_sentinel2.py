"""Sentinel-2 L2A extraction from Microsoft Planetary Computer for SpatioTempDiff.

Corrected rewrite of the original script (kept in legacy/extract_sentinel2.original.py).

  discover : search the STAC API, choose one MGRS tile per AOI, de-duplicate reprocessed products,
             write inventory/scenes.json + scene_search_report.json (no pixel data downloaded).
  extract  : download every inventoried scene (or an evenly spaced pilot subset) as native-grid
             GeoTIFFs: <scene>_optical.tif (uint16 DN, 4 bands) and <scene>_scl.tif (uint8 SCL).

Pixel values are stored UNCHANGED as digital numbers; reflectance = (DN - 1000) / 10000
(see s2lib.normalization_record). Nothing is ever written into a non-empty directory unless
--resume is given and the configuration hash matches the one that started the run.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import logging
import re
import sys
import time
import warnings
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import s2lib

LOG = logging.getLogger("extract_sentinel2")


# ----------------------------------------------------------------------------------------------
# Discovery
# ----------------------------------------------------------------------------------------------
def _tile_geometry(item) -> dict[str, Any]:
    a = item.assets["B02"].extra_fields
    code = item.properties.get("proj:code") or (
        f"EPSG:{item.properties['proj:epsg']}" if "proj:epsg" in item.properties else None)
    if code is None or "proj:bbox" not in a or "proj:transform" not in a:
        raise RuntimeError(f"{item.id}: B02 asset lacks projection metadata")
    return {"crs": code, "bbox": list(a["proj:bbox"]), "transform": list(a["proj:transform"][:6]),
            "shape": list(a["proj:shape"])}


def discover(cfg: dict, root: Path, only_areas: list[str] | None) -> dict:
    from pystac_client import Client

    client = Client.open(cfg["stac_url"])  # public catalog; assets are signed at read time
    coll = client.get_collection(cfg["collection"])  # fails clearly if the collection id is wrong
    LOG.info("collection %s OK (%s)", coll.id, coll.title)

    required = cfg["optical_bands"] + [cfg["quality_band"], "product-metadata"]
    patch = int(cfg["patch_size"])
    min_pb = s2lib.parse_baseline(cfg["min_processing_baseline"])
    inventory: dict[str, Any] = {"config_hash": s2lib.config_hash(cfg), "collection": cfg["collection"],
                                 "stac_api": cfg["stac_url"], "created_utc": _now(), "areas": {}}
    report: dict[str, Any] = {"created_utc": _now(), "areas": {}}
    items_dir = root / "inventory" / "items"

    for area in cfg["areas"]:
        if only_areas and area["id"] not in only_areas:
            continue
        rep: dict[str, Any] = {"name": area["name"], "bbox": area["bbox"]}
        report["areas"][area["id"]] = rep
        search = client.search(
            collections=[cfg["collection"]], bbox=area["bbox"], datetime=cfg["datetime"],
            query={"eo:cloud_cover": {"lt": cfg["max_scene_cloud_cover"]}},
            sortby=[{"field": "properties.datetime", "direction": "asc"}],
        )
        items = list(search.items())  # iterates every page: nothing is silently truncated
        rep["found_by_search"] = len(items)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                matched = search.matched()
            except Exception:  # noqa: BLE001 - optional server feature
                matched = None
        rep["server_reported_matches"] = matched
        if matched is not None and matched != len(items):
            raise RuntimeError(f"{area['id']}: server matched {matched} but {len(items)} items were read")
        if not items:
            raise RuntimeError(f"{area['id']}: no scenes found for bbox/date range")
        if len(items) > 5 * cfg["max_scenes_per_area"]:
            raise RuntimeError(f"{area['id']}: {len(items)} raw hits; narrow the date range")

        dropped: list[dict] = []
        usable = []
        for it in items:
            missing = [b for b in required if b not in it.assets]
            if missing:
                dropped.append({"item_id": it.id, "reason": f"missing_assets:{missing}"})
            elif s2lib.parse_baseline(it.properties.get("s2:processing_baseline")) < min_pb:
                dropped.append({"item_id": it.id, "reason": "processing_baseline_below_minimum",
                                "baseline": it.properties.get("s2:processing_baseline")})
            else:
                usable.append(it)

        # Choose the MGRS tile whose footprint fully contains the AOI (with margin) most often.
        contain: dict[str, list] = {}
        for it in usable:
            g = _tile_geometry(it)
            win = s2lib.snap_window_to_native_grid(area["bbox"], g["crs"], g["transform"], patch,
                                                   cfg["resolution_m"])
            if s2lib.bounds_inside(win["bounds_crs"], g["bbox"], margin=200.0):
                contain.setdefault(it.properties.get("s2:mgrs_tile"), []).append(it)
        if not contain:
            raise RuntimeError(f"{area['id']}: AOI is not fully inside any single MGRS tile; "
                               "move/shrink the AOI (multi-tile mosaics are intentionally unsupported)")
        tile = sorted(contain, key=lambda t: (-len(contain[t]), str(t)))[0]
        for it in usable:
            if it not in contain[tile]:
                dropped.append({"item_id": it.id, "reason": "other_or_edge_tile",
                                "tile": it.properties.get("s2:mgrs_tile")})
        chosen, dups = s2lib.dedupe_items(contain[tile])
        dropped += dups

        if len(chosen) > cfg["max_scenes_per_area"]:
            raise RuntimeError(f"{area['id']}: {len(chosen)} selected scenes > max_scenes_per_area; "
                               "narrow the request or raise the limit deliberately")
        geoms = {json.dumps(_tile_geometry(it)["crs"]) + json.dumps(_tile_geometry(it)["transform"]) for it in chosen}
        if len(geoms) != 1:
            raise RuntimeError(f"{area['id']}: scenes in tile {tile} disagree on CRS/grid origin: {geoms}")
        g = _tile_geometry(chosen[0])
        grid = s2lib.snap_window_to_native_grid(area["bbox"], g["crs"], g["transform"], patch, cfg["resolution_m"])
        grid["mgrs_tile"] = tile

        rep.update({
            "mgrs_tile": tile, "crs": g["crs"], "usable_before_tile_selection": len(usable),
            "selected_scenes": len(chosen), "dropped": dropped,
            "dropped_counts": _count_reasons(dropped),
            "grid": grid,
        })
        by_orbit: dict[str, int] = {}
        for it in chosen:
            ro = str(it.properties.get("sat:relative_orbit") or it.properties.get("s2:relative_orbit") or "?")
            by_orbit[ro] = by_orbit.get(ro, 0) + 1
        rep["scenes_by_relative_orbit"] = by_orbit

        scenes = []
        for it in chosen:
            scenes.append({
                "item_id": it.id, "datetime": it.datetime.isoformat(), "platform": it.properties.get("platform"),
                "mgrs_tile": tile, "processing_baseline": it.properties.get("s2:processing_baseline"),
                "eo_cloud_cover_percent": it.properties.get("eo:cloud_cover"),
                "nodata_pixel_percentage_tile": it.properties.get("s2:nodata_pixel_percentage"),
                "assets_used": {b: it.assets[b].href.split("?")[0]
                                for b in cfg["optical_bands"] + [cfg["quality_band"]]},
            })

        s2lib.write_json(items_dir / f"{area['id']}.json", [it.to_dict() for it in chosen])
        inventory["areas"][area["id"]] = {"name": area["name"], "bbox": area["bbox"], "grid": grid,
                                           "scenes": scenes}
        LOG.info("%s (%s): %d found, %d selected on tile %s, dropped=%s", area["id"], area["name"],
                 len(items), len(chosen), tile, rep["dropped_counts"])

    s2lib.write_json(root / "inventory" / "scenes.json", inventory)
    s2lib.write_json(root / "inventory" / "scene_search_report.json", report)
    return inventory


def _count_reasons(dropped: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for d in dropped:
        r = d["reason"].split(":")[0]
        out[r] = out.get(r, 0) + 1
    return out


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------------------------
# Extraction
# ----------------------------------------------------------------------------------------------
def _scene_stem(rec: dict) -> str:
    dt = datetime.fromisoformat(rec["datetime"]).strftime("%Y%m%dT%H%M%S")
    return f"{dt}_{re.sub(r'[^A-Za-z0-9_-]', '_', rec['item_id'])}"


def _verify_offsets(signed_item) -> dict[str, Any]:
    """Read product-metadata XML and confirm the BOA quantification/offset for this scene."""
    xml = urllib.request.urlopen(signed_item.assets["product-metadata"].href, timeout=60).read().decode()
    q = re.findall(r'<BOA_QUANTIFICATION_VALUE[^>]*>\s*([-\d.]+)\s*<', xml)
    o = re.findall(r'<BOA_ADD_OFFSET[^>]*band_id="(\d+)"[^>]*>\s*([-\d.]+)\s*<', xml)
    if not q or float(q[0]) != s2lib.DN_SCALE:
        raise RuntimeError(f"unexpected BOA quantification value: {q}")
    wanted = {"1", "2", "3", "7"}  # B02, B03, B04, B08 band ids
    offsets = {b: float(v) for b, v in o if b in wanted}
    if set(offsets) != wanted or any(v != s2lib.DN_OFFSET for v in offsets.values()):
        raise RuntimeError(f"unexpected BOA add-offsets: {offsets}")
    return {"quantification": float(q[0]), "add_offsets_B02_B03_B04_B08": offsets}


def _load_scene(cfg: dict, item, geobox):
    import odc.stac
    import planetary_computer as pc

    signed = pc.sign(item)  # fresh SAS token for every attempt (tokens expire)
    bands = cfg["optical_bands"] + [cfg["quality_band"]]
    offsets = _verify_offsets(signed)
    dtypes = {b: "uint16" for b in cfg["optical_bands"]} | {cfg["quality_band"]: "uint8"}
    ds = odc.stac.load([signed], bands=bands, geobox=geobox, groupby="id",
                       resampling="nearest",  # DN must never be blended with nodata; SCL is categorical
                       dtype=dtypes, nodata=0,  # keep integer DN; 0 = nodata (no NaN promotion)
                       fail_on_error=True, chunks=None)
    if ds.sizes["time"] != 1:
        raise RuntimeError(f"expected 1 time slice, got {ds.sizes['time']}")
    optical = np.stack([ds[b].isel(time=0).values for b in cfg["optical_bands"]])
    scl = ds[cfg["quality_band"]].isel(time=0).values
    if optical.dtype != np.uint16 or scl.dtype != np.uint8:
        raise RuntimeError(f"unexpected dtypes optical={optical.dtype} scl={scl.dtype}")
    if optical.shape[1:] != (geobox.height, geobox.width) or scl.shape != optical.shape[1:]:
        raise RuntimeError("loaded array shape differs from the output grid")
    return optical, scl, offsets


def _write_tif(path: Path, array: np.ndarray, grid: dict, descriptions: list[str], tags: dict) -> None:
    import rasterio
    from rasterio.transform import Affine

    tmp = path.with_name(path.name + ".tmp")
    a = grid["affine"]
    profile = dict(driver="GTiff", height=array.shape[1], width=array.shape[2], count=array.shape[0],
                   dtype=str(array.dtype), crs=grid["crs"], transform=Affine(a[0], a[1], a[2], a[3], a[4], a[5]),
                   nodata=0, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    if array.dtype == np.uint16:
        profile["predictor"] = 2
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(array)
        for i, d in enumerate(descriptions, start=1):
            dst.set_band_description(i, d)
        dst.update_tags(**tags)
    with rasterio.open(tmp) as chk:  # read back before publishing the file
        if not np.array_equal(chk.read(), array):
            raise RuntimeError(f"read-back mismatch for {path.name}")
    tmp.replace(path)


def _sidecar_ok(sidecar: Path, stem_dir: Path) -> bool:
    try:
        meta = json.loads(sidecar.read_text())
        return all((stem_dir / f).exists() and s2lib.sha256_file(stem_dir / f) == h
                   for f, h in meta["sha256"].items())
    except Exception:  # noqa: BLE001
        return False


def _process_scene(cfg: dict, area_id: str, grid: dict, rec: dict, item_dict: dict, raw_dir: Path) -> dict:
    import pystac
    from odc.geo.geobox import GeoBox
    from affine import Affine

    stem = _scene_stem(rec)
    sidecar = raw_dir / f"{stem}.json"
    if sidecar.exists() and _sidecar_ok(sidecar, raw_dir):
        return {"item_id": rec["item_id"], "status": "skipped_verified_existing"}

    item = pystac.Item.from_dict(item_dict)
    a = grid["affine"]
    geobox = GeoBox((grid["height"], grid["width"]), Affine(a[0], a[1], a[2], a[3], a[4], a[5]), grid["crs"])
    last: Exception | None = None
    for attempt in range(1, int(cfg["download"]["retries"]) + 1):
        try:
            optical, scl, offsets = _load_scene(cfg, item, geobox)
            break
        except Exception as exc:  # noqa: BLE001 - bounded retry, then recorded as failure
            last = exc
            LOG.warning("%s attempt %d/%d failed: %s", rec["item_id"], attempt, cfg["download"]["retries"], exc)
            time.sleep(float(cfg["download"]["backoff_seconds"]) * attempt)
    else:
        return {"item_id": rec["item_id"], "status": "failed", "error": repr(last)}

    tags = {"item_id": rec["item_id"], "datetime": rec["datetime"], "stac_collection": cfg["collection"],
            "processing_baseline": str(rec["processing_baseline"]),
            "dn_to_reflectance": "(DN - 1000) / 10000", "nodata": "0"}
    _write_tif(raw_dir / f"{stem}_optical.tif", optical, grid, list(cfg["optical_bands"]), tags)
    _write_tif(raw_dir / f"{stem}_scl.tif", scl[None], grid, [cfg["quality_band"]], tags)
    meta = {
        **{k: rec[k] for k in ("item_id", "datetime", "platform", "mgrs_tile", "processing_baseline",
                                "eo_cloud_cover_percent")},
        "area_id": area_id, "files": [f"{stem}_optical.tif", f"{stem}_scl.tif"],
        "sha256": {f"{stem}_optical.tif": s2lib.sha256_file(raw_dir / f"{stem}_optical.tif"),
                   f"{stem}_scl.tif": s2lib.sha256_file(raw_dir / f"{stem}_scl.tif")},
        "shape_optical": list(optical.shape), "nodata_fraction_any_band": float((optical == 0).any(axis=0).mean()),
        "scale_offset_verified_from_product_metadata": offsets, "extracted_utc": _now(),
        "assets_used": rec["assets_used"],
    }
    s2lib.write_json(sidecar, meta)  # written last => marks the scene complete
    return {"item_id": rec["item_id"], "status": "downloaded"}


def extract(cfg: dict, root: Path, only_areas: list[str] | None, pilot_scenes: int | None, resume: bool) -> dict:
    inv_path = root / "inventory" / "scenes.json"
    run_path = root / "reports" / "run.json"
    if root.exists() and any(root.iterdir()):
        if not resume:
            raise FileExistsError(f"{root} is not empty. Use a new directory or pass --resume.")
        old = json.loads(run_path.read_text()) if run_path.exists() else {}
        if old.get("config_hash") != s2lib.config_hash(cfg):
            raise RuntimeError("--resume refused: configuration differs from the run that created this directory")
    root.mkdir(parents=True, exist_ok=True)
    _setup_logging(root)
    s2lib.write_json(run_path, {"config_hash": s2lib.config_hash(cfg), "started_utc": _now(),
                                "pilot_scenes": pilot_scenes, "areas": only_areas})
    s2lib.write_json(root / "config" / "extraction.resolved.json", cfg)

    inventory = json.loads(inv_path.read_text()) if inv_path.exists() else discover(cfg, root, only_areas)
    summary: dict[str, Any] = {"areas": {}, "started_utc": _now()}
    failures: list[dict] = []

    for area_id, area in inventory["areas"].items():
        if only_areas and area_id not in only_areas:
            continue
        item_dicts = {d["id"]: d for d in json.loads((root / "inventory" / "items" / f"{area_id}.json").read_text())}
        scenes = area["scenes"]
        if pilot_scenes:
            idx = np.unique(np.linspace(0, len(scenes) - 1, pilot_scenes).round().astype(int))
            scenes = [scenes[i] for i in idx]
        raw_dir = root / "raw" / area_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        results = []
        with cf.ThreadPoolExecutor(max_workers=int(cfg["download"]["workers"])) as pool:
            futs = [pool.submit(_process_scene, cfg, area_id, area["grid"], r, item_dicts[r["item_id"]], raw_dir)
                    for r in scenes]
            for n, f in enumerate(cf.as_completed(futs), start=1):
                res = f.result()
                results.append(res)
                if res["status"] == "failed":
                    failures.append({"area_id": area_id, **res})
                if n % 10 == 0 or n == len(futs):
                    LOG.info("%s: %d/%d done", area_id, n, len(futs))
        counts: dict[str, int] = {}
        for r in results:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        summary["areas"][area_id] = {"inventory_scenes": len(area["scenes"]), "attempted": len(scenes), **counts}

    summary["finished_utc"] = _now()
    summary["failed_total"] = len(failures)
    summary["complete"] = not failures and not pilot_scenes
    s2lib.write_json(root / "reports" / "extraction_summary.json", summary)
    s2lib.write_json(root / "reports" / "failures.json", failures)
    if failures:
        LOG.error("%d scene(s) FAILED; see reports/failures.json. The dataset is incomplete.", len(failures))
    return summary


def _setup_logging(root: Path) -> None:
    (root / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(root / "logs" / "extraction.log"),
                                  logging.StreamHandler(sys.stdout)], force=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["discover", "extract"])
    p.add_argument("--config", type=Path, default=Path("config/extraction.yaml"))
    p.add_argument("--root", type=Path, required=True, help="dataset root (new/empty unless --resume)")
    p.add_argument("--areas", nargs="*", help="restrict to these area ids")
    p.add_argument("--pilot-scenes", type=int, help="extract N evenly spaced scenes per area (pilot)")
    p.add_argument("--resume", action="store_true", help="continue a run with an identical configuration")
    args = p.parse_args()

    cfg = s2lib.load_config(args.config)
    root = args.root.expanduser().resolve()
    if args.command == "discover":
        if root.exists() and any(root.iterdir()) and not args.resume:
            raise FileExistsError(f"{root} is not empty. Use a new directory or pass --resume.")
        root.mkdir(parents=True, exist_ok=True)
        _setup_logging(root)
        s2lib.write_json(root / "config" / "extraction.resolved.json", cfg)
        s2lib.write_json(root / "reports" / "run.json", {"config_hash": s2lib.config_hash(cfg), "started_utc": _now()})
        discover(cfg, root, args.areas)
    else:
        extract(cfg, root, args.areas, args.pilot_scenes, args.resume)


if __name__ == "__main__":
    main()
