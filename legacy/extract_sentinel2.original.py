
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import odc.stac
import planetary_computer as pc
from pystac_client import Client


STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"

OPTICAL_BANDS = ["B02", "B03", "B04", "B08"]
ALL_BANDS = OPTICAL_BANDS + ["SCL"]

RESAMPLING = {
    "B02": "bilinear",
    "B03": "bilinear",
    "B04": "bilinear",
    "B08": "bilinear",
    "SCL": "nearest",
}

# Conservative starting masks, not perfect cloud ground truth.
CLEAR_TARGET_CLASSES = [4, 5, 6]
CLOUD_SHADOW_CLASSES = [3, 8, 9, 10]


def get_band_metadata(item: Any, band: str) -> dict:
    asset = item.assets[band]
    return {
        "asset_key": band,
        "title": asset.title,
        "gsd": asset.extra_fields.get("gsd"),
        "raster:bands": asset.extra_fields.get("raster:bands"),
        "eo:bands": asset.extra_fields.get("eo:bands"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract a Sentinel-2 L2A time series from Microsoft Planetary Computer."
    )
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=True,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="Bounding box in longitude/latitude degrees.",
    )
    parser.add_argument("--start", required=True, help="Start date, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="End date, YYYY-MM-DD")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=400,
        help="Safety limit. The script aborts rather than silently truncating.",
    )
    args = parser.parse_args()

    west, south, east, north = args.bbox
    if not (-180 <= west < east <= 180):
        raise ValueError("Invalid longitude bounds.")
    if not (-90 <= south < north <= 90):
        raise ValueError("Invalid latitude bounds.")
    if args.max_scenes < 1:
        raise ValueError("--max-scenes must be positive.")

    out = args.out.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {out}\n"
            "Choose a new directory to avoid overwriting existing data."
        )
    out.mkdir(parents=True, exist_ok=True)

    # The catalog is public; the modifier signs data asset URLs as needed.
    catalog = Client.open(
        STAC_URL,
        modifier=pc.sign_inplace,
    )

    # Do not filter only by scene-level cloud cover. A tile-wide cloud
    # percentage can be misleading for a small local area.
    search = catalog.search(
        collections=[COLLECTION],
        bbox=[west, south, east, north],
        datetime=f"{args.start}/{args.end}",
        max_items=args.max_scenes + 1,
    )

    items_by_id = {item.id: item for item in search.items()}
    items = sorted(
        items_by_id.values(),
        key=lambda item: (
            item.datetime.isoformat() if item.datetime else "",
            item.id,
        ),
    )

    if not items:
        raise RuntimeError(
            "No scenes found. Check the coordinates and date range."
        )

    if len(items) > args.max_scenes:
        raise RuntimeError(
            f"More than {args.max_scenes} scenes match. "
            "Narrow the AOI/date range or deliberately increase --max-scenes."
        )

    print(f"Found {len(items)} candidate scenes.")
    print("First few candidates:")
    for item in items[:10]:
        print(
            item.id,
            item.datetime,
            "cloud_cover=", item.properties.get("eo:cloud_cover"),
        )

    # Fail rather than silently losing bands or masks.
    for item in items:
        missing = [band for band in ALL_BANDS if band not in item.assets]
        if missing:
            raise RuntimeError(
                f"Item {item.id} is missing required assets: {missing}"
            )

    # Small AOIs are recommended. Keep each AOI within one UTM zone/tile
    # for the first run. "utm" chooses a projected UTM CRS from the AOI.
    ds = odc.stac.load(
        items,
        bands=ALL_BANDS,
        groupby="id",
        bbox=(west, south, east, north),
        crs="utm",
        resolution=10,
        resampling=RESAMPLING,
        chunks={"time": 1, "x": 512, "y": 512},
        preserve_original_order=True,
        fail_on_error=True,
    )

    if ds.sizes.get("time") != len(items):
        raise RuntimeError(
            "Loaded time slices do not match the searched items. "
            "Inspect duplicate acquisitions and the chosen AOI before proceeding."
        )

    grid = ds.odc.geobox
    grid_record = {
        "crs": str(grid.crs),
        "transform": [float(v) for v in grid.transform],
        "width": int(ds.sizes["x"]),
        "height": int(ds.sizes["y"]),
        "resolution_m": 10,
        "bbox_lon_lat": [west, south, east, north],
        "optical_bands": OPTICAL_BANDS,
        "quality_band": "SCL",
        "optical_resampling": "bilinear",
        "scl_resampling": "nearest",
        "note": "All times use the same output grid.",
    }
    (out / "grid.json").write_text(
        json.dumps(grid_record, indent=2),
        encoding="utf-8",
    )

    item_records = []

    for i, item in enumerate(items):
        timestamp = (
            item.datetime.isoformat()
            if item.datetime
            else str(ds.time.values[i])
        )
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", item.id)
        filename = f"scene_{i:04d}_{safe_id}.npz"

        # Load one time slice at a time so we do not materialize the entire
        # multi-year time series in memory at once.
        optical = np.stack(
            [
                ds[band].isel(time=i).compute().values
                for band in OPTICAL_BANDS
            ],
            axis=0,
        ).astype(np.float32)

        scl_values = ds["SCL"].isel(time=i).compute().values
        scl = np.nan_to_num(scl_values, nan=0).round().astype(np.uint8)

        clear_target_mask = np.isin(scl, CLEAR_TARGET_CLASSES)
        cloud_shadow_mask = np.isin(scl, CLOUD_SHADOW_CLASSES)
        no_data_mask = scl == 0

        # Values are saved as returned by ODC-STAC. The script does not
        # silently apply a scale/offset or normalize the optical values.
        np.savez_compressed(
            out / filename,
            optical_values=optical,
            scl=scl,
            clear_target_mask=clear_target_mask,
            cloud_shadow_mask=cloud_shadow_mask,
            no_data_mask=no_data_mask,
            band_names=np.asarray(OPTICAL_BANDS, dtype="U"),
            timestamp=np.asarray(timestamp, dtype="U"),
            source_item_id=np.asarray(item.id, dtype="U"),
        )

        item_records.append(
            {
                "index": i,
                "file": filename,
                "item_id": item.id,
                "datetime": timestamp,
                "platform": item.properties.get("platform"),
                "mgrs_tile": item.properties.get("s2:mgrs_tile"),
                "eo_cloud_cover_percent": item.properties.get("eo:cloud_cover"),
                "bands": {
                    band: get_band_metadata(item, band)
                    for band in ALL_BANDS
                },
            }
        )

        print(f"[{i + 1}/{len(items)}] Saved {filename}")

    manifest = {
        "collection": COLLECTION,
        "stac_api": STAC_URL,
        "date_range": [args.start, args.end],
        "bbox_lon_lat": [west, south, east, north],
        "output_grid": grid_record,
        "number_of_items": len(items),
        "clear_target_classes": CLEAR_TARGET_CLASSES,
        "cloud_shadow_classes": CLOUD_SHADOW_CLASSES,
        "items": item_records,
        "warnings": [
            "SCL masks are quality labels, not perfect cloud ground truth.",
            "The clear-target mask is conservative; review its class policy.",
            "Optical values have not been normalized by this script.",
            "Inspect each item's raster:bands scale, offset, nodata and data_type "
            "metadata before defining model normalization.",
            "The query-date target must not be supplied as a model input when "
            "evaluating temporal interpolation.",
        ],
    }

    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"Finished. {len(items)} scenes extracted to: {out}")
    print(f"Read grid metadata: {out / 'grid.json'}")
    print(f"Read scene manifest: {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
