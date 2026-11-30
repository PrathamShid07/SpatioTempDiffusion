"""Independent integrity, alignment and leakage validation of an extracted SpatioTempDiff dataset.

Re-reads the saved files (nothing is trusted from the build step), writes reports/validation.json
and exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import s2lib


def validate(cfg: dict, root: Path, check_all_hashes: bool = True) -> dict:
    import rasterio

    results: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append({"check": name, "passed": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + (f" -- {detail}" if detail else ""))

    inv = json.loads((root / "inventory" / "scenes.json").read_text())
    ps = int(cfg["patch_size"])
    processed = [a for a in inv["areas"] if (root / "processed" / a / "time_series" / "scenes.json").exists()]
    check("at least one processed area", bool(processed), str(processed))

    # ---- raw + processed integrity per area ----
    scene_ids_by_area: dict[str, list[str]] = {}
    for area_id in processed:
        grid = inv["areas"][area_id]["grid"]
        raw = root / "raw" / area_id
        sidecars = sorted(raw.glob("*.json"))
        bad_hash = bad_open = bad_grid = bad_dtype = 0
        for sc in sidecars:
            meta = json.loads(sc.read_text())
            for f, h in meta["sha256"].items():
                if check_all_hashes and s2lib.sha256_file(raw / f) != h:
                    bad_hash += 1
            with rasterio.open(raw / meta["files"][0]) as o, rasterio.open(raw / meta["files"][1]) as s:
                try:
                    ok_grid = (str(o.crs) == grid["crs"] and list(o.transform)[:6] == [float(v) for v in grid["affine"]]
                               and list(s.transform)[:6] == list(o.transform)[:6]
                               and (o.width, o.height) == (grid["width"], grid["height"]) == (s.width, s.height))
                    bad_grid += not ok_grid
                    bad_dtype += not (o.dtypes[0] == "uint16" and s.dtypes[0] == "uint8" and o.count == 4)
                except Exception:  # noqa: BLE001
                    bad_open += 1
        check(f"{area_id}: raw files reopen, sha256 match", bad_hash == 0 and bad_open == 0,
              f"{len(sidecars)} scenes, bad_hash={bad_hash}, bad_open={bad_open}")
        check(f"{area_id}: every scene on identical CRS/transform/size; optical and SCL aligned; dtypes",
              bad_grid == 0 and bad_dtype == 0, f"bad_grid={bad_grid}, bad_dtype={bad_dtype}")

        proc = root / "processed" / area_id
        scenes = json.loads((proc / "time_series" / "scenes.json").read_text())
        opt = np.load(proc / "time_series" / "optical_dn.npy", mmap_mode="r")
        scl = np.load(proc / "time_series" / "scl.npy", mmap_mode="r")
        mask = np.load(proc / "masks" / "quality_mask.npy", mmap_mode="r")
        T = len(scenes)
        check(f"{area_id}: array shapes consistent with scene list",
              opt.shape == (T, 4, grid["height"], grid["width"]) and scl.shape == mask.shape == (T, grid["height"], grid["width"]),
              f"T={T}, optical={opt.shape}")
        times = [s["datetime"] for s in scenes]
        check(f"{area_id}: timestamps strictly increasing and unique", all(a < b for a, b in zip(times, times[1:])))
        check(f"{area_id}: scenes processed == scenes in raw sidecars", len(sidecars) == T, f"{T} vs {len(sidecars)}")
        scene_ids_by_area[area_id] = [s["item_id"] for s in scenes]

        # recompute masks from the raw GeoTIFFs for a deterministic spread of scenes
        rng = np.random.default_rng(1)
        pick = sorted(set(rng.choice(T, min(T, 8), replace=False).tolist()))
        mism = 0
        for t in pick:
            with rasterio.open(raw / scenes[t]["raw_files"][0]) as o, rasterio.open(raw / scenes[t]["raw_files"][1]) as s:
                od, sd = o.read(), s.read(1)
            mism += int(not (np.array_equal(od, opt[t]) and np.array_equal(sd, scl[t])
                             and np.array_equal(s2lib.build_quality_mask(sd, od, cfg["mask_policy"]), mask[t])))
        check(f"{area_id}: processed arrays/masks reproduce from raw TIFFs", mism == 0, f"{len(pick)} scenes compared")
        check(f"{area_id}: SCL values are valid classes", set(np.unique(scl[pick[0]]).tolist()) <= set(s2lib.SCL_NAMES))

    # ---- manifests ----
    man = root / "manifests"
    rows = {n: [json.loads(l) for l in (man / f"{n}.jsonl").read_text().splitlines()]
            for n in ("train", "validation", "test")}
    allrows = [json.loads(l) for l in (man / "all_samples.jsonl").read_text().splitlines()]
    unsplit = [r for r in allrows if r["split"] == "unsplit"]
    if unsplit:
        check("split checks SKIPPED: partial run (area count != configured split sizes), samples are 'unsplit'",
              len(unsplit) == len(allrows), f"{len(unsplit)} unsplit samples")
    else:
        check("manifests: split files partition all_samples", sum(len(v) for v in rows.values()) == len(allrows),
              f"{ {k: len(v) for k, v in rows.items()} } total={len(allrows)}")
    check("manifests: sample_ids unique", len({r["sample_id"] for r in allrows}) == len(allrows))
    check("manifests: at least one target sample", len(allrows) > 0)

    leak_target = sum(r["target_index"] in r["context_indices"] for r in allrows)
    check("no target date appears in its own context", leak_target == 0, f"violations={leak_target}")
    check("context sizes >= min_context_dates", all(r["n_context"] >= cfg["min_context_dates"] for r in allrows))
    check("context indices valid and unique", all(len(set(r["context_indices"])) == r["n_context"] for r in allrows))

    # recompute target eligibility from the mask arrays for a sample of manifest rows
    rng = np.random.default_rng(2)
    sample = [allrows[i] for i in rng.choice(len(allrows), min(len(allrows), 300), replace=False)] if allrows else []
    wrong = 0
    for r in sample:
        mask = np.load(root / "processed" / r["area_id"] / "masks" / "quality_mask.npy", mmap_mode="r")
        win = np.asarray(mask[r["target_index"], r["y0"]:r["y0"] + ps, r["x0"]:r["x0"] + ps])
        frac = float(s2lib.mask_bit(win, "clear_eroded").mean())
        no_invalid = not s2lib.mask_bit(win, "invalid").any()
        wrong += not (abs(frac - r["target_clear_eroded_fraction"]) < 1e-3 and frac >= cfg["target_min_clear_fraction"] and no_invalid)
    check("targets recomputed from masks meet clear-fraction criterion and have no invalid pixels", wrong == 0,
          f"{len(sample)} sampled, violations={wrong}")
    ctx_bad = 0
    for r in sample[:100]:
        st = np.load(root / "processed" / r["area_id"] / "time_series" / "patch_stats.npz")
        py, px = r["y0"] // ps, r["x0"] // ps
        ctx_bad += int((st["clear"][r["context_indices"], py, px] < cfg["context_min_valid_fraction"] - 1e-6).any())
    check("context dates meet minimum clear fraction", ctx_bad == 0, f"violations={ctx_bad}")

    # ---- leakage across splits ----
    split_areas = {n: {r["area_id"] for r in v} for n, v in rows.items()}
    split_patches = {n: {r["patch_id"] for r in v} for n, v in rows.items()}
    split_scenes = {n: {(r["area_id"], r["target_item_id"]) for r in v} for n, v in rows.items()}
    names = ["train", "validation", "test"]
    for what, d in (() if unsplit else (("study areas", split_areas), ("patch ids", split_patches), ("target scenes", split_scenes))):
        overlap = {(a, b): len(d[a] & d[b]) for i, a in enumerate(names) for b in names[i + 1:] if d[a] & d[b]}
        check(f"no {what} shared across splits", not overlap, str(overlap))
    patch_rows = [json.loads(l) for l in (man / "patches.jsonl").read_text().splitlines()]
    boxes = {}
    for p in patch_rows:
        boxes.setdefault(p["split"], []).append(p["bbox_lonlat"])

    def overlaps(a, b):
        return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
    cross = 0
    sp = [k for k in boxes if k != "unsplit"]
    for i, a in enumerate(sp):
        for b in sp[i + 1:]:
            cross += sum(overlaps(x, y) for x in boxes[a] for y in boxes[b])
    if sp:
        check("patch footprints of different splits never intersect", cross == 0, f"intersections={cross}")
    sv = json.loads((root / "reports" / "split_validation.json").read_text())
    md = sv.get("min_cross_split_distance_km")
    check("cross-split study areas separated by >= min_split_separation_km",
          md is None or md >= cfg["split"]["min_split_separation_km"], f"min distance {md} km")
    # within one area: patches are non-overlapping
    pr = {}
    for p in patch_rows:
        pr.setdefault(p["area_id"], []).append((p["y0"], p["x0"]))
    check("patches within an area are non-overlapping", all(len(v) == len(set(v)) and
          all(y % ps == 0 and x % ps == 0 for y, x in v) for v in pr.values()))

    report = {"passed": all(r["passed"] for r in results), "n_checks": len(results),
              "n_failed": sum(not r["passed"] for r in results), "checks": results}
    s2lib.write_json(root / "reports" / "validation.json", report)
    print(f"\n{report['n_checks'] - report['n_failed']}/{report['n_checks']} checks passed")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("config/extraction.yaml"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--skip-hashes", action="store_true")
    a = p.parse_args()
    rep = validate(s2lib.load_config(a.config), a.root.expanduser().resolve(), not a.skip_hashes)
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
