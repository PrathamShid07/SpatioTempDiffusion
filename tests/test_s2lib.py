import sys
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s2lib  # noqa: E402

POLICY = {"clear_classes": [4, 5, 6], "cloud_classes": [8, 9, 10], "shadow_classes": [3],
          "snow_ice_classes": [11], "uncertain_classes": [2, 7], "invalid_classes": [0, 1], "dilation_px": 2}


def _mask(scl, dn=None):
    scl = np.asarray(scl, np.uint8)
    dn = np.full((4,) + scl.shape, 2000, np.uint16) if dn is None else dn
    return s2lib.build_quality_mask(scl, dn, POLICY)


def test_scl_class_semantics():
    m = _mask(np.array([[4, 5, 6, 3, 8, 9, 10, 11, 2, 7, 0, 1]]))
    b = lambda n: s2lib.mask_bit(m, n)[0]  # noqa: E731
    assert b("clear").tolist() == [1, 1, 1] + [0] * 9
    assert b("shadow").tolist() == [0, 0, 0, 1] + [0] * 8
    assert b("cloud").tolist() == [0] * 4 + [1, 1, 1] + [0] * 5          # 8/9/10 are cloud, NOT shadow
    assert b("snow_ice")[7] and not b("clear")[7]
    assert b("uncertain").tolist() == [0] * 8 + [1, 1, 0, 0]              # dark/unclassified never clear
    assert b("invalid")[10] and b("invalid")[11]


def test_nodata_dn_is_invalid_even_if_scl_says_clear():
    dn = np.full((4, 1, 3), 2000, np.uint16)
    dn[2, 0, 1] = 0
    m = _mask([[4, 4, 4]], dn)
    assert s2lib.mask_bit(m, "invalid")[0].tolist() == [False, True, False]
    assert not s2lib.mask_bit(m, "clear")[0, 1]


def test_clear_eroded_removes_cloud_neighbourhood():
    scl = np.full((1, 20), 4)
    scl[0, 10] = 9
    m = s2lib.mask_bit(_mask(scl), "clear_eroded")[0]
    assert not m[8:13].any() and m[7] and m[13]  # dilation_px = 2


def test_dn_to_reflectance_applies_offset_and_flags_nodata():
    r = s2lib.dn_to_reflectance(np.array([0, 1000, 2000, 11000], np.uint16))
    assert np.isnan(r[0]) and r[1] == 0.0 and np.isclose(r[2], 0.1) and np.isclose(r[3], 1.0)


def test_normalization_roundtrip_and_range():
    refl = np.array([0.0, 0.05, 0.2, 0.4], np.float32)
    x = s2lib.normalize_reflectance(refl)
    assert x.min() == -1.0 and x.max() == 1.0
    assert np.allclose(s2lib.denormalize_reflectance(x), refl, atol=1e-6)
    assert s2lib.normalize_reflectance(np.array([0.9], np.float32))[0] == 1.0  # clipped above the max


def test_snap_window_is_native_aligned_patch_multiple_and_uses_tile_crs():
    # grid origin of tile 43REQ; lon/lat bbox of study_area_01
    tf = [10.0, 0.0, 499980.0, 0.0, -10.0, 3500040.0]
    w = s2lib.snap_window_to_native_grid([75.8263, 30.8709, 75.8937, 30.9291], "EPSG:32643", tf, 128)
    assert (w["width"], w["height"]) == (640, 640)
    left, top = w["affine"][2], w["affine"][5]
    assert (left - tf[2]) % 10 == 0 and (tf[5] - top) % 10 == 0
    assert 570000 < left < 600000 and 3400000 < top < 3430000  # metres in UTM 43N, not degrees


def test_bounds_inside():
    assert s2lib.bounds_inside([1, 1, 2, 2], [0, 0, 3, 3])
    assert not s2lib.bounds_inside([1, 1, 2.9, 2], [0, 0, 3, 3], margin=0.5)


def _item(id_, dt, tile, baseline):
    return SimpleNamespace(id=id_, datetime=dt, properties={"s2:mgrs_tile": tile, "s2:processing_baseline": baseline})


def test_dedupe_keeps_highest_baseline_per_tile_and_time():
    t = datetime(2023, 3, 28, 5, 36, 49, tzinfo=timezone.utc)
    t2 = datetime(2023, 3, 23, 5, 36, 41, tzinfo=timezone.utc)
    items = [_item("a_0509", t, "T", "05.09"), _item("a_0510", t, "T", "05.10"), _item("b", t2, "T", "05.09"),
             _item("c_other_tile", t, "U", "05.09")]
    kept, dropped = s2lib.dedupe_items(items)
    assert [i.id for i in kept] == ["b", "a_0510", "c_other_tile"]   # sorted by time then tile, deterministic
    assert [d["item_id"] for d in dropped] == ["a_0509"]


def test_synthetic_mask_fraction_and_determinism():
    m1 = s2lib.make_synthetic_mask((128, 128), 0.3, seed=7)
    m2 = s2lib.make_synthetic_mask((128, 128), 0.3, seed=7)
    assert np.array_equal(m1, m2) and abs(m1.mean() - 0.3) < 0.01


def test_config_rejects_bad_bbox(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("collection: x\noptical_bands: [B02]\ndatetime: a/b\nmask_policy: {}\nsplit: {}\n"
                 "areas:\n  - {id: a, bbox: [10, 5, 5, 6]}\n")
    with pytest.raises(ValueError):
        s2lib.load_config(p)
