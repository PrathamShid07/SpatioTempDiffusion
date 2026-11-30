import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import temporal as T  # noqa: E402


def _toy(n=14, seed=0, p_invalid=0.3):
    rng = np.random.default_rng(seed)
    refl = (rng.random((n, 4, 12, 12)) * 0.3).astype(np.float32)
    v = (rng.random((n, 12, 12)) > p_invalid).astype(np.float32)
    d = np.sort(rng.uniform(-30, 30, n)).astype(np.float32)
    return refl, v, d


def test_med_multi_matches_med_est():
    for seed in range(5):
        refl, v, d = _toy(seed=seed)
        multi = T.med_multi(refl, v, d, (3, 5, 9))
        for N in (3, 5, 9):
            e, ok = T.med_est(refl, v, d, N)
            assert np.array_equal(ok, multi[N][1])
            assert np.allclose(np.where(ok[None], e, 0), np.where(ok[None], multi[N][0], 0), atol=1e-6)


def test_linear_exact_on_linear_signal():
    d = np.array([-20., -5., 8., 25.], np.float32)
    refl = np.stack([np.full((4, 6, 6), 0.1 + 0.002 * x, np.float32) for x in d])
    v = np.ones((4, 6, 6), np.float32)
    e, ok = T.lin_est(refl, v, d)
    assert ok.all() and np.allclose(e, 0.1, atol=1e-6)


def test_loo_gate_returns_valid_range_and_falls_back_without_scoring_frames():
    refl, v, d = _toy(n=10, seed=3)
    pred, w, cnt = T.loo_gate(refl, v, d, n_loo=4, sub=1, min_px=1)
    assert pred.shape == (4, 12, 12) and pred.min() >= 0 and pred.max() <= 0.4 and abs(sum(w.values()) - 1) < 1e-6 and cnt > 0
    pred0, w0, cnt0 = T.loo_gate(refl, np.zeros_like(v), d)
    assert cnt0 == 0 and w0 == {"lin": 1.0}


def test_target_never_used_constant_series():
    """A constant series must be reproduced exactly by every candidate."""
    refl = np.full((12, 4, 8, 8), 0.2, np.float32); v = np.ones((12, 8, 8), np.float32); d = np.linspace(-30, 30, 12).astype(np.float32) + 0.5
    pred, w, _ = T.loo_gate(refl, v, d, n_loo=4, sub=1, min_px=1)
    assert np.allclose(pred, 0.2, atol=1e-6)


def test_eval_scale_matches_project_path():
    """The follow-up evaluation scale must equal stdiff's x_to_refl(to_x(.)) path exactly (clip [0, 0.4])."""
    import torch
    from stdiff.ds import to_x
    from stdiff.engine import x_to_refl
    import c5_loo_gate_run as C5
    rng = np.random.default_rng(0)
    refl = (rng.random((4, 16, 16)) * 0.7 - 0.1).astype(np.float32)
    refl[0, 0, 0] = np.nan
    ref = x_to_refl(torch.from_numpy(to_x(refl))).numpy()
    assert np.allclose(C5.eval_scale(refl), ref, atol=1e-7)


def test_gate_prediction_does_not_depend_on_target_frame_pixels():
    """On real data: overwrite the target date's frame in the patch array with noise -> the LOO-gate prediction must be bit-identical."""
    import pytest
    import s2lib
    import c5_loo_gate_run as C5
    from stdiff.data import Archive, PATCH_CACHE, ROOT as DROOT, read_jsonl
    if not (DROOT / "manifests" / "validation.jsonl").exists() or not PATCH_CACHE.exists():
        pytest.skip("dataset not available")
    arc = Archive()
    for j in (3, 1500, 4000):
        r = read_jsonl(DROOT / "manifests" / "validation.jsonl")[j]
        opt, msk = arc._patch_arrays(r["area_id"], r["y0"], r["x0"])
        opt, msk = np.array(opt), np.array(msk)
        days = arc.areas[r["area_id"]]["days"]
        def predict(opt_, msk_):
            valid_all = s2lib.mask_bit(msk_, "clear_eroded") & (opt_ != 0).all(1)
            refl, v, d, _ = C5.window(arc, r["area_id"], r["y0"], r["x0"], r, valid_all, opt_, days)
            return T.loo_gate(refl, v, d, **C5.PARAMS)[0]
        base = predict(opt, msk)
        t = r["target_index"]
        opt2, msk2 = opt.copy(), msk.copy()
        opt2[t] = np.random.default_rng(0).integers(1000, 4000, opt2[t].shape).astype(opt2.dtype)
        msk2[t] = 0xFF
        assert np.array_equal(base, predict(opt2, msk2))
