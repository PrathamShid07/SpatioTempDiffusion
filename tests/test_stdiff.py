import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stdiff import data as D  # noqa: E402
from stdiff.diffusion import Diffusion, cosine_alpha_bar  # noqa: E402
from stdiff.model import SpatioTempDenoiser  # noqa: E402
from stdiff.evaluate import crps_ensemble, per_sample_metrics  # noqa: E402

HAVE_DATA = (D.ROOT / "manifests" / "test.jsonl").exists() and (D.ROOT.parents[0] / "ml_cache" / "test_index.json").exists()


def test_cosine_schedule_monotone_and_terminal_snr_near_zero():
    ab = cosine_alpha_bar()
    assert (ab[1:] < ab[:-1]).all() and ab[0] > 0.99 and ab[-1] < 1e-6


def test_v_prediction_roundtrip_recovers_x0_and_eps():
    d = Diffusion("cpu")
    x0, eps = torch.randn(4, 4, 8, 8), torch.randn(4, 4, 8, 8)
    t = torch.tensor([10, 300, 700, 990])
    x = d.q_sample(x0, t, eps)
    v = d.v_target(x0, t, eps)
    ab = d.ab[t].view(-1, 1, 1, 1)
    assert torch.allclose(ab.sqrt() * x - (1 - ab).sqrt() * v, x0, atol=1e-4)
    assert torch.allclose((1 - ab).sqrt() * x + ab.sqrt() * v, eps, atol=1e-4)


def test_ddim_with_oracle_v_recovers_target():
    d = Diffusion("cpu")
    x0 = torch.randn(2, 4, 8, 8)
    state = {}

    def oracle(x_t, t):  # exact v for a fixed x0, derived from the current x_t
        ab = d.ab[t.long()].view(-1, 1, 1, 1)
        eps = (x_t - ab.sqrt() * x0) / (1 - ab).sqrt()
        return ab.sqrt() * eps - (1 - ab).sqrt() * x0

    out = d.ddim(oracle, x0.shape, "cpu", steps=10, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(out, x0, atol=1e-2)


def test_min_snr_weights_bounded():
    d = Diffusion("cpu")
    w = d.weight(torch.arange(0, 1000))
    assert (w > 0).all() and w.max() <= 1.0


def test_model_forward_shapes_and_zero_init_residual():
    m = SpatioTempDenoiser(base=16, diffusion=True).eval()
    B, K = 2, 3
    meta = dict(tgt_phase=torch.rand(B), tgt_year=torch.randn(B) * 100, ctx_dt=torch.randn(B, K) * 10,
                ctx_phase=torch.rand(B, K), ctx_clear=torch.rand(B, K))
    out = m(torch.randn(B, 4, 128, 128), torch.tensor([5.0, 500.0]), torch.randn(B, 4, 128, 128), torch.zeros(B, 4, 128, 128),
            torch.randn(B, K, 4, 128, 128), torch.ones(B, K, 128, 128, dtype=torch.bool), meta)
    assert out.shape == (B, 4, 128, 128) and torch.isfinite(out).all()
    assert out.abs().max() == 0  # zero-initialised output conv: starts as "no correction"


def test_metrics_perfect_and_crps():
    t = np.random.default_rng(0).random((4, 16, 16)).astype(np.float32) * 0.3
    v = np.ones((16, 16), bool)
    m = per_sample_metrics(t.copy(), t, v)
    assert m["mae"] == 0 and m["ssim"] > 0.999
    assert crps_ensemble(np.stack([t, t, t]), t, v) == 0.0


def test_band_order_constant():
    assert D.BANDS == ["B02", "B03", "B04", "B08"]


@pytest.mark.skipif(not HAVE_DATA, reason="dataset/cache not built")
def test_manifest_samples_never_leak_target_into_context_or_batch():
    from stdiff.ds import SampleSet
    ds = SampleSet("test", train=False)
    for j in [0, 500, 1500, 2700]:
        r = ds.rows[j]
        assert r["target_index"] not in ds.context_choice(r, None)
        b = ds.__getitem__(j)
        a = ds.arc.areas[r["area_id"]]
        assert (b["meta"]["ctx_dt"] != 0).all(), "a context frame has the target timestamp"
        # model inputs differ from target (no copy of the target frame in the context stack)
        for m in range(b["ctx"].shape[0]):
            assert not torch.equal(b["ctx"][m], b["tgt"])
        assert b["tvalid"].float().mean() >= 0.95 - 1e-6  # clear-target criterion


@pytest.mark.skipif(not HAVE_DATA, reason="dataset/cache not built")
def test_linear_cache_matches_fresh_computation():
    from stdiff.ds import SampleSet
    ds = SampleSet("test", train=False)
    r, a = ds.rows[10], ds.arc.areas[ds.rows[10]["area_id"]]
    ctx = r["context_indices"]
    refl, valid = zip(*(ds.arc.frame(r["area_id"], t, r["y0"], r["x0"]) for t in ctx))
    pred, _ = D.linear_interp(np.stack(refl), np.stack(valid), a["days"][ctx], a["days"][r["target_index"]],
                              np.array([.1, .12, .13, .25], np.float32))
    cached = np.load(D.ROOT.parents[0] / "ml_cache" / "test_linear.npy", mmap_mode="r")[10].astype(np.float32)
    assert np.abs(pred - cached).max() < 2e-3  # float16 storage


def test_linear_interp_exact_on_linear_signal_and_one_sided_hold():
    h = w = 4
    days = np.array([0.0, 10.0, 30.0])
    vals = np.stack([np.full((4, h, w), 0.1 + 0.01 * d, np.float32) for d in days])
    valid = np.ones((3, h, w), bool)
    pred, kind = D.linear_interp(vals, valid, days, 20.0, np.zeros(4, np.float32))
    assert np.allclose(pred, 0.1 + 0.2, atol=1e-6) and (kind == 0).all()
    pred2, kind2 = D.linear_interp(vals, valid, days, 50.0, np.zeros(4, np.float32))  # extrapolation -> hold last
    assert np.allclose(pred2, vals[2]) and (kind2 == 1).all()
    valid[:, 0, 0] = False  # no valid context at one pixel -> fill + flag 3
    pred3, kind3 = D.linear_interp(vals, valid, days, 20.0, np.full(4, 0.5, np.float32))
    assert kind3[0, 0] == 3 and np.allclose(pred3[:, 0, 0], 0.5)


@pytest.mark.skipif(not HAVE_DATA or not D.PATCH_CACHE.exists(), reason="patch cache not built")
def test_patch_cache_identical_to_area_arrays():
    arc = D.Archive()
    rng = np.random.default_rng(0)
    for aid, a in arc.areas.items():
        T = a["opt"].shape[0]
        for _ in range(3):
            t, py, px = int(rng.integers(T)), int(rng.integers(5)), int(rng.integers(5))
            r_fast, v_fast = arc.frame(aid, t, py * 128, px * 128)
            dn = np.asarray(a["opt"][t, :, py * 128:(py + 1) * 128, px * 128:(px + 1) * 128])
            m = np.asarray(a["mask"][t, py * 128:(py + 1) * 128, px * 128:(px + 1) * 128])
            import s2lib
            assert np.array_equal(r_fast, s2lib.dn_to_reflectance(dn), equal_nan=True)
            assert np.array_equal(v_fast, s2lib.mask_bit(m, "clear_eroded"))


def test_predictor_chain_shapes_and_base_wiring(tmp_path):
    from stdiff.engine import load_predictor
    reg = SpatioTempDenoiser(base=16, diffusion=False)
    torch.save({"ema": reg.state_dict(), "step": 1, "config": {"mode": "regression", "base": 16, "res_scale": 0.14}}, tmp_path / "reg.pt")
    dif = SpatioTempDenoiser(base=16, diffusion=True)
    torch.save({"ema": dif.state_dict(), "step": 2, "config": {"mode": "diffusion", "base": 16, "res_scale": 0.1,
                                                              "base_ckpt": str(tmp_path / "reg.pt")}}, tmp_path / "dif.pt")
    pred = load_predictor(tmp_path / "dif.pt", "cpu")
    assert pred.base is not None and pred.base.diffusion is None
    B, K = 2, 3
    batch = {"lin": torch.rand(B, 4, 128, 128) * 2 - 1, "kind1h": torch.zeros(B, 4, 128, 128),
             "ctx": torch.randn(B, K, 4, 128, 128), "ctx_valid": torch.ones(B, K, 128, 128, dtype=torch.bool),
             "meta": dict(tgt_phase=torch.rand(B), tgt_year=torch.randn(B) * 100, ctx_dt=torch.randn(B, K) * 10,
                          ctx_phase=torch.rand(B, K), ctx_clear=torch.rand(B, K))}
    out, base_x = pred(batch, members=3, steps=2, generator=torch.Generator().manual_seed(0))
    assert out.shape == (B, 3, 4, 128, 128) and base_x.shape == (B, 4, 128, 128)
    # zero-initialised output convs: both networks start as "no correction" -> prediction == linear baseline
    assert torch.allclose(base_x, batch["lin"].clamp(-1, 1), atol=1e-6)
    # a zero v-prediction is NOT a zero residual (DDIM leaves a scaled noise term); samples must be finite, in range,
    # differ between members, and stay within res_scale * |x0| of the base prediction
    assert torch.isfinite(out).all() and out.abs().max() <= 1.0
    assert not torch.allclose(out[:, 0], out[:, 1])
    assert (out[:, 0] - base_x).abs().max() <= 0.1 * 6.0 + 1e-6
