"""Phase G helper: add the follow-up method (LOO-gate) to the website examples WITHOUT touching the original outputs.

For the five already-published examples (selection rule unchanged: hash-ranked, metadata only) this reads the saved LOO-gate predictions
(experiments/results/C5_test_final/predictions.npz, produced by the registered one-time run), draws the same kinds of images as stdiff.make_examples
and writes
    website/data/img/exN_loo_gate_{rgb,fcc,err}.png
    website/data/dl/exN_followup.npz           (reference, linear, loo_gate, valid_mask, per-sample frozen 90 % interval half-widths)
    website/data/followup_examples.json        (metrics, interval stats, provenance)
Nothing is recomputed by a model here; every array comes from the saved run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402,F401,F403
from stdiff.evaluate import per_sample_metrics  # noqa: E402
from stdiff.make_examples import fcc, heat, rgb, save  # noqa: E402

WEB = ROOT / "website" / "data"
ex = json.loads((WEB / "examples.json").read_text())
pred = np.load(RES / "C5_test_final" / "predictions.npz")
tab = pd.read_csv(RES / "C5_test_final" / "per_sample.csv").set_index("sample_id")
Q = json.loads((RES / "U1_frozen_q.json").read_text())["q90_per_band_B02_B03_B04_B08"]
out = []
for e in ex["examples"]:
    sid = e["sample_id"]
    z = np.load(WEB / "dl" / f"{e['id']}.npz")
    ref, lin, valid = z["reference"], z["linear"], z["valid_mask"].astype(bool)
    p = pred[sid].astype(np.float32)
    m = per_sample_metrics(p, ref, valid)
    row = tab.loc[sid]
    hw = np.array(Q, np.float32)[:, None, None] * float(row["x_Ew"])
    save(rgb(p), WEB / "img" / f"{e['id']}_loo_gate_rgb.png"); save(fcc(p), WEB / "img" / f"{e['id']}_loo_gate_fcc.png")
    save(heat(np.abs(p - ref).mean(0), 0.06), WEB / "img" / f"{e['id']}_loo_gate_err.png")
    np.savez_compressed(WEB / "dl" / f"{e['id']}_followup.npz", reference=ref, linear=lin, loo_gate=p, valid_mask=valid, interval_halfwidth_per_band=hw[:, 0, 0],
                        band_order=np.array(["B02", "B03", "B04", "B08"]), units=np.array("surface reflectance (DN-1000)/10000, clipped to [0, 0.4]"))
    # consistency check against the table of the one-time run
    assert abs(m["mae"] - float(row["loo_gate__mae"])) < 1e-6, (sid, m["mae"], row["loo_gate__mae"])
    out.append({"id": e["id"], "sample_id": sid, "metrics": {"loo_gate": m, "linear": e["metrics"]["linear"]},
                "interval90": {"E_w": float(row["x_Ew"]), "coverage_on_valid_pixels": float(row["x_cov90"]), "mean_width": float(row["x_width90"])},
                "gate_weights": {"linear": float(row["w_lin"]), "kernel_means": float(row["w_nw"]), "medians": float(row["w_med"])},
                "linear_reference_mae_check": abs(e["metrics"]["linear"]["mae"] - float(row["linear__mae"]))})
(WEB / "followup_examples.json").write_text(json.dumps({"source": "experiments/results/C5_test_final (one-time run under protocol v2)", "examples": out}, indent=1))
print(json.dumps([(o["id"], round(o["metrics"]["loo_gate"]["mae"], 5), round(o["metrics"]["linear"]["mae"], 5)) for o in out]))
