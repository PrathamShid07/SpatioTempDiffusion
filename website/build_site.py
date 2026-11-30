"""Build website/index.html from REAL outputs only: examples.json (make_examples.py), the registered-protocol test
summary (stdiff.analyze), and training logs. Every number on the page is read from those files.

  python website/build_site.py --eval-dir runs/eval/test_final --examples website/data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

METHOD_LABEL = {"linear": "Linear interpolation", "persistence": "Persistence (nearest date)",
                "regression": "Regression base (deterministic)", "diffusion_single": "Diffusion, single sample",
                "diffusion_mean": "Diffusion, ensemble mean"}


def verdict(summary: dict) -> dict:
    lin = summary["methods"]["linear"]["mae"]
    best_name, best = None, None
    for m, p in summary["paired_vs_linear"].items():
        if m in ("persistence",):
            continue
        if best is None or p["mae_reduction"] > best["mae_reduction"]:
            best_name, best = m, p
    dm = summary["paired_vs_linear"].get("diffusion_mean")
    out = {"linear_mae": lin, "best_method": best_name, "best": best}
    if dm:
        out["diffusion_mean"] = dm
    out["diffusion_improved"] = bool(dm and dm["improved_by_registered_rule"])
    out["any_improved"] = bool(best and best["improved_by_registered_rule"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--examples", type=Path, default=HERE / "data")
    ap.add_argument("--protocol-sha", type=Path, default=HERE.parent / "docs" / "evaluation_protocol.sha256")
    args = ap.parse_args()
    summary = json.loads((args.eval_dir / "summary.json").read_text())
    ex = json.loads((args.examples / "examples.json").read_text())
    data = {"summary": summary, "examples": ex, "verdict": verdict(summary), "labels": METHOD_LABEL,
            "protocol_sha256": args.protocol_sha.read_text().split()[0] if args.protocol_sha.exists() else None}
    html = (HERE / "template.html").read_text().replace("/*__DATA__*/", "window.DATA = " + json.dumps(data) + ";")
    (HERE / "index.html").write_text(html)
    print("wrote", HERE / "index.html")


if __name__ == "__main__":
    main()
