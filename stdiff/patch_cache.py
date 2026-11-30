"""Build a patch-major cache of the verified dataset for fast, contiguous reads (derived data, new directory).

data/ml_cache/patches/<area>/r<RR>c<CC>_opt.npy   uint16 (T,4,128,128)  raw DN, same values as optical_dn.npy
data/ml_cache/patches/<area>/r<RR>c<CC>_mask.npy  uint8  (T,128,128)    quality bitfield, same as quality_mask.npy
"""
from __future__ import annotations

import numpy as np

from stdiff.data import ROOT, Archive, PATCH

OUT = ROOT.parents[0] / "ml_cache" / "patches"


def main():
    arc = Archive()
    for aid, a in arc.areas.items():
        T, _, H, W = a["opt"].shape
        d = OUT / aid
        d.mkdir(parents=True, exist_ok=True)
        for py in range(H // PATCH):
            for px in range(W // PATCH):
                f = d / f"r{py:02d}c{px:02d}"
                if (d / f"r{py:02d}c{px:02d}_mask.npy").exists():
                    continue
                y0, x0 = py * PATCH, px * PATCH
                np.save(f"{f}_opt.npy", np.ascontiguousarray(a["opt"][:, :, y0:y0 + PATCH, x0:x0 + PATCH]))
                np.save(f"{f}_mask.npy", np.ascontiguousarray(a["mask"][:, y0:y0 + PATCH, x0:x0 + PATCH]))
        print("built", aid, T, flush=True)


if __name__ == "__main__":
    main()
