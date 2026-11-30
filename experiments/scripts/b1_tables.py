import json, sys
import pandas as pd
sys.path.insert(0, "experiments/scripts")
from common import RES, AREA_NAME
pd.set_option("display.width", 220)
split = sys.argv[1]
T = json.load(open(RES / f"B1_{split}_reg_tables.json"))
for cat, per_area in T.items():
    for a, rows in per_area.items():
        df = pd.DataFrame(rows).T
        df["ratio"] = df["reg_mae"] / df["lin_mae"]
        cols = [c for c in ("n_px", "lin_mae", "reg_mae", "ratio", "lin_rmse", "reg_rmse", "abs_corr", "gain") if c in df]
        print(f"--- {split} {cat} {a} {AREA_NAME[a]}"); print(df[cols].round(4).to_string())
