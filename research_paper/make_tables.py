"""Generate LaTeX table sources (research_paper/tables/*.tex) directly from project artifacts (read-only), so that no
number in a table is transcribed by hand, except the LOSO table (parsed from experiments/logs/exp1_analysis.out and c3_adaptive.out).

Run:  .venv-model/bin/python research_paper/make_tables.py
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "tables"
OUT.mkdir(exist_ok=True)
J = lambda p: json.load(open(ROOT / p))
ft, fc = J("experiments/results/FINAL_test.json"), J("experiments/results/FINAL_confirm.json")
sm = J("runs/eval/test_final/summary.json")


def w(name: str, body: str):
    (OUT / name).write_text(body)


def sg(x, nd=2):  # signed number with a true minus sign
    return f"{x:+.{nd}f}".replace("-", "$-$")


def th(n):  # thousands separator for LaTeX text mode
    return f"{n:,}".replace(",", "{,}")


def e3(x, nd=2):  # value in units of 1e-3
    return f"{x * 1e3:.{nd}f}"


# ------------------------------------------------------------------ dataset tables
NAMES = {"study_area_01": ("Punjab", "irrigated cropland", "test"), "study_area_02": ("Flevoland", "polder cropland", "test"),
         "study_area_03": ("Lake Balaton", "lake + town", "train"), "study_area_04": ("Berlin", "dense urban", "train"),
         "study_area_05": ("Phoenix", "urban + desert", "val."), "study_area_06": ("Landes", "pine forest", "train"),
         "study_area_07": ("Nile Delta", "irrigated cropland", "train"), "study_area_08": ("Argentine Pampas", "rain-fed cropland", "train")}
M = ROOT / "data/planetary_computer/manifests"
rd = lambda n: [json.loads(l) for l in open(M / f"{n}.jsonl") if l.strip()]
rows = {s: rd(s) for s in ("train", "validation", "test")}
ext = J("data/planetary_computer/reports/extraction_summary.json")["areas"]
per_area = defaultdict(lambda: [0, set()])
for s, rr in rows.items():
    for r in rr:
        per_area[r["area_id"]][0] += 1
        per_area[r["area_id"]][1].add(r["target_time"][:10])
body = "\\begin{tabular}{@{}llrrrl@{}}\n\\toprule\nID & Site (landscape) & Scenes & Samples & Target dates & Split \\\\\n\\midrule\n"
tot = [0, 0, 0]
for a in sorted(NAMES):
    n, ls, sp = NAMES[a]
    sc = ext[a]["downloaded"]
    ns, nd = per_area[a][0], len(per_area[a][1])
    tot = [tot[0] + sc, tot[1] + ns, tot[2] + nd]
    body += f"{a[-2:]} & {n} ({ls}) & {sc} & {th(ns)} & {nd} & {sp} \\\\\n"
body += f"\\midrule\n & Total & {th(tot[0])} & {th(tot[1])} & {tot[2]} & \\\\\n\\bottomrule\n\\end{{tabular}}\n"
w("tab_dataset.tex", body)

A1 = J("experiments/results/A1_data_audit.json")["structure"]
body = "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nSplit & Areas & Samples & Clusters & Median gap (d) & Gap $\\leq5$\\,d \\\\\n\\midrule\n"
for s, lab, na in (("train", "Training", 5), ("validation", "Validation", 1), ("test", "Test", 2)):
    a = A1[s]
    body += f"{lab} & {na} & {th(a['n'])} & {a['clusters_area_date']} & {a['nearest_ctx_gap_days_quantiles']['50']:.1f} & {100 * a['frac_gap_le5']:.1f}\\% \\\\\n"
body += "\\bottomrule\n\\end{tabular}\n"
w("tab_splits.tex", body)

# ------------------------------------------------------------------ main registered test table
mm = sm["methods"]
pv = sm["paired_vs_linear"]
pooled = lambda d: None
ps = csv.DictReader(open(ROOT / "runs/eval/test_final/per_sample.csv"))
cols = defaultdict(list)
for r in ps:
    for k in r:
        if k.endswith("__rmse"):
            cols[k].append(float(r[k]))
pp = {m: 10 * np.log10(0.4 ** 2 / np.mean(np.square(cols[f"{m}__rmse"]))) for m in mm}
lab = {"linear": "Linear interpolation", "persistence": "Persistence", "regression": "Regression (stage 1)",
       "diffusion_single": "Diffusion, 1 sample", "diffusion_mean": "Diffusion, ensemble mean (6)"}
body = ("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\nMethod & MAE & RMSE & PSNR$_\\text{s}$ & PSNR$_\\text{p}$ & SSIM \\\\\n"
        " & ($10^{-2}$) & ($10^{-2}$) & (dB) & (dB) & \\\\\n\\midrule\n")
for m in ("linear", "persistence", "regression", "diffusion_single", "diffusion_mean"):
    e = mm[m]
    body += f"{lab[m]} & {e['mae'] * 100:.3f} & {e['rmse'] * 100:.3f} & {e['psnr']:.2f} & {pp[m]:.2f} & {e['ssim']:.3f} \\\\\n"
body += "\\midrule\n"
body += "\\multicolumn{6}{@{}l}{\\emph{Paired difference in MAE, linear $-$ method ($10^{-3}$; 95\\% cluster-bootstrap CI; win rate)}}\\\\\n"
for m in ("persistence", "regression", "diffusion_single", "diffusion_mean"):
    p = pv[m]
    body += f"{lab[m]} & \\multicolumn{{3}}{{c}}{{{sg(p['mae_reduction'] * 1e3)} [{sg(p['ci95'][0] * 1e3)}, {sg(p['ci95'][1] * 1e3)}]}} & \\multicolumn{{2}}{{c}}{{{p['win_rate']:.2f}}} \\\\\n"
body += "\\bottomrule\n\\end{tabular}\n"
w("tab_main.tex", body)

# ------------------------------------------------------------------ per area / per band (registered test split)
st = sm["strata"]
body = "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & Linear & Regr. & Diff.\\ mean & Diff.\\ 1 samp. \\\\\n\\midrule\n"
for a, n in (("study_area_01", "Punjab"), ("study_area_02", "Flevoland")):
    r = st["area"][a]
    body += f"{n} (n={th(r['n'])}) & {r['linear'] * 100:.3f} & {r['regression'] * 100:.3f} & {r['diffusion_mean'] * 100:.3f} & {r['diffusion_single'] * 100:.3f} \\\\\n"
body += "\\midrule\n"
for b in ("B02", "B03", "B04", "B08"):
    body += f"{b} & " + " & ".join(f"{mm[m]['mae_by_band'][b] * 100:.3f}" for m in ("linear", "regression", "diffusion_mean", "diffusion_single")) + " \\\\\n"
body += "\\bottomrule\n\\end{tabular}\n"
w("tab_area_band.tex", body)

# ------------------------------------------------------------------ strata (post hoc / exploratory)
body = "\\begin{tabular}{@{}lrcccc@{}}\n\\toprule\nStratum & $n$ & Linear & Regr. & Diff.\\ mean & Diff.\\ $\\Delta$ [95\\% CI] \\\\\n\\midrule\n"
for key, items in (("gap_days", [("<=5", "gap $\\leq$5\\,d"), ("5-15", "gap 5--15\\,d"), (">15", "gap $>$15\\,d")]),
                   ("season", [("DJF", "DJF"), ("MAM", "MAM"), ("JJA", "JJA"), ("SON", "SON")])):
    for k, l in items:
        r = st[key][k]
        ci = r["diffusion_mean_reduction_ci95"]
        body += f"{l} & {r['n']} & {r['linear'] * 100:.3f} & {r['regression'] * 100:.3f} & {r['diffusion_mean'] * 100:.3f} & {sg(ci[0] * 1e3)} [{sg(ci[1] * 1e3)}, {sg(ci[2] * 1e3)}] \\\\\n"
    body += "\\midrule\n" if key == "gap_days" else ""
body += "\\bottomrule\n\\end{tabular}\n"
w("tab_strata.tex", body)

# ------------------------------------------------------------------ calibration
cal = sm["calibration"]
e2 = J("experiments/results/E2_diffusion_scaled_planetary_computer_confirm.json")
gt, gc = ft["gate_uncertainty"], fc["gate_uncertainty"]
body = ("\\begin{tabular}{@{}llccc@{}}\n\\toprule\nInterval & Set & Coverage & Mean width & $n$ \\\\\n\\midrule\n"
        f"Diffusion, $\\hat\\mu\\pm1.645\\hat\\sigma$ & T (test) & {cal['coverage_90_gaussian']:.3f} & {ft['diffusion_calibration']['mean_width_nominal90'] * 1e3:.1f}e-3 & 2{{,}}756 \\\\\n"
        f"Diffusion, $\\hat\\mu\\pm1.645\\hat\\sigma$ & C subset & {fc['diffusion_calibration']['coverage90_gaussian_nominal']:.3f} & {fc['diffusion_calibration']['mean_width_nominal90'] * 1e3:.1f}e-3 & 1{{,}}187 \\\\\n"
        f"Diffusion, $\\hat\\mu\\pm2.646\\hat\\sigma$\\textsuperscript{{a}} & C subset & {e2['rescaled']['coverage']:.3f} & {e2['rescaled']['mean_width'] * 1e3:.1f}e-3 & 1{{,}}187 \\\\\n"
        f"LOO-gate, $\\hat y\\pm q_b E_w$\\textsuperscript{{b}} & T (test) & {gt['coverage90_overall']:.3f} & {gt['mean_width'] * 1e3:.1f}e-3 & 2{{,}}756 \\\\\n"
        f"LOO-gate, $\\hat y\\pm q_b E_w$\\textsuperscript{{b}} & C (new areas) & {gc['coverage90_overall']:.3f} & {gc['mean_width'] * 1e3:.1f}e-3 & 10{{,}}682 \\\\\n"
        "\\bottomrule\n\\end{tabular}\n")
w("tab_calib.tex", body)

# ------------------------------------------------------------------ confirmatory set C vs T
mc, mt = fc["methods"], ft["methods"]
body = ("\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{C: 8 new areas (primary)} & & \\multicolumn{3}{c}{T: original test (non-conf.)} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){6-8}\nMethod & MAE & RMSE & PSNR$_\\text{p}$ & & MAE & RMSE & PSNR$_\\text{p}$ \\\\\n"
        " & ($10^{-2}$) & ($10^{-2}$) & (dB) & & ($10^{-2}$) & ($10^{-2}$) & (dB) \\\\\n\\midrule\n")
L = {"linear": "Linear interpolation", "regression": "Regression (registered)", "loo_gate": "LOO-gate$^\\dagger$"}
for m in ("linear", "regression", "loo_gate"):
    a, b = mc["all_samples"][m], mt["all_samples"][m]
    body += f"{L[m]} & {a['mae'] * 100:.3f} & {a['rmse'] * 100:.3f} & {a['psnr_pooled_mse']:.2f} & & {b['mae'] * 100:.3f} & {b['rmse'] * 100:.3f} & {b['psnr_pooled_mse']:.2f} \\\\\n"
body += "\\midrule\n\\multicolumn{8}{@{}l}{\\emph{C subset ($n$=1{,}187, every 9th sample), same samples for all rows}}\\\\\n"
Ls = {"linear": "Linear interpolation", "regression": "Regression (registered)", "diffusion_single": "Diffusion, 1 sample",
      "diffusion_mean": "Diffusion, ensemble mean (6)", "loo_gate": "LOO-gate$^\\dagger$"}
for m in ("linear", "regression", "diffusion_single", "diffusion_mean", "loo_gate"):
    a = mc["diffusion_subset"][m]
    body += f"{Ls[m]} & {a['mae'] * 100:.3f} & {a['rmse'] * 100:.3f} & {a['psnr_pooled_mse']:.2f} & & \\multicolumn{{3}}{{c}}{{}} \\\\\n"
body += "\\bottomrule\n\\end{tabular}\n"
w("tab_confirm.tex", body)

CN = {"confirm_01": "Iowa", "confirm_02": "Po valley", "confirm_03": "N.\\ China Plain", "confirm_04": "California", "confirm_05": "S\\~ao Paulo",
      "confirm_06": "Lincolnshire", "confirm_07": "Black Forest$^\\ddagger$", "confirm_08": "Madrid$^\\ddagger$"}
body = ("\\begin{tabular}{@{}lrcccc@{}}\n\\toprule\nArea & $n$ & Linear & Regr. & Gate$^\\dagger$ & Linear$-$gate [95\\% CI]\\\\\n"
        " & & \\multicolumn{3}{c}{MAE ($10^{-2}$)} & ($10^{-3}$) \\\\\n\\midrule\n")
for a, n in CN.items():
    r = fc["per_area"][a]
    d = r["linear_minus_gate"]
    body += (f"{n} & {th(r['n'])} & {r['mae_linear'] * 100:.3f} & {r['mae_regression'] * 100:.3f} & {r['mae_loo_gate'] * 100:.3f} & "
             f"{sg(d['mean_mae_reduction'] * 1e3)} [{sg(d['ci95'][0] * 1e3)}, {sg(d['ci95'][1] * 1e3)}] \\\\\n")
body += "\\bottomrule\n\\end{tabular}\n"
w("tab_confirm_area.tex", body)

# ------------------------------------------------------------------ leave-one-site-out (development sites), parsed from logs
log = open(ROOT / "experiments/logs/exp1_analysis.out").read()
c3 = open(ROOT / "experiments/logs/c3_adaptive.out").read()
from decimal import Decimal, ROUND_HALF_UP
loso = {}
for m in re.finditer(r"study_area_0(\d) [^\n]*?\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]e-3", log):
    loso[m.group(1)] = (int(m.group(2)), m.group(6), float(m.group(7)), float(m.group(8)), float(m.group(9)))
gate = {}
for m in re.finditer(r"^study_area_0(\d)\s+1\.0\s+(?:[\d.]+\s+){6}[\d.]+\s+([\d.]+)\s+[\d.]+\s*$", c3, re.M):
    gate[m.group(1)] = float(m.group(2))
assert len(loso) == 6 and len(gate) == 6, (loso, gate)
nm = {"3": "Balaton", "4": "Berlin", "5": "Phoenix", "6": "Landes", "7": "Nile Delta", "8": "Pampas"}
body = ("\\begin{tabular}{@{}lrccc@{}}\n\\toprule\nHeld-out site & $n$ & Regr.\\ ratio & Gain [95\\% CI] & Gate$^\\dagger$ \\\\\n"
        " & & (MAE/linear) & ($10^{-3}$) & ratio \\\\\n\\midrule\n")
for k in "345678":
    n, ratio, g, lo, hi = loso[k]
    r3 = Decimal(ratio).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    body += f"{nm[k]} & {th(n)} & {r3} & {sg(g)} [{sg(lo)}, {sg(hi)}] & {gate[k]:.3f} \\\\\n"
body += "\\bottomrule\n\\end{tabular}\n"
w("tab_loso.tex", body)
print("tables written to", OUT)
