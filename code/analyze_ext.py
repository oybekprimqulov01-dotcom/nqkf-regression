"""Compare E16 (extended grids) with E15 on the same five folds (first repetition).
Writes results/e16_summary.csv and prints the changes per data set and model."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
e15 = pd.read_csv(os.path.join(R, "e15_real.csv"))
e16 = pd.read_csv(os.path.join(R, "e16_real_extgrid.csv"))
e15 = e15[e15.repeat == 0]
key = ["dataset", "fold", "model"]
m = e16.merge(e15[key + ["r2", "params"]], on=key, suffixes=("_ext", "_orig"))
m["d_r2"] = m.r2_ext - m.r2_orig
s = m.groupby(["dataset", "model"]).agg(r2_orig=("r2_orig", "mean"), r2_ext=("r2_ext", "mean"), d_r2=("d_r2", "mean"),
                                         folds=("fold", "nunique")).reset_index()
s.to_csv(os.path.join(R, "e16_summary.csv"), index=False)
print(s.pivot(index="model", columns="dataset", values="d_r2").round(4))
print("\nlargest gains:\n", s.sort_values("d_r2", ascending=False).head(8).round(4).to_string(index=False))

# ranks over the six data sets, tree ensembles taken from E15 (no grid), kernel models from E16
trees = e15[e15.model.isin(["RF", "HGB"])].groupby(["dataset", "model"]).r2.mean().unstack()
ext = s.pivot(index="dataset", columns="model", values="r2_ext")
orig = s.pivot(index="dataset", columns="model", values="r2_orig")
for name, tab in [("original grids (fold set of repetition 1)", orig), ("extended grids", ext)]:
    t = pd.concat([tab, trees], axis=1).dropna()
    print(f"\nmean rank, {name}, {len(t)} data sets:\n", (-t).rank(axis=1).mean().sort_values().round(2).to_dict())

# where the selected values sit in the extended grids
def edge_counts(model, key_, grid):
    p = e16[e16.model == model].params.map(json.loads)
    v = p.map(lambda d: d.get(key_))
    return dict(lo=int((v == min(grid)).sum()), hi=int((v == max(grid)).sum()), n=len(v))
print("\nselected at the edge of the extended grid:")
for model, k, g in [("QKRR", "gamma", (0.1, 1.0)), ("QKRR", "alpha", (0.001, 1.0)), ("NQKF-R", "gamma", (0.1, 0.6)),
                    ("NQKF-R", "alpha", (0.003, 0.3)), ("PQK-KRR", "gamma_p", (0.3, 10.0)), ("KRR-RBF", "gamma", (0.01, 3.0)),
                    ("NQKF-T", "gamma", (0.05, 0.5)), ("NQKF-H", "gamma", (0.05, 0.5))]:
    print(model, k, edge_counts(model, k, g))

# LaTeX table: test R^2 with the extended grids and the change against the original grids (same five folds)
from realdata import PRETTY_REAL
order_ds = ["nuclear", "concrete", "energy", "airfoil", "wine", "ccpp"]
order_m = ["KRR-RBF", "QKRR", "PQK-KRR", "NysQKRR L=256", "NRF-R", "NQKF-R", "NQKF-T", "NQKF-H"]
lines = []
for mdl in order_m:
    cells = []
    for ds in order_ds:
        r = s[(s.dataset == ds) & (s.model == mdl)].iloc[0]
        cells.append(f"{r.r2_ext:.3f} ({r.d_r2:+.3f})" if abs(r.d_r2) >= 0.0005 else f"{r.r2_ext:.3f} (0.000)")
    lines.append(mdl.replace("L=256", "$L=256$") + " & " + " & ".join(cells) + "\\\\")
tab = ("\\begin{table}[h]\n\\caption{Real-world benchmark with extended hyper-parameter grids, on the five outer folds of the first "
       "repetition: test $R^2$ (mean of five folds) and, in brackets, its change against the original grids on the same folds. "
       "Tree ensembles have no grid and are not repeated.}\\label{tab:real_ext}\n\\centering\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n"
       "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\nModel & " + " & ".join(PRETTY_REAL[d] for d in order_ds) + "\\\\\n\\midrule\n"
       + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
os.makedirs(os.path.join(R, "tables"), exist_ok=True)
open(os.path.join(R, "tables", "tab_real_ext.tex"), "w").write(tab)
print("written tables/tab_real_ext.tex")
