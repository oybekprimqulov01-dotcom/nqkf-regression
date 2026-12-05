"""Tables for E15 (real-world benchmark): R^2 per model and data set, and paired tests."""
import glob, os
import numpy as np
import pandas as pd
from common import nb_corrected_ttest
from realdata import PRETTY_REAL, REAL

RES = os.environ.get("NQKF_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
ORDER = ["RF", "HGB", "KRR-RBF", "NRF-R", "QKRR", "PQK-KRR", "NysQKRR L=256", "NQKF-R", "NQKF-T", "NQKF-H"]
CLASSICAL = ["RF", "HGB", "KRR-RBF", "NRF-R"]
QUANTUM = ["QKRR", "PQK-KRR", "NysQKRR L=256", "NQKF-R", "NQKF-T", "NQKF-H"]
SHORT = {"NysQKRR L=256": "NysQKRR"}


def load():
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{RES}/e15_real_*.csv"))], ignore_index=True)
    df.to_csv(f"{RES}/e15_real.csv", index=False)
    return df


def pair(df, ds, a, b):
    x = df[(df.dataset == ds) & (df.model == a)].sort_values(["repeat", "fold"])
    y = df[(df.dataset == ds) & (df.model == b)].sort_values(["repeat", "fold"])
    t, p = nb_corrected_ttest(x.r2.values, y.r2.values, x.n_train.iloc[0], x.n_test.iloc[0])
    return x.r2.mean() - y.r2.mean(), p, int((x.r2.values > y.r2.values).sum()), len(x)


def fp(p):
    return "$<10^{-3}$" if p < 1e-3 else f"{p:.3f}"


def main():
    df = load()
    dsets = [d for d in REAL if d in set(df.dataset)]
    s = df.groupby(["dataset", "model"]).r2.agg(["mean", "std"])
    # R^2 table: rows = models, columns = data sets
    lines = []
    for m in ORDER:
        cells = []
        for d in dsets:
            mu, sd = s.loc[(d, m)]
            best = s.loc[d]["mean"].max()
            c = f"{mu:.3f}\\,$\\pm$\\,{sd:.3f}"
            cells.append(f"\\textbf{{{c}}}" if np.isclose(mu, best) else c)
        lines.append(f"{SHORT.get(m, m)} & " + " & ".join(cells) + " \\\\")
        if m == "NRF-R":
            lines.append("\\midrule")
    ranks = s["mean"].unstack().loc[dsets, ORDER].rank(axis=1, ascending=False).mean()
    open(f"{RES}/tables/tab_real.tex", "w").write("\n".join(lines))
    # tests
    rows = []
    for d in dsets:
        bc = max(CLASSICAL, key=lambda m: s.loc[(d, m), "mean"])
        bq = max(QUANTUM, key=lambda m: s.loc[(d, m), "mean"])
        dq, pq, wq, n = pair(df, d, bq, bc)
        cells = []
        for a, b in [("NQKF-R", "QKRR"), ("NQKF-R", "NRF-R"), ("NQKF-H", "RF")]:
            dd, pp, _, _ = pair(df, d, a, b)
            cells.append(f"{dd:+.3f} & {fp(pp)}")
        rows.append(f"{PRETTY_REAL[d]} & {bc} & {SHORT.get(bq, bq)} & {dq:+.3f} & {fp(pq)} & " + " & ".join(cells) + " \\\\")
    open(f"{RES}/tables/tab_real_tests.tex", "w").write("\n".join(rows))
    # summary for the text
    print(s["mean"].unstack().loc[dsets, ORDER].round(3).to_string())
    print(ranks.sort_values().round(2).to_string())
    print("\n".join(rows))
    sec = df.groupby(["dataset", "model"]).seconds.mean().unstack().loc[dsets, ORDER].round(1)
    print(sec.to_string())


if __name__ == "__main__":
    main()
