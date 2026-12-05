"""E15: real-world regression benchmark (3 x 5-fold CV, inner-CV hyper-parameter selection).

Models: the E2 roster (classical baselines, exact QKRR, NQKF variants) plus the strongest
quantum baselines from E11 (projected quantum kernel KRR and single Nystrom QKRR, L=256).
Usage: python exp_real.py OUT.csv dataset [dataset ...]
"""
import sys, json, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from common import splits, Scaled, metrics, inner_select
import exp_main
import exp_v2
from realdata import load_real


def roster():
    m = dict(exp_main.models())
    v2 = exp_v2.models()
    m["PQK-KRR"] = v2["PQK-KRR"]
    m["NysQKRR L=256"] = v2["NysQKRR L=256"]
    return m


CHEAP_INNER = dict(exp_main.CHEAP_INNER)


def run_fold(ds, r, f, tr, te):
    X, y = load_real(ds)
    rows = []
    for name, (make, grid) in roster().items():
        t0 = time.time()
        if grid is None:
            best = {}
        elif name in CHEAP_INNER:
            best = inner_select(make, [dict(g, n_trees=CHEAP_INNER[name]) for g in grid], X[tr], y[tr], seed=r * 10 + f)
            best = {k: v for k, v in best.items() if k != "n_trees"}
        else:
            best = inner_select(make, grid, X[tr], y[tr], seed=r * 10 + f)
        m = Scaled(make(**best)).fit(X[tr], y[tr])
        p = m.predict(X[te])
        row = dict(dataset=ds, repeat=r, fold=f, model=name, params=json.dumps(best), seconds=time.time() - t0,
                   n_train=len(tr), n_test=len(te), **metrics(y[te], p))
        if hasattr(m.model, "n_circuits_train_"):
            row["circuits_train"] = m.model.n_circuits_train_
        rows.append(row)
    return rows


if __name__ == "__main__":
    out, names = sys.argv[1], sys.argv[2:]
    jobs = []
    for ds in names:
        X, y = load_real(ds)
        print(ds, X.shape, flush=True)
        for (r, f, tr, te) in splits(len(y), 3, 5):
            jobs.append((ds, r, f, tr, te))
    res = Parallel(n_jobs=2, verbose=5)(delayed(run_fold)(*j) for j in jobs)
    df = pd.DataFrame([row for rows in res for row in rows])
    df.to_csv(out, index=False)
    print(df.groupby(["dataset", "model"]).r2.agg(["mean", "std"]).round(3))
