"""E16: real-world benchmark with extended hyper-parameter grids.

Same models and inner 3-fold selection as E15 (exp_real.py), on the five folds of its first repetition, but every kernel model searches a grid
that extends beyond the edges selected in E15 (larger bandwidths, smaller ridge penalties).
Tree ensembles (RF, HGB) have no grid and are not re-run.
Usage: python exp_real_ext.py OUT.csv dataset [dataset ...]
"""
import sys, json, time
import pandas as pd
from joblib import Parallel, delayed
from sklearn.kernel_ridge import KernelRidge
from common import splits, Scaled, metrics, inner_select
from nqrf import NystromForestRegressor, QKRR
import exp_v2
from realdata import load_real

A6 = (0.001, 0.003, 0.01, 0.03, 0.3, 1.0)
A4 = (0.003, 0.01, 0.03, 0.3)
PQKRR, NysQKRR = exp_v2.PQKRR, exp_v2.NysQKRR


def roster():
    return {
        "KRR-RBF": (lambda gamma, alpha: KernelRidge(kernel="rbf", gamma=gamma, alpha=alpha),
                    [dict(gamma=g, alpha=a) for g in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0) for a in A6]),
        "QKRR": (lambda gamma, alpha: QKRR(gamma=gamma, alpha=alpha),
                 [dict(gamma=g, alpha=a) for g in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0) for a in A6]),
        "NRF-R": (lambda gamma, alpha, n_trees=30: NystromForestRegressor(kernel="rbf", n_trees=n_trees, n_landmarks=64,
                                                                           n_qubits=10, gamma=gamma, member="ridge", alpha=alpha),
                  [dict(gamma=g, alpha=a) for g in (0.03, 0.1, 0.3, 1.0) for a in A4]),
        "NQKF-R": (lambda gamma, alpha, n_trees=30: NystromForestRegressor(n_trees=n_trees, n_landmarks=64, n_qubits=10,
                                                                            gamma=gamma, member="ridge", alpha=alpha),
                   [dict(gamma=g, alpha=a) for g in (0.1, 0.2, 0.4, 0.6) for a in A4]),
        "NQKF-T": (lambda gamma, n_trees=100: NystromForestRegressor(n_trees=n_trees, n_landmarks=48, n_qubits=6,
                                                                      gamma=gamma, member="tree"),
                   [dict(gamma=g) for g in (0.05, 0.1, 0.2, 0.5)]),
        "NQKF-H": (lambda gamma, n_trees=100: NystromForestRegressor(n_trees=n_trees, n_landmarks=48, n_qubits=6,
                                                                      gamma=gamma, member="tree", hybrid=True),
                   [dict(gamma=g) for g in (0.05, 0.1, 0.2, 0.5)]),
        "PQK-KRR": (lambda gamma, gamma_p, alpha: PQKRR(gamma=gamma, gamma_p=gamma_p, alpha=alpha),
                    [dict(gamma=g, gamma_p=gp, alpha=a) for g in (0.2, 0.5) for gp in (0.3, 1.0, 3.0, 10.0)
                     for a in (0.003, 0.01, 0.03, 0.3, 1.0)]),
        "NysQKRR L=256": (lambda gamma, alpha: NysQKRR(gamma=gamma, alpha=alpha, n_landmarks=256),
                          [dict(gamma=g, alpha=a) for g in (0.1, 0.2, 0.4, 0.6, 0.8) for a in A4]),
    }


CHEAP_INNER = {"NRF-R": 10, "NQKF-R": 10, "NQKF-T": 30, "NQKF-H": 30}


def run_fold(ds, r, f, tr, te, names=None):
    X, y = load_real(ds)
    rows = []
    for name, (make, grid) in roster().items():
        if names and name not in names:
            continue
        t0 = time.time()
        if name in CHEAP_INNER:
            best = inner_select(make, [dict(g, n_trees=CHEAP_INNER[name]) for g in grid], X[tr], y[tr], seed=r * 10 + f)
            best = {k: v for k, v in best.items() if k != "n_trees"}
        else:
            best = inner_select(make, grid, X[tr], y[tr], seed=r * 10 + f)
        m = Scaled(make(**best)).fit(X[tr], y[tr])
        p = m.predict(X[te])
        rows.append(dict(dataset=ds, repeat=r, fold=f, model=name, params=json.dumps(best), seconds=time.time() - t0,
                         n_train=len(tr), n_test=len(te), **metrics(y[te], p)))
    return rows


if __name__ == "__main__":
    # sensitivity check on the first repetition of E15 (same five folds); rows are appended fold by fold
    out, names = sys.argv[1], sys.argv[2:]
    import os
    done = set()
    if os.path.exists(out):
        old = pd.read_csv(out); done = set(zip(old.dataset, old.repeat, old.fold))
    jobs = []
    for ds in names:
        X, y = load_real(ds)
        for (r, f, tr, te) in splits(len(y), 1, 5):
            if (ds, r, f) not in done:
                jobs.append((ds, r, f, tr, te))
    print("jobs", len(jobs), flush=True)
    for rows in Parallel(n_jobs=2, return_as="generator_unordered")(delayed(run_fold)(*j) for j in jobs):
        pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(rows[0]["dataset"], rows[0]["fold"], "done", flush=True)
    df = pd.read_csv(out)
    print(df.groupby(["dataset", "model"]).r2.agg(["mean", "std"]).round(3))
