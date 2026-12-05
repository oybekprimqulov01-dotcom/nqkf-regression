"""E9: nested hyper-parameter search *under* finite shots and depolarising noise (fair re-tuning of both models)."""
import sys, time, json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from common import load, Scaled, metrics, inner_select
from nqrf import NystromForestRegressor, QKRR
from exp_main import quantum_teacher

SETTINGS = [(1024, 0.0), (1024, 0.01), (256, 0.0)]


def get(ds):
    return quantum_teacher() if ds == "qteacher" else load(ds)


def models(M, p2):
    return {
        "QKRR": (lambda gamma, alpha: QKRR(gamma=gamma, alpha=alpha, shots=M, p2=p2),
                 [dict(gamma=g, alpha=a) for g in (0.1, 0.2) for a in (0.03, 0.3, 1.0, 3.0)]),
        "NQKF-R": (lambda gamma, alpha, n_trees=20: NystromForestRegressor(n_trees=n_trees, n_landmarks=64, n_qubits=10,
                                                                            gamma=gamma, member="ridge", alpha=alpha,
                                                                            eta=1e-2, shots=M, p2=p2),
                   [dict(gamma=g, alpha=a) for g in (0.1, 0.2) for a in (0.03, 0.3, 1.0)]),
    }


def run(ds, M, p2, f, tr, te):
    X, y = get(ds)
    rows = []
    for name, (make, grid) in models(M, p2).items():
        g2 = [dict(g, n_trees=8) for g in grid] if name == "NQKF-R" else grid
        best = inner_select(make, g2, X[tr], y[tr], seed=f)
        best = {k: v for k, v in best.items() if k != "n_trees"}
        p = Scaled(make(**best)).fit(X[tr], y[tr]).predict(X[te])
        rows.append(dict(dataset=ds, shots=M, p2=p2, fold=f, model=name, params=json.dumps(best), **metrics(y[te], p)))
    return rows


if __name__ == "__main__":
    jobs = []
    for ds in ["friedman1", "diabetes", "qteacher"]:
        X, y = get(ds)
        for (M, p2) in SETTINGS:
            for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
                jobs.append((ds, M, p2, f, tr, te))
    res = Parallel(n_jobs=2, verbose=2)(delayed(run)(*j) for j in jobs)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(sys.argv[1], index=False)
    print(df.groupby(["dataset", "shots", "p2", "model"]).r2.agg(["mean", "std"]).round(3))
