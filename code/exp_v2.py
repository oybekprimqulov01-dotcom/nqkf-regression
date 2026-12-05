"""E11: extended benchmark -- wider bandwidth grids for the quantum models, a projected quantum kernel (PQK)
baseline and single (non-ensemble) Nystrom quantum KRR, on the same 3x5 outer folds as E2."""
import sys, time, json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
from common import splits, Scaled, metrics, inner_select
from nqrf import NystromForestRegressor, QKRR, psd_project, inv_sqrt
from qkernel import iqp_states, fidelity_kernel, pauli_expectations, projected_kernel
from exp_main import load_any, DATASETS

GAMMAS = (0.02, 0.05, 0.1, 0.2, 0.4)


class PQKRR(BaseEstimator, RegressorMixin):
    """Kernel ridge regression with the projected quantum kernel of the IQP embedding."""

    def __init__(self, gamma=0.2, gamma_p=1.0, alpha=0.3):
        self.gamma, self.gamma_p, self.alpha = gamma, gamma_p, alpha

    def fit(self, X, y):
        self.E_ = pauli_expectations(iqp_states(X, self.gamma))
        K = projected_kernel(self.E_, self.E_, self.gamma_p)
        self.mu_ = y.mean()
        self.a_ = np.linalg.solve(K + self.alpha * np.eye(len(K)), y - self.mu_)
        return self

    def predict(self, X):
        return projected_kernel(pauli_expectations(iqp_states(X, self.gamma)), self.E_, self.gamma_p) @ self.a_ + self.mu_


class NysQKRR(BaseEstimator, RegressorMixin):
    """Single Nystrom quantum KRR: all inputs on one embedding, L uniform landmarks, ridge on Nystrom features."""

    def __init__(self, gamma=0.2, alpha=0.3, n_landmarks=64, eta=1e-3, seed=0):
        self.gamma, self.alpha, self.n_landmarks, self.eta, self.seed = gamma, alpha, n_landmarks, eta, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        L = min(self.n_landmarks, len(X))
        self.PZ_ = iqp_states(X[rng.choice(len(X), L, replace=False)], self.gamma)
        self.W_ = inv_sqrt(psd_project(fidelity_kernel(self.PZ_, self.PZ_)) + self.eta * np.eye(L))
        F = fidelity_kernel(iqp_states(X, self.gamma), self.PZ_) @ self.W_
        self.Fm_, self.ym_ = F.mean(0), y.mean()
        Fc = F - self.Fm_
        self.w_ = np.linalg.solve(Fc.T @ Fc + self.alpha * np.eye(L), Fc.T @ (y - self.ym_))
        return self

    def predict(self, X):
        F = fidelity_kernel(iqp_states(X, self.gamma), self.PZ_) @ self.W_
        return (F - self.Fm_) @ self.w_ + self.ym_


def models():
    return {
        "QKRR (ext. grid)": (lambda gamma, alpha: QKRR(gamma=gamma, alpha=alpha),
                             [dict(gamma=g, alpha=a) for g in GAMMAS for a in (0.03, 0.3, 1.0)]),
        "NQKF-R (ext. grid)": (lambda gamma, alpha, n_trees=30: NystromForestRegressor(n_trees=n_trees, n_landmarks=64, n_qubits=10,
                                                                                        gamma=gamma, member="ridge", alpha=alpha),
                               [dict(gamma=g, alpha=a) for g in GAMMAS for a in (0.03, 0.3)]),
        "PQK-KRR": (lambda gamma, gamma_p, alpha: PQKRR(gamma=gamma, gamma_p=gamma_p, alpha=alpha),
                    [dict(gamma=g, gamma_p=gp, alpha=a) for g in (0.2, 0.5) for gp in (0.1, 0.3, 1.0) for a in (0.03, 0.3, 1.0)]),
        "NysQKRR L=64": (lambda gamma, alpha: NysQKRR(gamma=gamma, alpha=alpha, n_landmarks=64),
                         [dict(gamma=g, alpha=a) for g in GAMMAS for a in (0.03, 0.3)]),
        "NysQKRR L=256": (lambda gamma, alpha: NysQKRR(gamma=gamma, alpha=alpha, n_landmarks=256),
                          [dict(gamma=g, alpha=a) for g in GAMMAS for a in (0.03, 0.3)]),
    }


def run_fold(ds, r, f, tr, te):
    X, y = load_any(ds)
    rows = []
    for name, (make, grid) in models().items():
        t0 = time.time()
        if name.startswith("NQKF"):
            best = inner_select(make, [dict(g, n_trees=10) for g in grid], X[tr], y[tr], seed=r * 10 + f)
            best = {k: v for k, v in best.items() if k != "n_trees"}
        else:
            best = inner_select(make, grid, X[tr], y[tr], seed=r * 10 + f)
        p = Scaled(make(**best)).fit(X[tr], y[tr]).predict(X[te])
        rows.append(dict(dataset=ds, repeat=r, fold=f, model=name, params=json.dumps(best), seconds=time.time() - t0,
                         n_train=len(tr), n_test=len(te), **metrics(y[te], p)))
    return rows


if __name__ == "__main__":
    jobs = []
    for ds in DATASETS:
        X, y = load_any(ds)
        for (r, f, tr, te) in splits(len(y), 3, 5):
            jobs.append((ds, r, f, tr, te))
    res = Parallel(n_jobs=2, verbose=5)(delayed(run_fold)(*j) for j in jobs)
    df = pd.DataFrame([row for rows in res for row in rows])
    df.to_csv(sys.argv[1], index=False)
    print(df.groupby(["dataset", "model"]).r2.agg(["mean", "std"]).round(3))
