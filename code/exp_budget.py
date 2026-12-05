"""E12: equal-circuit-budget comparison at N=4000 (Friedman-1 and QTeacher): exact QKRR, NQKF-R with different
(T, L), and single Nystrom QKRR with a matched landmark count; exact kernels and M=1024 shots.
alpha is chosen on a 20% validation split of each training fold from {0.03, 0.3, 3}; gamma = 0.2 throughout."""
import sys, time
import numpy as np
import pandas as pd
from sklearn.datasets import make_friedman1
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from nqrf import NystromForestRegressor, QuantumKernel, psd_project, inv_sqrt
from exp_main import quantum_teacher

ALPHAS = (0.03, 0.3, 3.0)
GAMMA = 0.2


def data(name, N=4000):
    if name == "friedman1":
        return make_friedman1(N, 10, noise=1.0, random_state=1)
    return quantum_teacher(N=N, seed=7)


def standardise(Xtr, Xte, ytr):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    return (Xtr - mu) / sd, (Xte - mu) / sd, ytr.mean(), ytr.std()


def qkrr(Xtr, ytr, Xte, shots, seed):
    ker = QuantumKernel(GAMMA, shots=shots, seed=seed)
    K = psd_project(ker(Xtr, Xtr, symmetric=True))
    n = len(Xtr); cut = int(0.8 * n)
    best, bs = None, -np.inf
    for a in ALPHAS:  # validation on the already-measured kernel
        A = K[:cut, :cut]; c = np.linalg.solve(A + a * np.eye(cut), ytr[:cut] - ytr[:cut].mean())
        s = r2_score(ytr[cut:], K[cut:, :cut] @ c + ytr[:cut].mean())
        if s > bs: best, bs = a, s
    c = np.linalg.solve(K + best * np.eye(n), ytr - ytr.mean())
    pred = ker(Xte, Xtr) @ c + ytr.mean()
    return pred, n * (n - 1) // 2, best


def nys_single(Xtr, ytr, Xte, L, shots, seed):
    rng = np.random.default_rng(seed)
    ker = QuantumKernel(GAMMA, shots=shots, seed=seed)
    Z = Xtr[rng.choice(len(Xtr), L, replace=False)]
    W = inv_sqrt(psd_project(ker(Z, Z, symmetric=True)) + 1e-2 * np.eye(L))
    F = ker(Xtr, Z) @ W
    n = len(Xtr); cut = int(0.8 * n)
    def fit(Fa, ya, a):
        m, b = Fa.mean(0), ya.mean()
        w = np.linalg.solve((Fa - m).T @ (Fa - m) + a * np.eye(L), (Fa - m).T @ (ya - b))
        return lambda G: (G - m) @ w + b
    best, bs = None, -np.inf
    for a in ALPHAS:
        s = r2_score(ytr[cut:], fit(F[:cut], ytr[:cut], a)(F[cut:]))
        if s > bs: best, bs = a, s
    pred = fit(F, ytr, best)(ker(Xte, Z) @ W)
    return pred, L * (L - 1) // 2 + n * L, best


def nqkf(Xtr, ytr, Xte, T, L, shots, seed):
    n = len(Xtr); cut = int(0.8 * n)
    best, bs = None, -np.inf
    for a in ALPHAS:
        m = NystromForestRegressor(n_trees=T, n_landmarks=L, n_qubits=10, gamma=GAMMA, member="ridge", alpha=a,
                                   eta=1e-2, shots=shots, seed=seed).fit(Xtr[:cut], ytr[:cut])
        s = r2_score(ytr[cut:], m.predict(Xtr[cut:]))
        if s > bs: best, bs = a, s
    m = NystromForestRegressor(n_trees=T, n_landmarks=L, n_qubits=10, gamma=GAMMA, member="ridge", alpha=best,
                               eta=1e-2, shots=shots, seed=seed).fit(Xtr, ytr)
    return m.predict(Xte), m.n_circuits_train_, best


CONFIGS = [("QKRR (exact kernel)", "qkrr", {}),
           ("NQKF-R T=30, L=64", "nqkf", dict(T=30, L=64)),
           ("Nystrom QKRR L=1000", "nys", dict(L=1000)),
           ("NQKF-R T=10, L=64", "nqkf", dict(T=10, L=64)),
           ("NQKF-R T=3, L=200", "nqkf", dict(T=3, L=200)),
           ("Nystrom QKRR L=370", "nys", dict(L=370))]

if __name__ == "__main__":
    rows = []
    for ds in ["friedman1", "qteacher"]:
        X, y = data(ds)
        for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
            Xtr, Xte, ym, ys = standardise(X[tr], X[te], y[tr])
            ytr = (y[tr] - ym) / ys
            for shots in (None, 1024):
                for name, kind, kw in CONFIGS:
                    t0 = time.time()
                    if kind == "qkrr":
                        p, circ, a = qkrr(Xtr, ytr, Xte, shots, f)
                    elif kind == "nys":
                        p, circ, a = nys_single(Xtr, ytr, Xte, kw["L"], shots, f)
                    else:
                        p, circ, a = nqkf(Xtr, ytr, Xte, kw["T"], kw["L"], shots, f)
                    rows.append(dict(dataset=ds, fold=f, shots=shots if shots else np.inf, model=name, alpha=a,
                                     r2=r2_score(y[te], p * ys + ym), circuits_train=circ, seconds=time.time() - t0))
                    print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(sys.argv[1], index=False)
    print(df.groupby(["dataset", "shots", "model"])[["r2", "circuits_train"]].mean().round(3))
