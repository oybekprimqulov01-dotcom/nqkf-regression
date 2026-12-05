"""E7 (ambiguity decomposition) and E8 (Nystrom residual). Run from the results folder:
    PYTHONPATH=<code dir> python analysis_extra.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from common import load
from exp_main import quantum_teacher
from nqrf import NystromForestRegressor, inv_sqrt
from qkernel import iqp_states, fidelity_kernel


def get(ds):
    return quantum_teacher() if ds == "qteacher" else load(ds)


def e7(out="e7_ambiguity.csv"):
    cfgs = {"NQKF-R": dict(n_trees=30, n_landmarks=64, n_qubits=10, gamma=0.2, member="ridge", alpha=0.1, eta=1e-3),
            "NQKF-R q=6": dict(n_trees=30, n_landmarks=64, n_qubits=6, gamma=0.2, member="ridge", alpha=0.1, eta=1e-3),
            "NQKF-T": dict(n_trees=100, n_landmarks=48, n_qubits=6, gamma=0.2, member="tree")}
    rows = []
    for ds in ["diabetes", "friedman1", "qteacher"]:
        X, y = get(ds)
        for name, cfg in cfgs.items():
            for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
                mu, sd = X[tr].mean(0), X[tr].std(0)
                ym, ys = y[tr].mean(), y[tr].std()
                Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
                m = NystromForestRegressor(**cfg, seed=f).fit(Xtr, (y[tr] - ym) / ys)
                P = np.array([mem.predict(ker(Xte[:, S], Z) @ W) for (S, Z, W, ker, mem) in m.trees_]) * ys + ym
                fbar, yt = P.mean(0), y[te]
                mem_mse = ((P - yt) ** 2).mean(1)
                amb = ((P - fbar) ** 2).mean()
                ens_mse = ((fbar - yt) ** 2).mean()
                C = np.corrcoef(P - yt)
                rows.append(dict(dataset=ds, model=name, fold=f, member_r2=1 - mem_mse.mean() / yt.var(),
                                 ens_r2=1 - ens_mse / yt.var(), diversity_frac=amb / mem_mse.mean(),
                                 err_corr=C[np.triu_indices(len(P), 1)].mean()))
    pd.DataFrame(rows).to_csv(out, index=False)


def e8(out="e8_residual.csv"):
    rows, rng = [], np.random.default_rng(0)
    for ds in ["diabetes", "friedman1", "qteacher"]:
        X, y = get(ds)
        Xs = (X - X.mean(0)) / X.std(0)
        for q in (6, 10):
            for gamma in (0.1, 0.2, 0.4):
                for L in (8, 16, 32, 64, 128, 256):
                    res = []
                    for rep in range(5):
                        perm = rng.permutation(len(Xs))
                        tr, te = perm[:400], perm[400:]
                        S = np.sort(rng.choice(Xs.shape[1], q, replace=False))
                        Z = Xs[rng.choice(tr, L, replace=False)][:, S]
                        PZ, PT = iqp_states(Z, gamma), iqp_states(Xs[te][:, S], gamma)
                        F = fidelity_kernel(PT, PZ) @ inv_sqrt(fidelity_kernel(PZ, PZ) + 1e-3 * np.eye(L))
                        res.append(1 - (F ** 2).sum(1).mean())
                    rows.append(dict(dataset=ds, q=q, gamma=gamma, L=L, residual=float(np.mean(res))))
    pd.DataFrame(rows).to_csv(out, index=False)



def toy_example():
    """Worked 2-D example of Section 3 (Figure 'fig_toy'); returns grid R^2 of member 1 and of the ensemble."""
    rng = np.random.default_rng(11)
    Xt = rng.uniform(-2, 2, (300, 2))
    yt = np.sin(2 * Xt[:, 0]) * np.cos(Xt[:, 1]) + 0.1 * rng.standard_normal(300)
    m = NystromForestRegressor(n_trees=30, n_landmarks=16, n_qubits=2, gamma=0.5, member="ridge",
                               alpha=0.003, eta=1e-2, seed=3).fit(Xt, yt)
    g = np.linspace(-2, 2, 120)
    GX, GY = np.meshgrid(g, g)
    G = np.c_[GX.ravel(), GY.ravel()]
    truth = np.sin(2 * G[:, 0]) * np.cos(G[:, 1])
    S, Z, W, ker, mem = m.trees_[0]
    p1 = mem.predict(ker(G[:, S], Z) @ W)
    pT = m.predict(G)
    r2 = lambda p: 1 - ((p - truth) ** 2).mean() / truth.var()
    return r2(p1), r2(pT)


def e10(out="e10_alignment.csv"):
    """Kernel-target alignment of IQP and Gaussian kernels and geometric difference g(K_C || K_Q)."""
    from sklearn.metrics.pairwise import rbf_kernel

    def centred(K):
        n = len(K)
        H = np.eye(n) - 1 / n
        return H @ K @ H

    def alignment(K, y):
        Kc, yc = centred(K), y - y.mean()
        return float(yc @ Kc @ yc / (np.linalg.norm(Kc) * (yc @ yc)))

    def sqrtm_psd(A):
        w, V = np.linalg.eigh((A + A.T) / 2)
        return (V * np.sqrt(np.clip(w, 0, None))) @ V.T

    def geo_diff(KC, KQ, lam=1.0):
        n = len(KC)
        KC, KQ = KC * n / np.trace(KC), KQ * n / np.trace(KQ)
        S = sqrtm_psd(KQ)
        M = S @ np.linalg.solve(KC + lam * np.eye(n), S)
        return float(np.sqrt(np.linalg.eigvalsh((M + M.T) / 2).max()))

    sel_q = {"diabetes": 0.1, "friedman1": 0.2, "friedman2": 0.1, "friedman3": 0.1, "qteacher": 0.2}
    rows = []
    for ds in sel_q:
        X, y = get(ds)
        Xs, ys = (X - X.mean(0)) / X.std(0), (y - y.mean()) / y.std()
        KQ = fidelity_kernel(*(2 * [iqp_states(Xs, sel_q[ds])]))
        for gq in (0.1, 0.2, 0.4):
            rows.append(dict(dataset=ds, kernel=f"IQP gamma={gq}",
                             alignment=alignment(fidelity_kernel(*(2 * [iqp_states(Xs, gq)])), ys)))
        for gc in (0.01, 0.03, 0.1, 0.3):
            KC = rbf_kernel(Xs, gamma=gc)
            rows.append(dict(dataset=ds, kernel=f"RBF gamma={gc}", alignment=alignment(KC, ys), geo_diff=geo_diff(KC, KQ)))
    pd.DataFrame(rows).to_csv(out, index=False)


def e13(out="e13_refined_bound.csv", L=64, delta=0.05, reps=5):
    """Observed Nystrom feature error vs Theorem 1 (entrywise) and Theorem 2 (spectral) bounds, Friedman-1."""
    from nqrf import psd_project
    X, y = load("friedman1")
    Xs = (X - X.mean(0)) / X.std(0)
    rng, rows = np.random.default_rng(5), []
    for rep in range(reps):
        Z = Xs[rng.choice(len(Xs), L, replace=False)]
        PZ, PX = iqp_states(Z, 0.2), iqp_states(Xs, 0.2)
        K, kx = fidelity_kernel(PZ, PZ), fidelity_kernel(PX, PZ)
        n, iu = len(Xs), np.triu_indices(L, 1)
        v = np.array([(K[a] * (1 - K[a])).sum() - K[a, a] * (1 - K[a, a]) for a in range(L)])
        for M in (16, 64, 256, 1024, 4096, 16384):
            Kh = np.zeros_like(K); Kh[iu] = rng.binomial(M, K[iu]) / M; Kh = Kh + Kh.T; np.fill_diagonal(Kh, 1)
            kxh = rng.binomial(M, kx) / M
            u = np.log(4 * L / delta)
            tau = np.sqrt(2 * v.max() / M * u) + 2 * u / (3 * M)
            rho = np.sqrt((kx * (1 - kx)).sum(1).max() / M) + np.sqrt(L * np.log(2 * n / delta) / (2 * M))
            dK = np.linalg.norm(psd_project(Kh) - K, 2)
            dk = np.linalg.norm(kxh - kx, axis=1).max()
            epsinf = max(np.abs(Kh - K).max(), np.abs(kxh - kx).max())
            for eta in (0.01, 0.1):
                W, Wh = inv_sqrt(K + eta * np.eye(L)), inv_sqrt(psd_project(Kh) + eta * np.eye(L))
                rows.append(dict(rep=rep, M=M, eta=eta, err=np.linalg.norm(kxh @ Wh - kx @ W, axis=1).max(),
                                 thm1=np.sqrt(L) * epsinf * (eta ** -0.5 + 0.5 * L * eta ** -1.5),
                                 thm3_det=eta ** -0.5 * dk + dK / (2 * eta), thm3_prob=eta ** -0.5 * rho + tau / eta))
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    e7()
    e8()
    e10()
    e13()
    print("toy example grid R^2 (member 1, ensemble):", toy_example())
