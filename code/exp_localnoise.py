"""E14: NQKF-R under a gate-level noise model calibrated to published superconducting-device figures
(density-matrix simulation, q = 6 qubits per member).

For each data set and fold the same members (bootstrap, feature subset, landmarks) are built once and their
kernels evaluated under: ideal; ideal + 1024 shots; 'current' device noise; 'current' + 1024 shots;
'4x' noise; '4x' + 1024 shots; and a global depolarising model whose fidelity lambda is fitted to the
'current' noisy landmark kernels (to test whether the global model of Proposition 5 captures local noise).
alpha is chosen on a 20% validation split from ALPHAS; results with the fixed alpha=0.1 are also stored.
"""
import sys, json, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from qkernel import iqp_states, fidelity_kernel
from nqrf import psd_project, inv_sqrt
from noisy_dm import noisy_kernel
from exp_main import load_any

Q, L, T, GAMMA, ETA, SHOTS = 6, 24, 5, 0.2, 1e-2, 1024
ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
# average gate infidelities r -> depolarising probabilities p = r d/(d-1)
CURRENT = dict(p1=2 * 2.3e-4, p2=4 / 3 * 2.0e-3, ro=1.2e-2, zeta=0.01)   # Heron-r2-like medians (2026)
NOISY4 = dict(p1=2 * 9.2e-4, p2=4 / 3 * 8.0e-3, ro=3.0e-2, zeta=0.03)    # roughly four times worse


def ideal_kernel(A, B, symmetric=False):
    K = fidelity_kernel(iqp_states(A, GAMMA), iqp_states(B, GAMMA))
    if symmetric:
        np.fill_diagonal(K, 1.0)
    return K


def shots(K, rng, symmetric=False):
    Kh = rng.binomial(SHOTS, np.clip(K, 0, 1)) / SHOTS
    if symmetric:
        iu = np.triu_indices(len(K), 1)
        S = np.eye(len(K)); S[iu] = Kh[iu]; S[(iu[1], iu[0])] = Kh[iu]
        return S
    return Kh


def run(ds, f, tr, te):
    X, y = load_any(ds)
    rng = np.random.default_rng(100 + f)
    perm = rng.permutation(tr)
    fit, val = perm[: int(0.8 * len(tr))], perm[int(0.8 * len(tr)):]
    mu, sd = X[fit].mean(0), X[fit].std(0)
    Xs = (X - mu) / sd
    ym, ys = y[fit].mean(), y[fit].std()
    yfit = (y[fit] - ym) / ys
    members = []
    for t in range(T):
        boot = rng.integers(0, len(fit), len(fit))
        S = np.sort(rng.choice(X.shape[1], Q, replace=False))
        ub = np.unique(Xs[fit][boot][:, S], axis=0)
        Z = ub[rng.choice(len(ub), L, replace=False)]
        ub_idx, inv = np.unique(boot, return_inverse=True)
        members.append(dict(boot=boot, S=S, Z=Z, ub_idx=ub_idx, inv=inv.ravel()))
    # kernel matrices per condition: landmark matrix and rows for (fit-bootstrap, val, test)
    conds = {}
    for name, noise in [("ideal", None), ("current", CURRENT), ("4x", NOISY4)]:
        mats = []
        for m in members:
            S, Z = m["S"], m["Z"]
            pts = np.vstack([Xs[fit][m["ub_idx"]][:, S], Xs[val][:, S], Xs[te][:, S]])
            if noise is None:
                KZ, Kx = ideal_kernel(Z, Z, True), ideal_kernel(pts, Z)
            else:
                KZ, Kx = noisy_kernel(Z, Z, GAMMA, noise, symmetric=True), noisy_kernel(pts, Z, GAMMA, noise)
            mats.append((KZ, Kx))
        conds[name] = mats
    # global depolarising model with lambda fitted to the 'current' landmark kernels
    iu = np.triu_indices(L, 1)
    kid = np.concatenate([conds["ideal"][t][0][iu] for t in range(T)])
    knz = np.concatenate([conds["current"][t][0][iu] for t in range(T)])
    lam, c = np.polyfit(kid, knz, 1)
    fit_r2 = 1 - np.var(knz - (lam * kid + c)) / np.var(knz)
    glob = []
    for (KZ, Kx) in conds["ideal"]:
        KZg = lam * KZ + c; np.fill_diagonal(KZg, 1.0)
        glob.append((KZg, lam * Kx + c))
    conds["global (fitted)"] = glob
    for name in ["ideal", "current", "4x"]:
        r2 = np.random.default_rng(7 + f)
        conds[name + " + shots"] = [(shots(KZ, r2, True), shots(Kx, r2)) for (KZ, Kx) in conds[name]]
    rows = []
    nv = len(val)
    for name, mats in conds.items():
        preds = {a: (np.zeros(nv), np.zeros(len(te))) for a in ALPHAS}
        for m, (KZ, Kx) in zip(members, mats):
            W = inv_sqrt(psd_project(KZ) + ETA * np.eye(L))
            F = Kx @ W
            nu = len(m["ub_idx"])
            Ff, Fv, Ft = F[:nu][m["inv"]], F[nu:nu + nv], F[nu + nv:]
            yb = yfit[m["boot"]]
            mF, mb = Ff.mean(0), yb.mean()
            G = (Ff - mF).T @ (Ff - mF); g = (Ff - mF).T @ (yb - mb)
            for a in ALPHAS:
                w = np.linalg.solve(G + a * np.eye(L), g)
                preds[a][0][:] += ((Fv - mF) @ w + mb) / T
                preds[a][1][:] += ((Ft - mF) @ w + mb) / T
        yv = (y[val] - ym) / ys
        best = max(ALPHAS, key=lambda a: r2_score(yv, preds[a][0]))
        rows.append(dict(dataset=ds, fold=f, condition=name, alpha=best,
                         r2_tuned=r2_score(y[te], preds[best][1] * ys + ym),
                         r2_fixed=r2_score(y[te], preds[0.1][1] * ys + ym),
                         lam_fit=lam, c_fit=c, affine_fit_r2=fit_r2))
    return rows


if __name__ == "__main__":
    jobs = []
    for ds in ["friedman1", "diabetes", "qteacher"]:
        X, y = load_any(ds)
        for f, (tr, te) in enumerate(KFold(3, shuffle=True, random_state=0).split(X)):
            jobs.append((ds, f, tr, te))
    res = Parallel(n_jobs=2, verbose=5)(delayed(run)(*j) for j in jobs)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(sys.argv[1], index=False)
    print(df.groupby(["dataset", "condition"])[["r2_tuned", "r2_fixed"]].mean().round(3))
    print(df.groupby("dataset")[["lam_fit", "c_fit", "affine_fit_r2"]].mean().round(4))
