"""Auxiliary experiments: E1 concentration, E3 shots + bound, E4 depolarizing noise,
E5 ablations, E6 sample-size curves and circuit counts."""
import sys, time, json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score
from common import load, Scaled, metrics
from nqrf import NystromForestRegressor, QKRR, psd_project, inv_sqrt
from qkernel import iqp_states, fidelity_kernel, product_kernel, n_two_qubit_gates
from exp_main import quantum_teacher


def cv_r2(make, X, y, k=5, seed=0):
    sc = []
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        m = Scaled(make()).fit(X[tr], y[tr])
        sc.append(r2_score(y[te], m.predict(X[te])))
    return float(np.mean(sc)), float(np.std(sc))


def get(ds):
    return quantum_teacher() if ds == "qteacher" else load(ds)


# ---------------------------------------------------------------- E1
def e1(out):
    rng = np.random.default_rng(0)
    rows = []
    for n in range(2, 17, 2):
        m = 120 if n <= 12 else 80
        X = rng.standard_normal((m, n))
        iu = np.triu_indices(m, 1)
        for label, K in [
            ("IQP, gamma=0.5", lambda: fidelity_kernel(*(2 * [iqp_states(X, 0.5)]))),
            ("IQP, gamma=0.5/sqrt(n/2)", lambda: fidelity_kernel(*(2 * [iqp_states(X, 0.5 / np.sqrt(n / 2))]))),
            ("Product, gamma=0.5", lambda: product_kernel(X, X, 0.5)),
            ("IQP subset q=6, gamma=0.5", None),
        ]:
            if K is None:
                if n < 6:
                    continue
                vals = []
                for t in range(10):
                    S = rng.choice(n, 6, replace=False)
                    P = iqp_states(X[:, S], 0.5)
                    vals.append(fidelity_kernel(P, P)[iu])
                v = np.concatenate(vals)
            else:
                v = K()[iu]
            rows.append(dict(n=n, embedding=label, mean=float(v.mean()), var=float(v.var()),
                             q90=float(np.quantile(v, 0.9))))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


# ---------------------------------------------------------------- E3
BASE = dict(n_trees=20, n_landmarks=64, n_qubits=10, gamma=0.2, member="ridge", alpha=0.1)


def feature_error(ds, shots_list, eta_list, seed=0):
    X, y = get(ds)
    Xs = (X - X.mean(0)) / X.std(0)
    ys = (y - y.mean()) / y.std()
    rows = []
    for eta in eta_list:
        ex = NystromForestRegressor(**dict(BASE, eta=eta, seed=seed)).fit(Xs, ys)
        for M in shots_list:
            sh = NystromForestRegressor(**dict(BASE, eta=eta, seed=seed, shots=M)).fit(Xs, ys)
            for t in range(3):
                S, Z, W, ker, _ = ex.trees_[t]
                S2, Z2, W2, ker2, _ = sh.trees_[t]
                assert np.array_equal(S, S2) and np.allclose(Z, Z2)
                L = len(Z)
                Kx = ker(Xs[:, S], Z)
                Kxh = ker2(Xs[:, S], Z)
                KLL = ker(Z, Z, symmetric=True)
                KLLh = ker2(Z, Z, symmetric=True)
                eps = max(np.abs(Kxh - Kx).max(), np.abs(KLLh - KLL).max())
                err = np.linalg.norm(Kxh @ W2 - Kx @ W, axis=1)
                bound = np.sqrt(L) * eps / np.sqrt(eta) + 0.5 * eta ** -1.5 * L * np.sqrt(L) * eps
                # refined (data-dependent) bound using spectral rather than Frobenius norms
                dW = np.linalg.norm(W2 - W, 2)
                rows.append(dict(dataset=ds, eta=eta, shots=M, member=t, L=L, eps_inf=float(eps),
                                 err_mean=float(err.mean()), err_max=float(err.max()), bound=float(bound),
                                 dW=float(dW), dW_bound=float(0.5 * eta ** -1.5 * L * eps)))
            print(rows[-1], flush=True)
    return rows


def e3(out_err, out_acc, skip_err=False):
    rows = []
    for ds in ([] if skip_err else ["friedman1", "diabetes"]):
        rows += feature_error(ds, [16, 64, 256, 1024, 4096, 16384], [1e-3, 1e-2, 1e-1])
    if out_err is not None:
        pd.DataFrame(rows).to_csv(out_err, index=False)
    # how often is the raw (unprojected) estimate too indefinite for (K + eta I)^{-1/2} to exist?
    from nqrf import QuantumKernel
    neg = []
    for ds in ["friedman1", "diabetes"]:
        X, y = get(ds)
        Xs = (X - X.mean(0)) / X.std(0)
        rng = np.random.default_rng(0)
        for M in [16, 64, 256, 1024, 4096, 16384]:
            for eta in [1e-3, 1e-2, 1e-1]:
                lm = []
                for rep in range(20):
                    Z = Xs[rng.choice(len(Xs), 64, replace=False)]
                    K = QuantumKernel(0.2, shots=M, seed=rep)(Z, Z, symmetric=True)
                    lm.append(np.linalg.eigvalsh(0.5 * (K + K.T)).min())
                lm = np.array(lm)
                neg.append(dict(dataset=ds, shots=M, eta=eta, lam_min_mean=float(lm.mean()),
                                frac_undefined=float((lm + eta <= 0).mean())))
    pd.DataFrame(neg).to_csv("e3_indefinite.csv", index=False)
    print(pd.DataFrame(neg).round(4).to_string(), flush=True)
    acc = []
    for ds in ["friedman1", "diabetes", "qteacher"]:
        X, y = get(ds)
        for M in [16, 64, 256, 1024, 4096, None]:
            for name, make in [
                ("NQKF-R", lambda: NystromForestRegressor(**dict(BASE, shots=M, eta=1e-2))),
                ("NQKF-R (eta=0.1)", lambda: NystromForestRegressor(**dict(BASE, shots=M, eta=1e-1))),
                ("QKRR", lambda: QKRR(gamma=0.2, alpha=0.3, shots=M)),
            ]:
                mu, sd = cv_r2(make, X, y)
                acc.append(dict(dataset=ds, shots=M if M else np.inf, model=name, r2=mu, sd=sd))
                print(acc[-1], flush=True)
    pd.DataFrame(acc).to_csv(out_acc, index=False)


# ---------------------------------------------------------------- E4
def e4(out, out_check):
    rows = []
    for ds in ["friedman1", "diabetes", "qteacher"]:
        X, y = get(ds)
        for p2 in [0.0, 1e-3, 3e-3, 1e-2, 2e-2]:
            for M in [1024, None]:
                for name, make in [
                    ("NQKF-R (q=10)", lambda: NystromForestRegressor(**dict(BASE, shots=M, p2=p2, eta=1e-2))),
                    ("NQKF-R (q=6)", lambda: NystromForestRegressor(**dict(BASE, n_qubits=6, shots=M, p2=p2, eta=1e-2))),
                    ("QKRR", lambda: QKRR(gamma=0.2, alpha=0.3, shots=M, p2=p2)),
                ]:
                    mu, sd = cv_r2(make, X, y)
                    G = 2 * n_two_qubit_gates(10 if "q=6" not in name else 6)
                    rows.append(dict(dataset=ds, p2=p2, shots=M if M else np.inf, model=name, r2=mu, sd=sd,
                                     lam=(1 - p2) ** G))
                    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    # numerical check of Proposition (depolarizing = rescaled regularisation, c -> 0 limit)
    X, y = get("friedman1")
    Xs = (X - X.mean(0)) / X.std(0)
    ys = (y - y.mean()) / y.std()
    chk = []
    for p2 in [1e-3, 1e-2, 2e-2]:
        lam = (1 - p2) ** (2 * n_two_qubit_gates(10))
        noisy = NystromForestRegressor(**dict(BASE, p2=p2, eta=1e-2, psd=False)).fit(Xs, ys)
        # diagonal is fixed to 1 (not measured), so K_LL -> lam K_LL + (1-lam) I + c 11^T
        resc = NystromForestRegressor(**dict(BASE, eta=(1e-2 + 1 - lam) / lam, alpha=0.1 / lam, psd=False)).fit(Xs, ys)
        d = np.abs(noisy.predict(Xs) - resc.predict(Xs))
        chk.append(dict(p2=p2, lam=lam, offset=(1 - lam) / 2 ** 10, max_abs_diff=float(d.max()),
                        rel=float(d.max() / np.abs(resc.predict(Xs)).max())))
        print(chk[-1], flush=True)
    pd.DataFrame(chk).to_csv(out_check, index=False)


# ---------------------------------------------------------------- E5
def e5(out):
    rows = []
    sweeps = {
        "L": [("L", v, dict(n_landmarks=v)) for v in (8, 16, 32, 64, 128)],
        "T": [("T", v, dict(n_trees=v)) for v in (1, 3, 10, 30, 60)],
        "q": [("q", v, dict(n_qubits=v)) for v in (2, 4, 6, 8, 10)],
        "gamma": [("gamma", v, dict(gamma=v)) for v in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)],
        "eta": [("eta", v, dict(eta=v)) for v in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)],
        "alpha": [("alpha", v, dict(alpha=v)) for v in (0.003, 0.03, 0.3, 3.0)],
        "landmarks": [("landmarks", v, dict(landmark=v)) for v in ("uniform", "kmeanspp")],
        "entangle": [("entangle", v, dict(entangle=v)) for v in (True, False)],
        "member": [("member", "ridge", {}), ("member", "tree", dict(member="tree", n_trees=100)),
                   ("member", "tree+raw", dict(member="tree", n_trees=100, hybrid=True)),
                   ("member", "ridge+raw", dict(hybrid=True))],
    }
    for ds in ["friedman1", "diabetes", "qteacher"]:
        X, y = get(ds)
        for key, items in sweeps.items():
            for (k, v, over) in items:
                cfg = dict(BASE, eta=1e-2)
                cfg.update(over)
                t0 = time.time()
                mu, sd = cv_r2(lambda: NystromForestRegressor(**cfg), X, y)
                rows.append(dict(dataset=ds, factor=key, value=str(v), r2=mu, sd=sd, seconds=time.time() - t0))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


# ---------------------------------------------------------------- E6
def e6(out_curve, out_cost):
    from sklearn.datasets import make_friedman1
    rows = []
    for N in (100, 200, 400, 800, 1600):
        X, y = make_friedman1(N, 10, noise=1.0, random_state=1)
        for name, make in [
            ("RF", lambda: RandomForestRegressor(300, min_samples_leaf=2, random_state=0, n_jobs=1)),
            ("KRR-RBF", lambda: KernelRidge(kernel="rbf", gamma=0.03, alpha=0.3)),
            ("QKRR", lambda: QKRR(gamma=0.2, alpha=0.3)),
            ("NQKF-R", lambda: NystromForestRegressor(**dict(BASE, eta=1e-2))),
        ]:
            if name == "QKRR" and N > 800:
                continue  # dense 2^10-dim simulation of an N x N kernel; skipped for memory/time
            t0 = time.time()
            mu, sd = cv_r2(make, X, y)
            rows.append(dict(N=N, model=name, r2=mu, sd=sd, seconds=time.time() - t0))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out_curve, index=False)
    # circuit counts: analytic vs measured
    cost = []
    for N in (100, 442, 1000, 10000, 100000):
        Ntr = int(0.8 * N)
        full = Ntr * (Ntr - 1) // 2
        full_test = (N - Ntr) * Ntr
        L, T = 64, 30
        uniq = int(round(Ntr * (1 - np.exp(-1))))  # expected distinct points in a bootstrap sample
        nq = T * (L * (L - 1) // 2 + uniq * L)
        nq_test = T * (N - Ntr) * L
        cost.append(dict(N=N, n_train=Ntr, QKRR_train=full, QKRR_test=full_test, NQKF_train=nq, NQKF_test=nq_test,
                         ratio_train=full / nq))
    X, y = load("diabetes")
    m = NystromForestRegressor(**dict(BASE, eta=1e-2)).fit(X[:354], y[:354])
    m.predict(X[354:])
    cost.append(dict(N=442, n_train=354, QKRR_train=354 * 353 // 2, QKRR_test=88 * 354,
                     NQKF_train=m.n_circuits_train_, NQKF_test=m.n_circuits_test_,
                     ratio_train=(354 * 353 / 2) / m.n_circuits_train_, note="measured"))
    pd.DataFrame(cost).to_csv(out_cost, index=False)
    print(pd.DataFrame(cost))


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "e1":
        e1("e1_concentration.csv")
    elif which == "e3acc":
        e3(None, "e3_shots_accuracy.csv", skip_err=True)
    elif which == "e3":
        e3("e3_feature_error.csv", "e3_shots_accuracy.csv")
    elif which == "e4":
        e4("e4_depolarizing.csv", "e4_rescaling_check.csv")
    elif which == "e5":
        e5("e5_ablation.csv")
    elif which == "e6":
        e6("e6_sample_size.csv", "e6_circuit_cost.csv")
