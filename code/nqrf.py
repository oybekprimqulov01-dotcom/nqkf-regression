"""Nystrom quantum-kernel random forest for regression (NQRF-R) and baselines."""
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from qkernel import iqp_states, fidelity_kernel, noisy_shot_kernel


def psd_project(A):
    A = 0.5 * (A + A.T)
    w, V = np.linalg.eigh(A)
    w = np.clip(w, 0.0, None)
    return (V * w) @ V.T


def inv_sqrt(A):
    A = 0.5 * (A + A.T)
    w, V = np.linalg.eigh(A)
    return (V / np.sqrt(w)) @ V.T


class QuantumKernel:
    """Fidelity kernel of the IQP embedding, with optional shots / depolarizing noise."""

    def __init__(self, gamma=1.0, reps=2, entangle=True, shots=None, p2=0.0, seed=None):
        self.gamma, self.reps, self.entangle = gamma, reps, entangle
        self.shots, self.p2 = shots, p2
        self.rng = np.random.default_rng(seed)
        self.n_evals = 0  # number of distinct kernel entries (circuits) estimated

    def __call__(self, XA, XB, symmetric=False):
        n = XA.shape[1]
        PA = iqp_states(XA, self.gamma, self.reps, self.entangle)
        PB = PA if symmetric else iqp_states(XB, self.gamma, self.reps, self.entangle)
        K = fidelity_kernel(PA, PB)
        if symmetric:
            m = XA.shape[0]
            self.n_evals += m * (m - 1) // 2
            Kn = noisy_shot_kernel(K, n, self.shots, self.p2, self.reps, self.entangle, self.rng)
            iu = np.triu_indices(m, 1)
            S = np.zeros_like(Kn)
            S[iu] = Kn[iu]
            S = S + S.T
            np.fill_diagonal(S, 1.0)  # <psi|psi>=1 is known exactly, not measured
            return S
        self.n_evals += XA.shape[0] * XB.shape[0]
        return noisy_shot_kernel(K, n, self.shots, self.p2, self.reps, self.entangle, self.rng)


class RBFKernel:
    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.n_evals = 0

    def __call__(self, XA, XB, symmetric=False):
        d2 = ((XA[:, None, :] - XB[None, :, :]) ** 2).sum(-1)
        return np.exp(-self.gamma * d2)


class NystromForestRegressor(BaseEstimator, RegressorMixin):
    """Ensemble of regression trees, each grown on regularised Nystrom features
    phi_t(x) = (P(K_LL)+eta I)^{-1/2} k_L(x) of a kernel restricted to a random
    subset of q input features (qubits), with L landmarks drawn from the bootstrap sample.
    """

    def __init__(self, kernel="quantum", n_trees=100, n_landmarks=48, n_qubits=6, gamma=0.5,
                 eta=1e-3, hybrid=False, shots=None, p2=0.0, psd=True, min_samples_leaf=3,
                 max_features=1.0, reps=2, entangle=True, landmark="uniform", member="tree",
                 alpha=0.1, seed=0):
        self.kernel, self.n_trees, self.n_landmarks = kernel, n_trees, n_landmarks
        self.n_qubits, self.gamma, self.eta, self.hybrid = n_qubits, gamma, eta, hybrid
        self.shots, self.p2, self.psd = shots, p2, psd
        self.min_samples_leaf, self.max_features = min_samples_leaf, max_features
        self.reps, self.entangle, self.landmark, self.seed = reps, entangle, landmark, seed
        self.member, self.alpha = member, alpha

    def _make_kernel(self, rng):
        if self.kernel == "quantum":
            return QuantumKernel(self.gamma, self.reps, self.entangle, self.shots, self.p2,
                                 seed=int(rng.integers(1 << 31)))
        return RBFKernel(self.gamma)

    def _pick_landmarks(self, Xb, L, rng):
        if self.landmark == "kmeanspp":
            idx = [int(rng.integers(len(Xb)))]
            d2 = ((Xb - Xb[idx[0]]) ** 2).sum(1)
            for _ in range(L - 1):
                p = d2 / d2.sum()
                j = int(rng.choice(len(Xb), p=p))
                idx.append(j)
                d2 = np.minimum(d2, ((Xb - Xb[j]) ** 2).sum(1))
            return np.array(idx)
        return rng.choice(len(Xb), size=L, replace=False)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        N, n = X.shape
        rng = np.random.default_rng(self.seed)
        q = min(self.n_qubits, n)
        self.trees_ = []
        self.n_circuits_train_ = 0
        for t in range(self.n_trees):
            boot = rng.integers(0, N, N)
            S = np.sort(rng.choice(n, size=q, replace=False))
            Xb = X[boot][:, S]
            if self.landmark == "oob":
                # landmarks from out-of-bag points only: independent of the sample the member is fitted on
                oob = np.setdiff1d(np.arange(N), boot)
                uniq = np.unique(X[oob][:, S], axis=0)
            else:
                uniq = np.unique(Xb, axis=0)
            L = min(self.n_landmarks, len(uniq))
            Z = uniq[self._pick_landmarks(uniq, L, rng)]
            ker = self._make_kernel(rng)
            KLL = ker(Z, Z, symmetric=True)
            if self.psd:
                KLL = psd_project(KLL)
            W = inv_sqrt(KLL + self.eta * np.eye(L))
            # kernel rows for the distinct bootstrap points (each distinct point measured once)
            ub, inv = np.unique(X[boot][:, S], axis=0, return_inverse=True)
            Kb = ker(ub, Z)[inv.ravel()]
            F = Kb @ W
            if self.hybrid:
                F = np.hstack([F, Xb])
            if self.member == "ridge":
                yb = y[boot]
                Fm = F.mean(0)
                Fc = F - Fm
                w = np.linalg.solve(Fc.T @ Fc + self.alpha * np.eye(F.shape[1]), Fc.T @ (yb - yb.mean()))
                tree = _Linear(w, Fm, yb.mean())
            else:
                tree = DecisionTreeRegressor(min_samples_leaf=self.min_samples_leaf,
                                             max_features=self.max_features,
                                             random_state=int(rng.integers(1 << 31)))
                tree.fit(F, y[boot])
            self.n_circuits_train_ += ker.n_evals
            self.trees_.append((S, Z, W, ker, tree))
        return self

    def features(self, X, t=0):
        S, Z, W, ker, tree = self.trees_[t]
        return ker(np.asarray(X, float)[:, S], Z) @ W

    def predict(self, X):
        X = np.asarray(X, float)
        out = np.zeros(len(X))
        self.n_circuits_test_ = 0
        for (S, Z, W, ker, tree) in self.trees_:
            before = ker.n_evals
            F = ker(X[:, S], Z) @ W
            if self.hybrid:
                F = np.hstack([F, X[:, S]])
            out += tree.predict(F)
            self.n_circuits_test_ += ker.n_evals - before
        return out / len(self.trees_)


class _Linear:
    def __init__(self, w, m, b):
        self.w, self.m, self.b = w, m, b

    def predict(self, F):
        return (F - self.m) @ self.w + self.b


class QKRR(BaseEstimator, RegressorMixin):
    """Kernel ridge regression with the full quantum kernel (all n qubits)."""

    def __init__(self, gamma=0.5, alpha=1e-2, shots=None, p2=0.0, reps=2, entangle=True, seed=0):
        self.gamma, self.alpha, self.shots, self.p2 = gamma, alpha, shots, p2
        self.reps, self.entangle, self.seed = reps, entangle, seed

    def fit(self, X, y):
        self.ker_ = QuantumKernel(self.gamma, self.reps, self.entangle, self.shots, self.p2, self.seed)
        self.X_ = np.asarray(X, float)
        K = psd_project(self.ker_(self.X_, self.X_, symmetric=True))
        self.mu_ = y.mean()
        self.a_ = np.linalg.solve(K + self.alpha * np.eye(len(K)), y - self.mu_)
        return self

    def predict(self, X):
        return self.ker_(np.asarray(X, float), self.X_) @ self.a_ + self.mu_
