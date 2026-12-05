import numpy as np
from sklearn.datasets import load_diabetes, make_friedman1, make_friedman2, make_friedman3
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy import stats

DATASETS = ["diabetes", "friedman1", "friedman2", "friedman3"]
PRETTY = {"diabetes": "Diabetes", "friedman1": "Friedman-1", "friedman2": "Friedman-2", "friedman3": "Friedman-3"}


def load(name, n=500, seed=1):
    if name == "diabetes":
        return load_diabetes(return_X_y=True)
    if name == "friedman1":
        return make_friedman1(n, 10, noise=1.0, random_state=seed)
    if name == "friedman2":
        return make_friedman2(n, noise=125.0, random_state=seed)
    if name == "friedman3":
        return make_friedman3(n, noise=0.1, random_state=seed)
    raise ValueError(name)


def splits(N, repeats=3, k=5):
    out = []
    for r in range(repeats):
        for f, (tr, te) in enumerate(KFold(k, shuffle=True, random_state=100 + r).split(np.arange(N))):
            out.append((r, f, tr, te))
    return out


class Scaled:
    """Standardise X and y on the training fold; predictions returned on original scale."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.sx = StandardScaler().fit(X)
        self.mu, self.sd = y.mean(), y.std()
        self.model.fit(self.sx.transform(X), (y - self.mu) / self.sd)
        return self

    def predict(self, X):
        return self.model.predict(self.sx.transform(X)) * self.sd + self.mu


def metrics(y, p):
    return dict(r2=float(r2_score(y, p)), rmse=float(np.sqrt(mean_squared_error(y, p))),
                mae=float(mean_absolute_error(y, p)))


def inner_select(make, grid, X, y, k=3, seed=0):
    """Pick hyper-parameters by k-fold CV on the training fold (R^2)."""
    best, best_s = None, -np.inf
    kf = KFold(k, shuffle=True, random_state=seed)
    for g in grid:
        sc = []
        for tr, va in kf.split(X):
            m = Scaled(make(**g)).fit(X[tr], y[tr])
            sc.append(r2_score(y[va], m.predict(X[va])))
        if np.mean(sc) > best_s:
            best, best_s = g, np.mean(sc)
    return best


def nb_corrected_ttest(a, b, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test for paired CV scores."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), J - 1)
    return float(t), float(p)
