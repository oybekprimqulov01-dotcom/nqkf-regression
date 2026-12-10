"""E17: landmark independence. NQKF-R with landmarks drawn from the bootstrap sample (as in all other
experiments) versus landmarks drawn only from the out-of-bag points of each member, which makes them
independent of the sample the member is fitted on, as Theorem 1 assumes.
Fixed base configuration of the auxiliary studies (T=20, L=64, q=min(d,10), gamma=0.2, eta=0.01, alpha=0.1),
3 x 5-fold CV on the five main and six real data sets; paired by fold and member seed.
Usage: python exp_landmark.py OUT.csv
"""
import sys, time
import pandas as pd
from joblib import Parallel, delayed
from common import splits, Scaled, metrics
from nqrf import NystromForestRegressor
from exp_main import load_any
from realdata import load_real

MAIN = ["diabetes", "friedman1", "friedman2", "friedman3", "qteacher"]
REAL = ["nuclear", "concrete", "energy", "airfoil", "wine", "ccpp"]


def data(ds):
    return load_real(ds) if ds in REAL else load_any(ds)


def run_fold(ds, r, f, tr, te):
    X, y = data(ds)
    rows = []
    for variant in ["bootstrap", "oob"]:
        t0 = time.time()
        m = Scaled(NystromForestRegressor(n_trees=20, n_landmarks=64, n_qubits=10, gamma=0.2, eta=0.01,
                                          member="ridge", alpha=0.1, seed=r * 10 + f,
                                          landmark="uniform" if variant == "bootstrap" else "oob")).fit(X[tr], y[tr])
        p = m.predict(X[te])
        rows.append(dict(dataset=ds, repeat=r, fold=f, landmarks=variant, seconds=time.time() - t0,
                         n_train=len(tr), n_test=len(te), **metrics(y[te], p)))
    return rows


if __name__ == "__main__":
    out = sys.argv[1]
    jobs = []
    for ds in MAIN + REAL:
        X, y = data(ds)
        for (r, f, tr, te) in splits(len(y), 3, 5):
            jobs.append((ds, r, f, tr, te))
    res = Parallel(n_jobs=2, verbose=5)(delayed(run_fold)(*j) for j in jobs)
    df = pd.DataFrame([row for rows in res for row in rows])
    df.to_csv(out, index=False)
    print(df.pivot_table(index="dataset", columns="landmarks", values="r2").round(3))
