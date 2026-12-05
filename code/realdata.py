"""Real-world regression datasets.

nuclear : residual of the Bethe-Weizsaecker liquid-drop model on measured nuclear binding energies
          (atomic-mass table shipped with the TeX Live `nucleardata` package, AME2016-format, 3436 nuclides).
Further loaders (UCI benchmarks) read CSV/XLS files placed in ../data/.
"""
import os
import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
MAGIC = np.array([2, 8, 20, 28, 50, 82, 126, 184])
# textbook liquid-drop coefficients in MeV (Krane, Introductory Nuclear Physics)
AV, AS, AC, AA, AP = 15.75, 17.8, 0.711, 23.7, 11.18


def ldm_binding(Z, N):
    A = Z + N
    pair = np.where((Z % 2 == 0) & (N % 2 == 0), 1.0, np.where((Z % 2 == 1) & (N % 2 == 1), -1.0, 0.0))
    return (AV * A - AS * A ** (2 / 3) - AC * Z * (Z - 1) / A ** (1 / 3) - AA * (N - Z) ** 2 / A
            + pair * AP / np.sqrt(A))


def nuclear_table(min_A=16, max_unc_keV=100.0):
    d = pd.read_csv(os.path.join(DATA, "ame_massdata.csv"), dtype=str)
    Z = d["Z"].astype(int).to_numpy()
    N = d["N"].astype(int).to_numpy()
    A = Z + N
    bea = pd.to_numeric(d["BEA"], errors="coerce").to_numpy()       # keV per nucleon
    unc = pd.to_numeric(d["unc1"], errors="coerce").to_numpy()      # mass-excess uncertainty, keV
    keep = (A >= min_A) & np.isfinite(bea) & np.isfinite(unc) & (unc <= max_unc_keV)
    Z, N, A, bea = Z[keep], N[keep], A[keep], bea[keep]
    be = bea * A / 1000.0                                            # MeV
    resid = be - ldm_binding(Z, N)
    dZ = np.abs(Z[:, None] - MAGIC[None]).min(1)
    dN = np.abs(N[:, None] - MAGIC[None]).min(1)
    X = np.column_stack([Z, N, A, (N - Z) / A, Z % 2, N % 2, dZ, dN, A ** (2 / 3), Z ** 2 / A ** (1 / 3)]).astype(float)
    return X, resid, dict(Z=Z, N=N, n_total=len(d))


UCI = os.path.join(DATA, "uci")
MAX_ROWS = 2000   # larger sets are subsampled once (fixed seed) so that exact QKRR stays affordable


def _find(sub, pattern):
    import glob
    hits = sorted(glob.glob(os.path.join(UCI, sub, "**", pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {os.path.join(UCI, sub)}")
    return hits[0]


def _cap(X, y, seed=0):
    if len(y) > MAX_ROWS:
        idx = np.sort(np.random.default_rng(seed).choice(len(y), MAX_ROWS, replace=False))
        X, y = X[idx], y[idx]
    return X, y


def load_uci(name):
    if name == "concrete":
        d = pd.read_excel(_find("concrete", "Concrete_Data.xls"))
        return d.iloc[:, :8].to_numpy(float), d.iloc[:, 8].to_numpy(float)
    if name == "energy":
        d = pd.read_excel(_find("energy", "ENB2012_data.xlsx")).dropna(how="all").dropna(axis=1, how="all")
        return d.iloc[:, :8].to_numpy(float), d.iloc[:, 8].to_numpy(float)          # Y1 heating load
    if name == "airfoil":
        d = pd.read_csv(_find("airfoil", "airfoil_self_noise.dat"), sep=r"\s+", header=None)
        return d.iloc[:, :5].to_numpy(float), d.iloc[:, 5].to_numpy(float)
    if name == "wine":
        d = pd.read_csv(_find("wine", "winequality-red.csv"), sep=";")
        return d.drop(columns="quality").to_numpy(float), d["quality"].to_numpy(float)
    if name == "ccpp":
        d = pd.read_excel(_find("ccpp", "Folds5x2_pp.xlsx"), sheet_name=0)
        return _cap(d.iloc[:, :4].to_numpy(float), d.iloc[:, 4].to_numpy(float))
    raise ValueError(name)


REAL = ["nuclear", "concrete", "energy", "airfoil", "wine", "ccpp"]
PRETTY_REAL = {"nuclear": "Nuclear masses", "concrete": "Concrete", "energy": "Energy (heating)",
               "airfoil": "Airfoil noise", "wine": "Wine quality (red)", "ccpp": "CCPP"}


def available():
    out = ["nuclear"]
    for n in REAL[1:]:
        try:
            load_uci(n); out.append(n)
        except (FileNotFoundError, ValueError):
            pass
    return out


def load_real(name):
    if name == "nuclear":
        X, y, _ = nuclear_table()
        return _cap(X, y)
    return load_uci(name)
