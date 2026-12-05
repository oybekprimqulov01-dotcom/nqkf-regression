"""Quick check that the simulator and the main models run (about one minute)."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))

import numpy as np
from sklearn.metrics import r2_score

from common import load, Scaled
from nqrf import NystromForestRegressor, QKRR
from qkernel import iqp_states, fidelity_kernel
from realdata import available, load_real

t0 = time.time()

# 1. fidelity kernel: unit diagonal, symmetric, entries in [0, 1]
X = np.random.default_rng(0).standard_normal((20, 6))
K = fidelity_kernel(iqp_states(X, 0.3), iqp_states(X, 0.3))
assert np.allclose(np.diag(K), 1.0) and np.allclose(K, K.T) and K.min() >= -1e-12 and K.max() <= 1 + 1e-12

# 2. exact QKRR and NQKF-R on Diabetes, one split
X, y = load("diabetes")
idx = np.random.default_rng(1).permutation(len(y))
tr, te = idx[:350], idx[350:]
for name, model in [("QKRR", QKRR(gamma=0.1, alpha=0.3)),
                    ("NQKF-R", NystromForestRegressor(n_trees=10, n_landmarks=64, n_qubits=10, gamma=0.1,
                                                      member="ridge", alpha=0.3))]:
    r2 = r2_score(y[te], Scaled(model).fit(X[tr], y[tr]).predict(X[te]))
    print(f"{name:7s} Diabetes R2 = {r2:.3f}")
    assert r2 > 0.3, name

# 3. real data loaders
for ds in available():
    Xr, yr = load_real(ds)
    assert np.isfinite(Xr).all() and np.isfinite(yr).all()
    print(f"loaded {ds:9s} {Xr.shape}")

print(f"smoke test passed in {time.time() - t0:.0f} s")
