"""Density-matrix simulation of the compute-uncompute fidelity circuit with gate-level noise.

Noise model (applied after every gate group, Section 'Gate-level noise'):
  * single-qubit depolarising channel with probability p1 after every H and every data R_Z;
  * two-qubit depolarising channel after every ZZ block (two CNOTs + R_Z): probability 1-(1-p2)^2 on the pair,
    plus a single-qubit channel p1 for the R_Z inside the block (depolarising channels are unitarily covariant,
    so moving the first CNOT's channel through the block is exact);
  * coherent residual ZZ crosstalk: an unwanted, data-independent ZZ rotation exp(i*zeta*Z_j Z_k) on every ring
    edge after every layer of the compute AND the uncompute half (it therefore does not cancel);
  * symmetric readout bit-flip with probability e on every qubit.
Depolarising probabilities p relate to the reported average gate infidelity r by p = r*d/(d-1) (d=2 or 4).
Qubit k <-> bit k of the basis index (little-endian), as in qkernel.py.
"""
import numpy as np
from qkernel import ring_edges, _zmat


def _wht_matrix(n):
    H = np.array([[1.0]])
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for _ in range(n):
        H = np.kron(h, H)
    return H


def _depol1(rho, k, n, p):
    """Single-qubit depolarising channel rho -> (1-p) rho + p Tr_k(rho) (x) I/2, applied in place."""
    if p == 0:
        return rho
    B, D, _ = rho.shape
    hi, lo = D >> (k + 1), 1 << k
    r = rho.reshape(B, hi, 2, lo, hi, 2, lo)
    T = (r[:, :, 0, :, :, 0, :] + r[:, :, 1, :, :, 1, :]) * (p / 2)
    r[:, :, 0, :, :, 1, :] *= (1 - p)
    r[:, :, 1, :, :, 0, :] *= (1 - p)
    r[:, :, 0, :, :, 0, :] *= (1 - p)
    r[:, :, 0, :, :, 0, :] += T
    r[:, :, 1, :, :, 1, :] *= (1 - p)
    r[:, :, 1, :, :, 1, :] += T
    return rho


def _full_depol(rho, k, n):
    return _depol1(rho.copy(), k, n, 1.0)


def _depol2(rho, j, k, n, p):
    """Two-qubit depolarising channel rho -> (1-p) rho + p Tr_jk(rho) (x) I/4."""
    if p == 0:
        return rho
    full = _depol1(_depol1(rho.copy(), j, n, 1.0), k, n, 1.0)
    rho *= (1 - p)
    rho += p * full
    return rho


def _phase(rho, phi):
    """rho -> U rho U^dagger for diagonal U = exp(i*phi), phi of shape (B, D) or (D,)."""
    e = np.exp(1j * phi)
    if e.ndim == 1:
        e = e[None, :]
    rho *= e[:, :, None]
    rho *= np.conj(e)[:, None, :]
    return rho


def noisy_fidelities(U, V, gamma, noise, reps=2):
    """P(all zeros) of the circuit U(v)^dagger U(u) for paired rows of U and V (shape (B, q)), with noise dict
    keys p1, p2, ro, zeta (all default 0)."""
    p1, p2 = noise.get("p1", 0.0), noise.get("p2", 0.0)
    ro, zeta = noise.get("ro", 0.0), noise.get("zeta", 0.0)
    B, n = U.shape
    D = 1 << n
    Z = _zmat(n)                        # (D, n) entries +-1
    E = ring_edges(n)
    Hn = _wht_matrix(n)
    p2b = 1 - (1 - p2) ** 2             # two CNOTs per ZZ block
    single_u = (gamma * U) @ Z.T        # (B, D)
    single_v = (gamma * V) @ Z.T
    zz_u = [(gamma ** 2) * np.outer(U[:, j] * U[:, k], Z[:, j] * Z[:, k]) for (j, k) in E]
    zz_v = [(gamma ** 2) * np.outer(V[:, j] * V[:, k], Z[:, j] * Z[:, k]) for (j, k) in E]
    xtalk = zeta * sum(Z[:, j] * Z[:, k] for (j, k) in E) if (zeta and E) else None

    rho = np.zeros((B, D, D), dtype=np.complex128)
    rho[:, 0, 0] = 1.0
    # compute half: (U_Z(u) H)^reps
    for _ in range(reps):
        rho = Hn @ rho @ Hn
        for k in range(n): rho = _depol1(rho, k, n, p1)
        rho = _phase(rho, single_u)
        for k in range(n): rho = _depol1(rho, k, n, p1)
        for e, (j, k) in enumerate(E):
            rho = _phase(rho, zz_u[e])
            rho = _depol2(rho, j, k, n, p2b)
            rho = _depol1(rho, k, n, p1)
        if xtalk is not None: rho = _phase(rho, xtalk)
    # uncompute half: (U_Z(v) H)^-reps = (H U_Z(v)^dagger)^reps, gates in reverse order
    for _ in range(reps):
        if xtalk is not None: rho = _phase(rho, xtalk)
        for e in reversed(range(len(E))):
            j, k = E[e]
            rho = _phase(rho, -zz_v[e])
            rho = _depol2(rho, j, k, n, p2b)
            rho = _depol1(rho, k, n, p1)
        rho = _phase(rho, -single_v)
        for k in range(n): rho = _depol1(rho, k, n, p1)
        rho = Hn @ rho @ Hn
        for k in range(n): rho = _depol1(rho, k, n, p1)
    diag = np.real(np.einsum("bii->bi", rho))
    if ro:
        bits = (Z < 0)                  # (D, n) True where bit = 1
        w = np.prod(np.where(bits, ro, 1 - ro), axis=1)
        return np.clip(diag @ w, 0, 1)
    return np.clip(diag[:, 0], 0, 1)


def noisy_kernel(XA, XB, gamma, noise, symmetric=False, batch=256, reps=2):
    """Matrix of noisy all-zero probabilities; for symmetric=True only the strict upper triangle is simulated and
    the diagonal is set to one (as for measured kernels in the paper)."""
    if symmetric:
        m = len(XA)
        iu = np.triu_indices(m, 1)
        vals = np.concatenate([noisy_fidelities(XA[iu[0][i:i + batch]], XA[iu[1][i:i + batch]], gamma, noise, reps)
                               for i in range(0, len(iu[0]), batch)]) if len(iu[0]) else np.array([])
        K = np.eye(m)
        K[iu] = vals
        K[(iu[1], iu[0])] = vals
        return K
    ia, ib = np.meshgrid(np.arange(len(XA)), np.arange(len(XB)), indexing="ij")
    ia, ib = ia.ravel(), ib.ravel()
    vals = np.concatenate([noisy_fidelities(XA[ia[i:i + batch]], XB[ib[i:i + batch]], gamma, noise, reps)
                           for i in range(0, len(ia), batch)])
    return vals.reshape(len(XA), len(XB))
