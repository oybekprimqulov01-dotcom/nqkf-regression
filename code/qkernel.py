"""Statevector simulation of IQP-type quantum feature maps and fidelity kernels.

All quantities are computed exactly with numpy; finite-shot estimation and a
global depolarizing noise model are applied on top of the exact kernel.
"""
import numpy as np

_ZCACHE = {}


def _zmat(n):
    """(2^n, n) matrix of Z eigenvalues (+1 for |0>, -1 for |1>)."""
    if n not in _ZCACHE:
        b = ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1)
        _ZCACHE[n] = (1 - 2 * b).astype(np.float64)
    return _ZCACHE[n]


def ring_edges(n):
    if n < 2:
        return []
    if n == 2:
        return [(0, 1)]
    return [(k, (k + 1) % n) for k in range(n)]


def fwht(a):
    """Normalised Walsh-Hadamard transform along the last axis (H applied to every qubit)."""
    a = a.copy()
    N, d = a.shape
    h = 1
    while h < d:
        a = a.reshape(N, -1, 2, h)
        x = a[:, :, 0, :].copy()
        y = a[:, :, 1, :]
        a[:, :, 0, :] = x + y
        a[:, :, 1, :] = x - y
        a = a.reshape(N, d)
        h *= 2
    return a / np.sqrt(d)


def iqp_states(X, gamma=1.0, reps=2, entangle=True):
    """|psi(x)> = (U_Z(x) H^n)^reps |0>,  U_Z(x)=exp(i[g sum x_k Z_k + g^2 sum_{E} x_j x_k Z_j Z_k]).

    X: (N, n) array. Returns complex array (N, 2^n).
    """
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N, n = X.shape
    Z = _zmat(n)
    phase = (gamma * X) @ Z.T  # (N, 2^n)
    if entangle:
        for (j, k) in ring_edges(n):
            phase += (gamma ** 2) * np.outer(X[:, j] * X[:, k], Z[:, j] * Z[:, k])
    d = 2 ** n
    psi = np.full((N, d), 1.0 / np.sqrt(d), dtype=np.complex128)
    for r in range(reps):
        psi = psi * np.exp(1j * phase)
        if r < reps - 1:
            psi = fwht(psi)
    return psi


def fidelity_kernel(PA, PB):
    """K_ij = |<psi_i|psi_j>|^2 for state matrices PA (Na,d), PB (Nb,d)."""
    G = PA.conj() @ PB.T
    return np.clip((G.real ** 2 + G.imag ** 2), 0.0, 1.0)


def product_kernel(XA, XB, gamma=1.0):
    """Kernel of the un-entangled single-layer embedding: prod_k cos^2(gamma (x_k-x'_k))."""
    D = XA[:, None, :] - XB[None, :, :]
    return np.prod(np.cos(gamma * D) ** 2, axis=2)


def n_two_qubit_gates(n, reps=2, entangle=True):
    """ZZ rotations compiled as CNOT-RZ-CNOT: 2 CNOTs per edge per layer."""
    if not entangle:
        return 0
    return 2 * len(ring_edges(n)) * reps


def noisy_shot_kernel(K, n_qubits, shots=None, p2=0.0, reps=2, entangle=True, rng=None):
    """Apply global depolarizing noise and finite-shot (compute-uncompute) estimation.

    The compute-uncompute circuit U(x')^dagger U(x) contains twice the gates of one
    embedding. Each two-qubit gate is followed by depolarizing noise with rate p2,
    modelled as a global depolarizing channel with survival lambda=(1-p2)^G.
    The probability of the all-zero outcome is then lambda*K + (1-lambda)/2^n,
    and is estimated from `shots` Bernoulli trials.
    """
    rng = np.random.default_rng() if rng is None else rng
    G = 2 * n_two_qubit_gates(n_qubits, reps, entangle)
    lam = (1.0 - p2) ** G
    P = lam * K + (1.0 - lam) / (2 ** n_qubits)
    if shots is None:
        return P
    return rng.binomial(shots, np.clip(P, 0, 1)) / shots


def pauli_expectations(psi):
    """Single-qubit Pauli expectations <X_k>, <Y_k>, <Z_k> for a batch of states (N, 2^n) -> (N, n, 3)."""
    N, dim = psi.shape
    n = int(np.log2(dim))
    out = np.zeros((N, n, 3))
    idx = np.arange(dim)
    for k in range(n):
        m0 = ((idx >> k) & 1) == 0
        a0, a1 = psi[:, idx[m0]], psi[:, idx[m0] | (1 << k)]
        c = np.sum(np.conj(a0) * a1, axis=1)
        out[:, k, 0] = 2 * c.real
        out[:, k, 1] = 2 * c.imag
        out[:, k, 2] = np.sum(np.abs(a0) ** 2, axis=1) - np.sum(np.abs(a1) ** 2, axis=1)
    return out


def projected_kernel(EA, EB, gamma_p=1.0):
    """Projected quantum kernel of Huang et al. (2021) from one-qubit reduced density matrices:
    k = exp(-gamma_p * sum_k ||rho_k(x) - rho_k(x')||_F^2), with ||.||_F^2 = 0.5 * sum_P (<P>-<P>')^2."""
    A, B = EA.reshape(len(EA), -1), EB.reshape(len(EB), -1)
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma_p * 0.5 * np.clip(d2, 0, None))
