"""Running NQKF-R kernels on a Qiskit backend (noisy simulator or IBM Quantum hardware).

NOT EXECUTED IN THIS STUDY: Qiskit was not available in the environment used for the paper, so this script is
untested. It follows the circuit definition of Section 3.2 / Appendix (hardware protocol). Check it on a few
points against `qkernel.fidelity_kernel` (noiseless AerSimulator) before using it for experiments.

Requirements (pip): qiskit>=1.0, qiskit-aer, qiskit-ibm-runtime, numpy, scikit-learn
Usage example (noisy simulation with a fake device):
    python qiskit_nqkf.py --backend fake --shots 1024 --members 3 --landmarks 16 --qubits 6
"""
import argparse
import numpy as np
from qiskit import QuantumCircuit, transpile
from nqrf import psd_project, inv_sqrt


def ring_edges(q):
    if q < 2:
        return []
    if q == 2:
        return [(0, 1)]
    return [(k, (k + 1) % q) for k in range(q)]


def embedding(u, gamma, reps=2):
    """|psi(u)> = (U_Z(u) H^q)^reps |0>, U_Z = exp(i[gamma sum u_k Z_k + gamma^2 sum_{ring} u_j u_k Z_j Z_k])."""
    q = len(u)
    qc = QuantumCircuit(q)
    for _ in range(reps):
        qc.h(range(q))
        for k in range(q):
            qc.rz(-2 * gamma * u[k], k)            # exp(i g u Z) = RZ(-2 g u)
        for (j, k) in ring_edges(q):
            qc.cx(j, k)
            qc.rz(-2 * gamma ** 2 * u[j] * u[k], k)
            qc.cx(j, k)
    return qc


def fidelity_circuit(u, v, gamma, reps=2):
    """Compute-uncompute circuit U(v)^dagger U(u); P(all zeros) = |<psi(v)|psi(u)>|^2."""
    qc = embedding(u, gamma, reps)
    qc.compose(embedding(v, gamma, reps).inverse(), inplace=True)
    qc.measure_all()
    return qc


def estimate_kernel(pairs, gamma, backend, shots, reps=2, batch=300):
    """Estimate fidelities for a list of (u, v) pairs with a SamplerV2-compatible backend."""
    from qiskit_ibm_runtime import SamplerV2 as Sampler
    sampler = Sampler(mode=backend)
    out = []
    for i in range(0, len(pairs), batch):
        circs = [fidelity_circuit(u, v, gamma, reps) for (u, v) in pairs[i:i + batch]]
        circs = transpile(circs, backend=backend, optimization_level=1)
        res = sampler.run(circs, shots=shots).result()
        for r in res:
            counts = r.data.meas.get_counts()
            zeros = "0" * circs[0].num_clbits
            out.append(counts.get(zeros, 0) / shots)
    return np.array(out)


def member_features(Xs, Z, gamma, backend, shots, eta=1e-2):
    """Nystrom features of one member: PSD-projected landmark matrix, jitter eta, kernel rows of all inputs."""
    L = len(Z)
    iu = np.triu_indices(L, 1)
    kzz = estimate_kernel([(Z[a], Z[b]) for a, b in zip(*iu)], gamma, backend, shots)
    K = np.eye(L)
    K[iu] = kzz
    K = K + K.T - np.eye(L)
    W = inv_sqrt(psd_project(K) + eta * np.eye(L))
    kx = estimate_kernel([(x, z) for x in Xs for z in Z], gamma, backend, shots).reshape(len(Xs), L)
    return kx @ W, K


def get_backend(name):
    if name == "fake":
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeBrisbane
        return AerSimulator.from_backend(FakeBrisbane())
    if name == "aer":
        from qiskit_aer import AerSimulator
        return AerSimulator()
    from qiskit_ibm_runtime import QiskitRuntimeService   # requires a saved IBM Quantum account
    return QiskitRuntimeService().backend(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="fake")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--landmarks", type=int, default=16)
    ap.add_argument("--qubits", type=int, default=6)
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score
    X, y = load_diabetes(return_X_y=True)
    X, y = X[:a.n], y[:a.n]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym, ys = ytr.mean(), ytr.std()
    yt = (ytr - ym) / ys
    backend = get_backend(a.backend)
    rng = np.random.default_rng(0)
    preds = []
    for t in range(a.members):
        S = np.sort(rng.choice(X.shape[1], a.qubits, replace=False))
        Z = Xtr[rng.choice(len(Xtr), a.landmarks, replace=False)][:, S]
        F, K = member_features(np.vstack([Xtr[:, S], Xte[:, S]]), Z, a.gamma, backend, a.shots)
        Ftr, Fte = F[:len(Xtr)], F[len(Xtr):]
        m = Ftr.mean(0)
        w = np.linalg.solve((Ftr - m).T @ (Ftr - m) + a.alpha * np.eye(a.landmarks), (Ftr - m).T @ yt)
        preds.append((Fte - m) @ w)
        print(f"member {t}: lambda_min(raw K_ZZ) = {np.linalg.eigvalsh(K).min():.3f}")
    p = np.mean(preds, axis=0) * ys + ym
    print("test R^2:", r2_score(yte, p))
