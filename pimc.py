"""
Path integral Monte Carlo (PIMC) for the quantum harmonic oscillator.

Units: hbar = m = omega = 1, so V(x) = x^2 / 2.

Idea (Feynman): at temperature T = 1/beta, a quantum particle behaves like a
classical ring polymer of M beads x_0, ..., x_{M-1} (periodic, x_M = x_0),
spread over imaginary time beta with step tau = beta / M.
Each path has weight exp(-S) with the primitive action

    S = sum_k [ (x_{k+1} - x_k)^2 / (2 tau) + tau V(x_k) ].

The springs (first term) come from the kinetic energy; quantum spread is the
polymer's size. Metropolis samples paths with probability ~ exp(-S).

Check against the exact thermal average
    <x^2> = (1/2) coth(beta / 2).
The primitive action has an error of order tau^2, so more beads give a
better answer at the same beta. Because the action is Gaussian here, the
discretised answer is also known exactly (exact_discrete), which separates
statistical error from discretisation error.

Two kinds of moves:
  - bead moves: shift single beads (even and odd beads in turn, since beads of
    the same parity have no shared springs);
  - shift moves: move the whole path by the same amount. Springs are
    unchanged, only the potential changes. Without them, long paths drift
    very slowly and the samples are strongly correlated.

Run:  python pimc.py
"""

import numpy as np


def delta_action(x, k_idx, new, tau):
    """Change in action when beads k_idx move to `new` (neighbours held fixed)."""
    left = np.roll(x, 1)[k_idx]
    right = np.roll(x, -1)[k_idx]
    old = x[k_idx]
    kin = ((right - new) ** 2 + (new - left) ** 2 - (right - old) ** 2 - (old - left) ** 2) / (2 * tau)
    pot = tau * 0.5 * (new**2 - old**2)
    return kin + pot


def exact_discrete(beta, M):
    """<x^2> for the primitive action exactly: S = x^T A x / 2, so <x_k^2> = (A^-1)_kk."""
    tau = beta / M
    A = (2 / tau + tau) * np.eye(M) - (np.eye(M, k=1) + np.eye(M, k=-1)) / tau
    A[0, -1] -= 1 / tau
    A[-1, 0] -= 1 / tau
    return np.mean(np.diag(np.linalg.inv(A)))


def binned_error(samples, n_bins=20):
    """Standard error from bin averages (handles correlated samples)."""
    bins = np.array_split(np.asarray(samples), n_bins)
    means = np.array([b.mean() for b in bins])
    return means.std(ddof=1) / np.sqrt(n_bins)


def run(beta=4.0, M=32, n_sweeps=20000, n_therm=2000, step=None, seed=0):
    """Return the sampled <x^2>, its error bar and the bead-move acceptance rate."""
    rng = np.random.default_rng(seed)
    tau = beta / M
    step = np.sqrt(tau) if step is None else step       # natural length of one spring
    x = np.zeros(M)
    even, odd = np.arange(0, M, 2), np.arange(1, M, 2)  # beads of one parity don't touch
    x2, accepted, tried = [], 0, 0
    for sweep in range(n_sweeps + n_therm):
        for idx in (even, odd):
            new = x[idx] + step * rng.uniform(-1, 1, idx.size)
            dS = delta_action(x, idx, new, tau)
            ok = rng.random(idx.size) < np.exp(-dS)
            x[idx[ok]] = new[ok]
            accepted += ok.sum(); tried += idx.size
        d = rng.uniform(-1, 1)                           # whole-path shift move
        dS = tau * 0.5 * np.sum((x + d) ** 2 - x**2)
        if rng.random() < np.exp(-dS):
            x += d
        if sweep >= n_therm:
            x2.append(np.mean(x**2))
    return np.mean(x2), binned_error(x2), accepted / tried


if __name__ == "__main__":
    beta = 4.0
    exact = 0.5 / np.tanh(beta / 2)
    print(f"beta = {beta},  exact <x^2> = {exact:.4f}")
    print("  M    PIMC <x^2>        exact for this M   acceptance")
    for M in [4, 8, 16, 32]:
        x2, err, acc = run(beta=beta, M=M)
        print(f"{M:3d}   {x2:.4f} +- {err:.4f}   {exact_discrete(beta, M):.4f}            {acc:.2f}")


def run_energy(beta=4.0, M=32, n_sweeps=20000, n_therm=2000, seed=0):
    """Sample the energy with two estimators; return (E_thermo, err, E_virial, err).

    Thermodynamic estimator (from -d ln Z / d beta with the primitive action):
        E_T = M / (2 beta) - sum_k (x_{k+1} - x_k)^2 / (2 tau beta) + (1/M) sum_k V(x_k)
    Its spring term is a difference of two large numbers, so its variance grows with M.

    Virial estimator (uses the virial theorem to remove the kinetic term):
        E_V = (1/M) sum_k [ V(x_k) + x_k V'(x_k) / 2 ]
    For V = x^2/2 this is just the mean of x^2, with variance that stays flat in M.

    Exact: E = (1/2) coth(beta / 2).
    """
    rng = np.random.default_rng(seed)
    tau = beta / M
    step = np.sqrt(tau)
    x = np.zeros(M)
    even, odd = np.arange(0, M, 2), np.arange(1, M, 2)
    e_t, e_v = [], []
    for sweep in range(n_sweeps + n_therm):
        for idx in (even, odd):
            new = x[idx] + step * rng.uniform(-1, 1, idx.size)
            ok = rng.random(idx.size) < np.exp(-delta_action(x, idx, new, tau))
            x[idx[ok]] = new[ok]
        d = rng.uniform(-1, 1)
        if rng.random() < np.exp(-tau * 0.5 * np.sum((x + d) ** 2 - x**2)):
            x += d
        if sweep >= n_therm:
            springs = np.sum((np.roll(x, -1) - x) ** 2)
            V = 0.5 * x**2
            e_t.append(M / (2 * beta) - springs / (2 * tau * beta) + V.mean())
            e_v.append(np.mean(V + 0.5 * x * x))          # x V'(x) = x^2 here
    return np.mean(e_t), binned_error(e_t), np.mean(e_v), binned_error(e_v)
