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
