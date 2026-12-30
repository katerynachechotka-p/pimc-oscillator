# pimc-oscillator

Path integral Monte Carlo for the quantum harmonic oscillator, checked against exact results.

## Idea

Feynman's path integral turns a quantum particle at temperature T = 1/β into a classical ring polymer of M beads in imaginary time. Each path is weighted by exp(−S), with the primitive action

S = Σ_k [ (x_{k+1} − x_k)² / (2τ) + τ V(x_k) ],  τ = β / M.

The springs come from the kinetic energy, so the size of the polymer is the particle's quantum spread. Metropolis sampling of paths gives thermal averages such as ⟨x²⟩.

Units: ħ = m = ω = 1, V(x) = x²/2. Exact result: ⟨x²⟩ = ½ coth(β/2).

## Plan

- [ ] Primitive-action PIMC with bead moves and whole-path shift moves (`pimc.py`)
- [ ] Energy estimators (thermodynamic and virial) and their variances
- [ ] Ground-state limit: ⟨x²⟩ → 1/2 as β grows
- [ ] Anharmonic oscillator V = x²/2 + λx⁴, compared with exact diagonalisation on a grid



