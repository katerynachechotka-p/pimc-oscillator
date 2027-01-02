# pimc-oscillator

Path integral Monte Carlo for the quantum harmonic oscillator, checked against exact results.

## Idea

Feynman's path integral turns a quantum particle at temperature T = 1/β into a classical ring polymer of M beads in imaginary time. Each path is weighted by exp(−S), with the primitive action

S = Σ_k [ (x_{k+1} − x_k)² / (2τ) + τ V(x_k) ],  τ = β / M.

The springs come from the kinetic energy, so the size of the polymer is the particle's quantum spread. Metropolis sampling of paths gives thermal averages such as ⟨x²⟩.

Units: ħ = m = ω = 1, V(x) = x²/2. Exact result: ⟨x²⟩ = ½ coth(β/2).

## Plan

- [x] Primitive-action PIMC with bead moves and whole-path shift moves (`pimc.py`)
- [x] Energy estimators (thermodynamic and virial) and their variances (`run_energy`)
- [ ] Ground-state limit: ⟨x²⟩ → 1/2 as β grows
- [ ] Anharmonic oscillator V = x²/2 + λx⁴, compared with exact diagonalisation on a grid




## First results ($\beta = 4$, 20,000 sweeps)

| Beads $M$ | PIMC $\langle x^2 \rangle$ | Exact for this $M$ |
| :--- | :--- | :--- |
| 4 | $0.471 \pm 0.006$ | 0.467 |
| 8 | $0.501 \pm 0.008$ | 0.504 |
| 16 | $0.521 \pm 0.011$ | 0.515 |
| 32 | $0.508 \pm 0.011$ | 0.518 |

Continuum limit (M → ∞): 0.5187. Because the action is Gaussian, the discretised answer for each M is known exactly, so the table separates the statistical error (PIMC vs that column) from the τ² discretisation error (that column vs 0.5187).

# How to run

pip install numpy
python pimc.py

## Energy estimators (β = 4)

| Beads M | Thermodynamic E | Virial E |
|---|---|---|
| 8 | 0.505 ± 0.005 | 0.501 ± 0.008 |
| 32 | 0.513 ± 0.027 | 0.508 ± 0.011 |

Exact: 0.5187. Both agree within error, but the thermodynamic estimator's error bar grows about 5× from M = 8 to 32, because its spring term is a difference of two quantities that both grow with M. The virial estimator's error stays flat, which is why it is the one used for large M.

## Tests

```bash
pip install -r requirements.txt
python -m pytest test -q
```
