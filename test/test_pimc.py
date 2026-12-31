import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pimc import exact_discrete, run


def test_discrete_answer_approaches_continuum():
    beta = 4.0
    exact = 0.5 / np.tanh(beta / 2)
    errors = [abs(exact_discrete(beta, M) - exact) for M in (8, 16, 32)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 2e-3


def test_pimc_matches_discrete_answer():
    beta, M = 4.0, 8
    x2, err, acc = run(beta=beta, M=M, n_sweeps=5000, n_therm=500, seed=1)
    assert abs(x2 - exact_discrete(beta, M)) < 4 * err
    assert 0.3 < acc < 0.9
