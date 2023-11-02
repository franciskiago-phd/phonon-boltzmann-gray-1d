import numpy as np
from phonon_bte import solve_gray_bte_1d


def test_ballistic_casimir_limit_produces_flat_half_temperature():
    x, e_ball, q_ball = solve_gray_bte_1d(nx=60, n_mu=24, knudsen=100.0, tol=1e-9, maxiter=500)
    # In pure ballistic limit (Kn >> 1), T(x) -> 0.5 everywhere in interior and flux q -> const
    assert np.max(np.abs(e_ball - 0.5)) < 0.02
    assert np.std(q_ball) < 1e-3


def test_diffusive_limit_approaches_linear_fourier_profile():
    x, e_diff, q_diff = solve_gray_bte_1d(nx=100, n_mu=16, knudsen=0.02, tol=1e-8, maxiter=3500)
    # Tracks linear Fourier profile 1 - x up to small O(Kn) Knudsen boundary jump
    assert np.max(np.abs(e_diff - (1.0 - x))) < 0.035
    assert np.std(q_diff) / np.mean(np.abs(q_diff)) < 5e-3
