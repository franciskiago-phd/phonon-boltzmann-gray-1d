import numpy as np


def solve_gray_bte_1d(nx: int = 80, n_mu: int = 16, knudsen: float = 0.5, tol: float = 1e-8, maxiter: int = 400):
    """Steady 1D gray phonon BTE on x in [0, 1] with isothermal boundaries T(0)=1, T(1)=0."""
    dx = 1.0 / nx
    mu, w = np.polynomial.legendre.leggauss(n_mu)
    w = w / 2.0  # Normalized so sum(w) = 1 over [-1, 1]
    e_cell = np.linspace(1.0, 0.0, nx)  # initial guess for dimensionless energy density

    # Cell-centered intensities I(mu_m, x_i)
    I = np.zeros((n_mu, nx))
    pos = mu > 0
    neg = mu < 0

    for _ in range(maxiter):
        e_old = e_cell.copy()
        # Forward sweep for mu > 0 (I_inlet at x=0 is 1.0)
        for m in np.where(pos)[0]:
            I_in = 1.0
            c = abs(mu[m]) * knudsen / dx
            for i in range(nx):
                I[m, i] = (c * I_in + 0.5 * e_cell[i]) / (c + 0.5)
                # Upwind interface value
                I_in = I[m, i]

        # Backward sweep for mu < 0 (I_inlet at x=1 is 0.0)
        for m in np.where(neg)[0]:
            I_in = 0.0
            c = abs(mu[m]) * knudsen / dx
            for i in range(nx - 1, -1, -1):
                I[m, i] = (c * I_in + 0.5 * e_cell[i]) / (c + 0.5)
                I_in = I[m, i]

        # Energy conservation update: e = sum(w * I)
        e_cell = np.sum(w[:, None] * I, axis=0)
        if np.max(np.abs(e_cell - e_old)) < tol:
            break

    x_centers = (np.arange(nx) + 0.5) * dx
    heat_flux = np.sum((w * mu)[:, None] * I, axis=0)
    return x_centers, e_cell, heat_flux
