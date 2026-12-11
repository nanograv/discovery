"""WoodburyProjKernel.make_solve must apply W transpose for ECORR noise.

The scalar marginal uses W^T W and is blind to the asymmetry. Sherman-Morrison
ECORR with unequal variances inside an epoch has W != W.T, so the TOA-space
solve and any kernel nested on it disagree with the dense flat-prior operator.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from discovery import metamath as mh
from discovery import metamatrix as mm


class MockPulsar:
    """Tiny heteroscedastic pulsar. ntoas stays <= 64; no release data."""

    def __init__(self, name="J1855+09", ntoas=40, seed=2):
        if ntoas > 64:
            raise ValueError("ntoas must be <= 64")
        rng = np.random.default_rng(seed)
        self.name = name
        self.toas = np.sort(rng.uniform(53000.0, 57000.0, ntoas))
        self.toaerrs = 10.0 ** rng.uniform(-0.5, 0.5, ntoas)
        self.residuals = rng.normal(size=ntoas)


def _flat_prior_precision(C, M, y):
    """Flat-prior precision A and discovery's marginal (with -n/2 log 2pi)."""
    Ci = np.linalg.inv(C)
    G = M.T @ Ci @ M
    A = Ci - Ci @ M @ np.linalg.solve(G, M.T @ Ci)
    logL = -0.5 * y @ A @ y - 0.5 * (np.linalg.slogdet(C)[1] + np.linalg.slogdet(G)[1]
                                     + len(y) * np.log(2 * np.pi))
    return A, logL


def test_woodbury_proj_make_solve_matches_dense_reference():
    """make_solve and a nested Woodbury logL match the dense flat-prior operator.

    Diagonal noise (symmetric W) and Sherman-Morrison ECORR (W != W.T) are
    both checked. The ECORR epochs are heteroscedastic, so a final W in place
    of W^T is an O(1) error rather than round-off.
    """
    psr = MockPulsar(ntoas=40)
    n = len(psr.toas)
    rng = np.random.default_rng(2)
    n_epoch = 8
    U = np.zeros((n, n_epoch), dtype=int)
    for i in range(n_epoch * 4):
        U[i, i // 4] = 1
    Nd = np.asarray(psr.toaerrs, dtype=float) ** 2
    # Unequal N inside an epoch is what makes the ECORR whitener nonsymmetric.
    assert np.ptp(Nd[:4]) > 0.1

    P = rng.uniform(0.2, 3.0, n_epoch)
    y = np.asarray(psr.residuals, dtype=float)
    t = np.asarray(psr.toas, dtype=float)
    t = (t - t.mean()) / t.std()
    M = np.column_stack([np.ones(n), t, t**2])
    Fk = rng.normal(size=(n, 4))
    phi = rng.uniform(0.5, 3.0, 4)
    F2 = rng.normal(size=(n, 5))
    phi2 = rng.uniform(0.5, 3.0, 5)
    K = np.diag(Nd) + U.astype(float) @ np.diag(P) @ U.T.astype(float)

    cases = [
        ("SM", mh.NoiseMatrixSM(Nd, U, P), K),
        ("diag", mh.NoiseMatrix1D(Nd), np.diag(Nd)),
    ]
    yj = jnp.asarray(y)
    for label, noise, Kd in cases:
        proj = mh.WoodburyProjKernel(noise, M, Fk, mh.NoiseMatrix1D(phi))
        C = Kd + Fk @ np.diag(phi) @ Fk.T
        A, logL = _flat_prior_precision(C, M, y)
        solved, _ = mm.func(proj.make_solve)(yj, params={})
        err_solve = np.max(np.abs(np.asarray(solved) - A @ y))
        err_logL = abs(float(mm.func(proj.make_kernelproduct(yj))(params={})) - logL)
        outer = mh.WoodburyKernel(proj, F2, mh.NoiseMatrix1D(phi2))
        _, logL_nested = _flat_prior_precision(C + F2 @ np.diag(phi2) @ F2.T, M, y)
        err_nested = abs(float(mm.func(outer.make_kernelproduct(yj))(params={})) - logL_nested)
        assert err_solve < 1e-8, f"{label} make_solve err {err_solve:.3e}"
        assert err_logL < 1e-8, f"{label} logL err {err_logL:.3e}"
        assert err_nested < 1e-8, f"{label} nested logL err {err_nested:.3e}"
