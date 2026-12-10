"""GlobalLikelihood.conditional when a global GP has no analytic Phi_inv.

One pulsar, a diagonal measurement kernel plus one constant local GP (so the
pulsar kernel is a Woodbury with make_kernelsolve), and one two-component
global Fourier GP. Two priors make Phi_inv None; conditional must still
return the dense posterior mean and precision factor.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import discovery as ds
from discovery import utils
from discovery._kernels import NoiseMatrix1D


class MockPulsar:
    def __init__(self, name, toas, toaerrs, residuals, pos):
        self.name = name
        self.toas = np.asarray(toas, dtype=np.float64)
        self.toaerrs = np.asarray(toaerrs, dtype=np.float64)
        self.residuals = np.asarray(residuals, dtype=np.float64)
        self.pos = np.asarray(pos, dtype=np.float64)


def _dense_prior(f, df, log10_A):
    """SPD covariance on the Fourier coefficients, not a diagonal spectrum."""
    n = f.shape[0]
    amp = 10.0 ** log10_A
    eye = jnp.eye(n, dtype=f.dtype)
    return amp * (eye + 0.2 * jnp.ones((n, n), dtype=f.dtype))


def _dense_posterior(phi, k_cov, y, f_global):
    """mu, Sigma^{-1} for Sigma^{-1} = Phi^{-1} + F^T K^{-1} F."""
    phi_inv = np.linalg.inv(phi)
    k_inv_y = np.linalg.solve(k_cov, y)
    k_inv_f = np.linalg.solve(k_cov, f_global)
    precision = phi_inv + f_global.T @ k_inv_f
    mu = np.linalg.solve(precision, f_global.T @ k_inv_y)
    return mu, precision


@pytest.mark.unit
def test_conditional_without_analytic_phi_inv():
    ds.config(kernels="metamath")
    rng = np.random.default_rng(18)
    ntoas = 8
    toas = np.linspace(0.0, 10.0, ntoas)
    toaerrs = np.ones(ntoas)
    residuals = rng.normal(scale=0.5, size=ntoas)
    psr = MockPulsar("J0000+0000", toas, toaerrs, residuals, [1.0, 0.0, 0.0])

    noise = ds.makenoise_measurement_simple(
        psr, {f"{psr.name}_efac": 1.0}, add_equad=False
    )
    # One local column so the pulsar kernel is a Woodbury, not a bare noise matrix.
    local_f = np.linspace(-1.0, 1.0, ntoas)[:, None]
    local_phi = np.array([0.3])
    local_gp = utils.ConstantGP(NoiseMatrix1D(local_phi), local_f)

    span = ds.getspan([psr])
    global_gp = ds.makeglobalgp_fourier(
        [psr],
        [_dense_prior, _dense_prior],
        [ds.hd_orf, ds.monopole_orf],
        1,
        span,
        name="gw",
    )
    assert global_gp.Phi_inv is None

    psl = ds.PulsarLikelihood([psr.residuals, noise, local_gp])
    gl = ds.GlobalLikelihood([psl], globalgp=global_gp)
    params = {"gw_hdorf_log10_A": 0.0, "gw_monopoleorf_log10_A": 0.0}

    mu, cf = gl.conditional(params)
    mu = np.asarray(mu, dtype=np.float64)
    factor = np.tril(np.asarray(cf[0], dtype=np.float64))

    phi = np.asarray(global_gp.Phi.getN(params), dtype=np.float64)
    sigma2 = psr.toaerrs ** 2
    k_cov = np.diag(sigma2) + local_phi[0] * (local_f @ local_f.T)
    mu_dense, precision = _dense_posterior(
        phi, k_cov, psr.residuals, np.asarray(global_gp.Fs[0], dtype=np.float64)
    )

    assert np.all(np.isfinite(mu))
    assert np.all(np.isfinite(factor))
    np.testing.assert_allclose(mu, mu_dense, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(factor @ factor.T, precision, rtol=1e-8, atol=1e-10)
