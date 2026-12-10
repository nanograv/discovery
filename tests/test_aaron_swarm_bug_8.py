"""Metamath logL for an ill-conditioned dense squared-exponential prior.

A time-domain GP whose length scale is several times the node spacing has
cond(Phi) ~ 1e10. The marginal covariance stays well behaved, so a dense
Cholesky reference is stable; the metamath logL must match it.
"""

import numpy as np

import discovery as ds
from discovery import metamatrix


def _toy_pulsar(n=20, spacing_days=30.0):
    """One TOA per node, ntoas <= 32, node spacing of ``spacing_days``."""
    spacing = 86400.0 * spacing_days
    rng = np.random.default_rng(0)
    psr = ds.Pulsar()
    psr.name = "J0000+0000"
    psr.toas = np.arange(n, dtype=float) * spacing
    psr.freqs = np.full(n, 1400.0)
    psr.toaerrs = np.full(n, 1e-6)
    psr.residuals = rng.normal(0.0, 1e-6, size=n)
    return psr


def _dense_logl(y, sig2, F, Phi):
    """Marginal logL from a Cholesky of N + F Phi F^T. No explicit inverse.

    Discovery drops the 2 pi term, so this is -1/2 y^T Sigma^{-1} y - 1/2 log|Sigma|.
    """
    sigma = np.diag(np.asarray(sig2, dtype=float)) + np.asarray(F) @ np.asarray(Phi) @ np.asarray(F).T
    chol = np.linalg.cholesky(sigma)
    whitened = np.linalg.solve(chol, np.asarray(y, dtype=float))
    return -0.5 * float(whitened @ whitened) - float(np.sum(np.log(np.diag(chol))))


def test_metamath_long_squared_exponential_matches_dense_logl():
    assert "aaron-bug-8" in metamatrix.__file__, metamatrix.__file__

    psr = _toy_pulsar()
    # Bin width just under the 30-day TOA spacing, so each TOA is its own node.
    dt = 86400.0 * 29.0
    efac, log10_equad = 1.0, -10.0
    noisedict = {
        f"{psr.name}_efac": efac,
        f"{psr.name}_log10_t2equad": log10_equad,
    }
    sig2 = efac**2 * (psr.toaerrs**2 + 10.0 ** (2.0 * log10_equad))

    ds.config(kernels="metamath")
    gp = ds.makegp_timedomain_dm(
        psr, ds.square_exponential_kernel(), dt=dt, name="dm_gp"
    )
    model = ds.PulsarLikelihood(
        [psr.residuals, ds.makenoise_measurement_simple(psr, noisedict), gp]
    )

    # log10_ell is in days. 10^2 = 100 days is already several times the
    # 30-day node spacing; 10^3 = 1000 days is the smooth-GP regime.
    sigma_key = f"{psr.name}_dm_gp_log10_sigma_sq_exp"
    ell_key = f"{psr.name}_dm_gp_log10_ell"
    for log10_ell in (1.5, 2.0, 2.5, 3.0):
        params = {sigma_key: -6.5, ell_key: log10_ell}
        phi = np.asarray(gp.Phi.getN(params))
        assert phi.shape == (len(psr.toas), len(psr.toas))
        if log10_ell >= 2.0:
            assert np.linalg.cond(phi) > 1e8

        reference = _dense_logl(psr.residuals, sig2, gp.F, phi)
        got = float(model.logL(params))
        np.testing.assert_allclose(
            got, reference, rtol=0.0, atol=1e-4,
            err_msg=f"log10_ell={log10_ell}",
        )
