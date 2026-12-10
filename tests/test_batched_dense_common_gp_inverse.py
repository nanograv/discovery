"""ArrayLikelihood logL for a dense per-pulsar common-GP prior.

`makecommongp_fftcov` yields Phi of shape (npsr, k, k). On the metamath path
that prior is inverted by `matrix_inv`, which used to handle only ndim 1 and 2.
"""

import numpy as np
import pytest

import discovery as ds


class MockPulsar:
    def __init__(self, name, toas, toaerrs, residuals):
        self.name = name
        self.toas = np.asarray(toas, dtype=float)
        self.toaerrs = np.asarray(toaerrs, dtype=float)
        self.residuals = np.asarray(residuals, dtype=float)


def _dense_logl(psls, commongp, params):
    """Sum of per-pulsar Gaussian log-densities."""
    phi = np.asarray(commongp.Phi.getN(params), dtype=float)
    assert phi.ndim == 3 and phi.shape[0] == len(psls)
    total = 0.0
    for i, psl in enumerate(psls):
        noise = np.asarray(psl.N.N, dtype=float)
        basis = np.asarray(commongp.F[i], dtype=float)
        y = np.asarray(psl.y, dtype=float)
        cov = np.diag(noise) + basis @ phi[i] @ basis.T
        quad = float(y @ np.linalg.solve(cov, y))
        _, logdet = np.linalg.slogdet(cov)
        total += -0.5 * quad - 0.5 * float(logdet) - 0.5 * len(y) * np.log(2 * np.pi)
    return total


@pytest.mark.unit
def test_metamath_fftcov_commongp_logl_matches_dense():
    rng = np.random.default_rng(0)
    pulsars = []
    for name, start in (("J0000+0001", 53000.0), ("J0000+0002", 53120.0)):
        toas = start + np.linspace(0.0, 300.0, 8)
        toaerrs = np.full(toas.shape, 1e-6)
        pulsars.append(MockPulsar(name, toas, toaerrs, rng.normal(0.0, toaerrs)))

    ds.config(kernels="metamath")
    nd = {
        "J0000+0001_efac": 1.1,
        "J0000+0001_log10_t2equad": -8.0,
        "J0000+0002_efac": 0.9,
        "J0000+0002_log10_t2equad": -7.5,
    }
    psls = [
        ds.PulsarLikelihood(
            [p.residuals, ds.makenoise_measurement_simple(p, nd)]
        )
        for p in pulsars
    ]
    span = ds.getspan(pulsars)
    t0 = min(p.toas.min() for p in pulsars)
    commongp = ds.makecommongp_fftcov(
        pulsars, ds.powerlaw, 3, span, t0=t0, name="rnfft"
    )
    like = ds.ArrayLikelihood(psls, commongp=commongp)

    params = {}
    for key in like.logL.params:
        if "log10_A" in key:
            params[key] = -13.6
        elif "gamma" in key:
            params[key] = 3.2
        else:
            raise AssertionError(f"unexpected parameter {key}")

    got = float(like.logL(params))
    ref = _dense_logl(psls, commongp, params)
    assert np.isfinite(got)
    assert got == pytest.approx(ref, rel=1e-5, abs=1e-5)
