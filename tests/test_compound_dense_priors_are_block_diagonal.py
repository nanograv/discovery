"""Two dense-prior GPs combined with concat=True must give a finite logL.

CompoundGP used to hstack square Phi matrices whenever every member was 2-D.
Equal sizes then failed inside the solve; unequal sizes failed in the hstack.
The legacy matrix compound block-diagonalizes both.
"""

from __future__ import annotations

import numpy as np
import pytest

import discovery as ds


class _MockPulsar:
    """Tiny stand-in with the attributes fftcov GPs and white noise read."""

    def __init__(self, ntoas=16, seed=0):
        rng = np.random.default_rng(seed)
        tspan = 3.0 * 365.25 * 86400.0
        self.toas = np.sort(rng.uniform(0.0, tspan, ntoas))
        self.freqs = rng.uniform(800.0, 1600.0, ntoas)
        self.toaerrs = np.full(ntoas, 1.0e-6)
        self.residuals = rng.normal(0.0, 1.0e-7, ntoas)
        self.name = "J0000+0000"
        self.pos = np.array([1.0, 0.0, 0.0])


def _likelihood(psr, n_rn, n_dm):
    nd = {
        f"{psr.name}_efac": 1.0,
        f"{psr.name}_log10_t2equad": -7.0,
    }
    span = ds.getspan(psr)
    t0 = float(psr.toas.min())
    gps = [
        ds.makegp_fftcov(psr, ds.powerlaw, n_rn, T=span, t0=t0, name="rnfft"),
        ds.makegp_fftcov_dm(psr, ds.powerlaw, n_dm, T=span, t0=t0, name="dmfft"),
    ]
    return ds.PulsarLikelihood(
        [psr.residuals, ds.makenoise_measurement_simple(psr, nd), *gps],
        concat=True,
    )


def _params(model):
    pars = {}
    for name in model.logL.params:
        if "log10_A" in name:
            pars[name] = -13.6
        elif "gamma" in name:
            pars[name] = 3.5
        else:
            raise AssertionError(f"unexpected parameter {name}")
    return pars


@pytest.mark.parametrize("n_rn,n_dm", [(3, 3), (3, 5)])
def test_two_dense_fftcov_concat_logl(n_rn, n_dm):
    psr = _MockPulsar()
    ds.config(kernels="matrix")
    ref_model = _likelihood(psr, n_rn, n_dm)
    params = _params(ref_model)
    ref = float(ref_model.logL(params))

    ds.config(kernels="metamath")
    got = float(_likelihood(psr, n_rn, n_dm).logL(params))

    assert np.isfinite(ref)
    assert np.isfinite(got)
    np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-6)
