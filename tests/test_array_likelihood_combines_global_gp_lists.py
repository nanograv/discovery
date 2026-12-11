"""ArrayLikelihood accepts a list of global GPs, and clogL keeps every coefficient."""

from __future__ import annotations

import numpy as np
import pytest

import discovery as ds


class MockPulsar:
    """Tiny stand-in with the attributes the Fourier GP builders read."""

    def __init__(self, name, pos, ntoas=8, seed=0):
        rng = np.random.default_rng(seed)
        year = 365.25 * 86400.0
        self.name = name
        self.toas = np.sort(rng.uniform(0.0, year, ntoas))
        self.toaerrs = np.full(ntoas, 1e-6)
        self.residuals = rng.normal(0.0, 1e-6, ntoas)
        self.pos = np.asarray(pos, dtype=float)


def _psrs():
    return [
        MockPulsar("J0000+0000", [1.0, 0.0, 0.0], seed=1),
        MockPulsar("J0001+0000", [0.0, 1.0, 0.0], seed=2),
    ]


def _likelihood(psrs, *, compound):
    T = ds.getspan(psrs)
    psls = [
        ds.PulsarLikelihood(
            [
                psr.residuals,
                ds.makenoise_measurement_simple(psr, {f"{psr.name}_efac": 1.0}, add_equad=False),
            ]
        )
        for psr in psrs
    ]
    rednoise = ds.makecommongp_fourier(psrs, ds.powerlaw, 2, T, name="rednoise")
    gw = ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf, 1, T, name="gw")
    dip = ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.dipole_orf, 2, T, name="dip")
    globalgp = [gw, dip]
    if compound:
        globalgp = ds.signals.CompoundGlobalGP(globalgp)
    return ds.ArrayLikelihood(psls, commongp=rednoise, globalgp=globalgp)


def _fill(names):
    scalar = [name for name in names if not str(name).endswith(")")]
    np.random.seed(0)
    params = ds.sample_uniform(
        scalar, {"dip_log10_A": [-18.0, -11.0], "dip_gamma": [0.0, 7.0]}
    )
    rng = np.random.default_rng(0)
    for name in names:
        if str(name).endswith(")"):
            width = int(str(name)[str(name).index("(") + 1 : -1])
            params[name] = 1e-6 * rng.normal(size=width)
    return params


@pytest.mark.parametrize("kernels", ["matrix", "metamath"])
def test_globalgp_list_clogl_is_finite(kernels):
    ds.config(kernels=kernels)
    psrs = _psrs()
    listed = _likelihood(psrs, compound=False)
    wrapped = _likelihood(psrs, compound=True)

    hyper = _fill(listed.logL.params)
    listed_logl = float(listed.logL(hyper))
    assert np.isfinite(listed_logl)
    assert np.allclose(listed_logl, float(wrapped.logL(hyper)))

    # components 1 and 2 -> 2 and 4 sin/cos coefficients; both pulsars, both GPs.
    expected = {f"{psr.name}_gw_coefficients(2)" for psr in psrs} | {
        f"{psr.name}_dip_coefficients(4)" for psr in psrs
    }
    global_coeffs = [
        name
        for name in listed.clogL.params
        if "_gw_coefficients" in name or "_dip_coefficients" in name
    ]
    assert set(global_coeffs) == expected
    assert len(global_coeffs) == 2 * len(psrs)

    coeffs = _fill(listed.clogL.params)
    listed_clogl = float(listed.clogL(coeffs))
    assert np.isfinite(listed_clogl)
    assert np.allclose(listed_clogl, float(wrapped.clogL(coeffs)))
