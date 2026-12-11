"""Replacing `residuals` on a metamath likelihood rebuilds every frontend."""

import numpy as np
import pytest

import discovery as ds

from ._comparison import assert_close


@pytest.fixture
def metamath():
    ds.config(kernels="metamath")
    yield
    ds.config(kernels="matrix")


def _psl(psr, residuals=None):
    return ds.PulsarLikelihood([
        psr.residuals if residuals is None else residuals,
        ds.makenoise_measurement(psr, psr.noisedict),
        ds.makegp_timing(psr, svd=True),
        ds.makegp_fourier(psr, ds.powerlaw, components=10, name="rednoise"),
    ])


def _global(psrs, residuals=None):
    residuals = [None] * len(psrs) if residuals is None else residuals
    T = ds.getspan(psrs)
    return ds.GlobalLikelihood(
        [_psl(psr, r) for psr, r in zip(psrs, residuals)],
        globalgp=ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf,
                                         components=5, T=T, name="gw"))


def _array(psrs, residuals=None):
    residuals = [None] * len(psrs) if residuals is None else residuals
    T = ds.getspan(psrs)
    return ds.ArrayLikelihood(
        [ds.PulsarLikelihood([psr.residuals if r is None else r,
                              ds.makenoise_measurement(psr, psr.noisedict),
                              ds.makegp_timing(psr, svd=True)])
         for psr, r in zip(psrs, residuals)],
        commongp=ds.makecommongp_fourier(psrs, ds.powerlaw, components=10, T=T,
                                         name="rednoise"))


# frontends touched before the swap: none, the one the old code dropped, the rest
@pytest.mark.parametrize("touched", [(), ("logL",), ("clogL", "conditional")])
def test_pulsar(psr, metamath, touched):
    new = 0.5 * psr.residuals
    ref = _psl(psr, new)
    p0 = ds.sample_uniform(ref.logL.params)

    model = _psl(psr)
    for name in touched:
        getattr(model, name)
    model.residuals = new

    assert_close(model.logL(p0), ref.logL(p0), kind="logL")
    assert_close(model.conditional(p0)[0], ref.conditional(p0)[0], kind="coeffs")


def test_global(psrs, metamath):
    new = [0.5 * psr.residuals for psr in psrs]
    ref = _global(psrs, new)
    p0 = ds.sample_uniform(ref.logL.params)

    model = _global(psrs)
    model.logL, model.conditional
    model.residuals = new

    assert_close(model.logL(p0), ref.logL(p0), kind="logL")
    assert_close(model.conditional(p0)[0], ref.conditional(p0)[0], kind="coeffs")


@pytest.mark.parametrize("touched", [(), ("logL", "conditional")])
def test_array(psrs, metamath, touched):
    new = [0.5 * psr.residuals for psr in psrs]
    ref = _array(psrs, new)
    p0 = ds.sample_uniform(ref.logL.params)

    model = _array(psrs)
    for name in touched:
        getattr(model, name)
    model.residuals = new

    assert_close(model.logL(p0), ref.logL(p0), kind="logL")
    assert_close(model.conditional(p0)[0], ref.conditional(p0)[0], kind="coeffs")
