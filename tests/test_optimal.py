from pathlib import Path

import numpy as np
import pytest

import discovery as ds

DATA = Path(__file__).resolve().parent.parent / "data"
PSRNAMES = ["B1855+09", "J0023+0923", "B1953+29"]
NCOMP = 14


@pytest.fixture(scope="module")
def os_obj(default_kernels):
    psrs = [ds.Pulsar.read_feather(DATA / f"v1p1_de440_pint_bipm2019-{name}.feather") for name in PSRNAMES]
    Tspan = ds.getspan(psrs)
    gbl = ds.GlobalLikelihood([
        ds.PulsarLikelihood([
            psr.residuals,
            ds.makenoise_measurement(psr, psr.noisedict),
            ds.makegp_timing(psr, svd=True),
            ds.makegp_fourier(psr, ds.powerlaw, NCOMP, T=Tspan, common=["gw_log10_A", "gw_gamma"], name="gw"),
        ])
        for psr in psrs
    ])
    return ds.OS(gbl)


@pytest.mark.integration
def test_shift_zero_phases_matches_os(os_obj):
    """With zero phase shifts, the phase-shifted OS equals the plain OS.

    os.shift sums Re(t_i,k conj(t_j,k)) over frequencies k, which with zero phases is
    the same dot product os.os_rhosigma computes. rtol 1e-10 allows for the different
    summation order in float64 (roundoff ~1e-15).
    """
    params = {"gw_log10_A": -14.5, "gw_gamma": 13.0 / 3.0}
    assert set(os_obj.params) == set(params)

    expected = os_obj.os(params)
    shifted = os_obj.shift(params, np.zeros((len(PSRNAMES), NCOMP)))

    for key in ("os", "os_sigma", "snr"):
        np.testing.assert_allclose(shifted[key], expected[key], rtol=1e-10, err_msg=key)
