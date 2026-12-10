"""An ExtSignal built for fewer pulsars must not broadcast across the array."""

import numpy as np
import pytest

import discovery as ds


class _Pulsar:
    def __init__(self, name, ntoas, seed):
        rng = np.random.default_rng(seed)
        self.name = name
        self.toas = np.linspace(0.0, 3.0 * 365.25 * 86400.0, ntoas)
        self.toaerrs = np.full(ntoas, 1e-6)
        self.residuals = rng.normal(0.0, 1e-7, ntoas)
        self.pos = np.array([1.0, 0.0, 0.0])
        self.mintoa = float(self.toas.min())
        t = (self.toas - self.toas.mean()) / (365.25 * 86400.0)
        self.Mmat = np.vstack([np.ones_like(t), t, t**2]).T


def _pulsars(n=3, ntoas=8):
    return [_Pulsar(f"J{i}", ntoas, i) for i in range(n)]


def _likelihood(psrs, extsignals):
    psls = []
    for psr in psrs:
        nd = {f"{psr.name}_efac": 1.0}
        psls.append(
            ds.PulsarLikelihood(
                [
                    psr.residuals,
                    ds.makenoise_measurement_simple(psr, nd, add_equad=False),
                    ds.makegp_timing(psr, svd=True),
                ]
            )
        )
    gp = ds.makecommongp_fourier(
        psrs, ds.powerlaw, components=2, T=ds.getspan(psrs), name="red"
    )
    return ds.ArrayLikelihood(psls, commongp=gp, extsignals=extsignals)


@pytest.mark.parametrize("kernels", ["matrix", "metamath"])
def test_extsignal_pulsar_axis_must_match_likelihood(kernels):
    ds.config(kernels=kernels)
    try:
        psrs = _pulsars()
        span = ds.getspan(psrs)
        short = ds.makecw_extsignal(psrs[:1], components=2, T=span, pulsarterm=False, name="cw")
        with pytest.raises(ValueError, match="has 1 bases for 3 pulsars"):
            _likelihood(psrs, [short])

        full = ds.makecw_extsignal(psrs, components=2, T=span, pulsarterm=False, name="cw")
        assert _likelihood(psrs, [full]).extsignals == [full]
    finally:
        ds.config(kernels="matrix")
