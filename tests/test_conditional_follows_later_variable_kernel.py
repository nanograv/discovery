"""GlobalLikelihood.conditional must follow a later variable kernel.

Pulsar 0 has only constant kernels. Pulsar 1 has a parameter-dependent
red-noise kernel. The conditional used to decide "all kernels constant"
from pulsar 0 and then evaluate every kernel solve with an empty params dict.
"""

import numpy as np
import pytest

import discovery as ds


class MockPulsar:
    def __init__(self, name, pos, ntoas=16, seed=0):
        rng = np.random.default_rng(seed)
        self.name = name
        self.toas = np.sort(rng.uniform(0.0, 10.0 * 365.25 * 86400.0, ntoas))
        self.toaerrs = np.full(ntoas, 1e-6)
        self.residuals = rng.normal(0.0, 1e-6, ntoas)
        self.backend_flags = np.array(["backend"] * ntoas)
        self.pos = np.asarray(pos, dtype=float)
        t = (self.toas - self.toas.mean()) / (365.25 * 86400.0)
        self.Mmat = np.column_stack([np.ones(ntoas), t, t**2])


def _white(psr):
    return {
        f"{psr.name}_backend_efac": 1.0,
        f"{psr.name}_backend_log10_t2equad": -8.0,
    }


def _model():
    psrs = [
        MockPulsar("J0000+0000", [1.0, 0.0, 0.0], seed=1),
        MockPulsar("J0605+3757", [0.0, 1.0, 0.0], seed=2),
    ]
    T = ds.getspan(psrs)
    psls = []
    for i, psr in enumerate(psrs):
        parts = [
            psr.residuals,
            ds.makenoise_measurement(psr, _white(psr)),
            ds.makegp_timing(psr, svd=True, constant=1e-12),
        ]
        if i > 0:
            parts.append(ds.makegp_fourier(psr, ds.powerlaw, 2, T=T, name="rn"))
        psls.append(ds.PulsarLikelihood(parts))
    return ds.GlobalLikelihood(
        psls,
        globalgp=ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf, 2, T, name="gw"),
    )


@pytest.mark.parametrize("kernels", ["matrix", "metamath"])
def test_conditional_follows_variable_pulsar(kernels):
    ds.config(kernels=kernels)
    cond = _model().conditional
    assert "J0605+3757_rn_log10_A" in cond.params
    assert "J0605+3757_rn_gamma" in cond.params
    params = {name: (-14.0 if "log10_A" in name else 4.0) for name in cond.params}
    mu, cf = cond(params)
    mu = np.asarray(mu)
    assert mu.ndim == 1 and mu.size > 0 and np.all(np.isfinite(mu))
    factor = np.asarray(cf[0])
    assert factor.shape == (mu.size, mu.size) and np.all(np.isfinite(factor))
