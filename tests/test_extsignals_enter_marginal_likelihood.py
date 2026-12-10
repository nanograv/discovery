"""ArrayLikelihood marginal logL and conditional must include ExtSignals.

A deterministic signal subtracted from the residuals changes both the
marginal likelihood and the conditional GP mean. clogL already does this;
logL and conditional used to drop the signal.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import discovery as ds
from discovery import _kernels


class MockPulsar:
    """Two-pulsar stand-in: TOAs, residuals, and a name. No feather file."""

    def __init__(self, name, ntoas=16, seed=0):
        rng = np.random.default_rng(seed)
        span = 8.0 * 365.25 * 86400.0
        self.name = name
        self.toas = np.linspace(0.0, span, ntoas)
        self.toaerrs = np.full(ntoas, 1e-7)
        self.residuals = rng.normal(0.0, 1e-7, ntoas)


def _extsignal(psrs):
    """One-column signal at 8/T, outside a 2-component Fourier GP."""
    span = float(psrs[0].toas[-1] - psrs[0].toas[0])
    fs = []
    for k, psr in enumerate(psrs):
        wave = 1e-6 * np.sin(2.0 * np.pi * 8.0 * psr.toas / span + 0.3 * k)
        fs.append(wave.reshape(-1, 1))

    def coeffs(params):
        amp = params["ext_amp"]
        return jnp.array([[amp], [1.5 * amp]])

    coeffs.params = ["ext_amp"]
    return ds.ExtSignal(fs, coeffs, name="ext")


def _model(psrs, residuals, extsignals=None):
    psls = [
        ds.PulsarLikelihood(
            [np.asarray(y, dtype=float), _kernels.NoiseMatrix1D_novar(psr.toaerrs**2)]
        )
        for psr, y in zip(psrs, residuals)
    ]
    commongp = ds.makecommongp_fourier(
        psrs, ds.powerlaw, components=2, T=ds.getspan(psrs), name="red"
    )
    return ds.ArrayLikelihood(psls, commongp=commongp, extsignals=extsignals)


def _fill(names, amp):
    params = {"ext_amp": amp}
    for name in names:
        if name == "ext_amp":
            params[name] = amp
        elif "log10_A" in name:
            params[name] = -14.0
        elif "gamma" in name:
            params[name] = 3.0
        else:
            raise AssertionError(f"unexpected parameter {name}")
    return params


def _subtract(psrs, ext, params):
    coeff = np.asarray(ext.coeffs(params))
    return [
        np.asarray(psr.residuals) - np.asarray(ext.Fs[i]) @ coeff[i]
        for i, psr in enumerate(psrs)
    ]


@pytest.mark.parametrize("kernels", ["matrix", "metamath"])
def test_extsignal_moves_logl_and_conditional(kernels):
    ds.config(kernels=kernels)
    psrs = [MockPulsar("J0000+0000", seed=0), MockPulsar("J0001+0000", seed=1)]
    ext = _extsignal(psrs)
    model = _model(psrs, [psr.residuals for psr in psrs], extsignals=[ext])

    assert "ext_amp" in model.logL.params

    low = _fill(model.logL.params, 1.0)
    high = _fill(model.logL.params, 4.0)
    logl_low = float(model.logL(low))
    logl_high = float(model.logL(high))
    assert abs(logl_high - logl_low) > 1.0

    removed = _model(psrs, _subtract(psrs, ext, high))
    np.testing.assert_allclose(logl_high, float(removed.logL(high)), rtol=1e-6, atol=1e-5)

    # matrix ArrayLikelihood.conditional has no kernel implementation and
    # raises before it can see a residual. The metamath path does compute.
    if kernels != "metamath":
        return

    assert "ext_amp" in model.conditional.params
    mu_low = np.asarray(model.conditional(low)[0])
    mu_high = np.asarray(model.conditional(high)[0])
    assert not np.allclose(mu_low, mu_high)
    mu_removed = np.asarray(removed.conditional(high)[0])
    np.testing.assert_allclose(mu_high, mu_removed, rtol=1e-6, atol=1e-8)
