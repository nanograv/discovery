"""ArrayLikelihood(reference=) must accept a list of common GPs."""

from __future__ import annotations

import numpy as np

import jax

import discovery as ds

jax.config.update("jax_enable_x64", True)


class MockPulsar:
    """Tiny stand-in with the attributes the common-GP likelihood reads."""

    def __init__(self, name: str, ntoas: int = 16, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.name = name
        self.toas = np.linspace(0.0, 10.0 * 365.25 * 86400.0, ntoas)
        self.toaerrs = np.full(ntoas, 1e-7)
        self.residuals = rng.normal(0.0, 1e-7, ntoas)
        t = (self.toas - self.toas.mean()) / (365.25 * 86400.0)
        self.Mmat = np.column_stack([np.ones(ntoas), t, t ** 2])


def _theta(names: list[str], log10_A: float, gamma: float) -> dict[str, float]:
    out = {}
    for name in names:
        if "log10_A" in name:
            out[name] = log10_A
        elif "gamma" in name:
            out[name] = gamma
        else:
            raise AssertionError(f"unexpected parameter {name}")
    return out


def test_reference_commongp_list_logl_is_finite() -> None:
    """Two common GPs as a list: reference= logL matches the plain logL."""
    ds.config(kernels="metamath")
    psrs = [MockPulsar("J0000+0000", seed=0), MockPulsar("J1111-1111", seed=1)]
    span = ds.getspan(psrs)

    def psl(psr: MockPulsar) -> ds.PulsarLikelihood:
        noisedict = {f"{psr.name}_efac": 1.0, f"{psr.name}_log10_t2equad": -7.0}
        return ds.PulsarLikelihood([
            psr.residuals,
            ds.makenoise_measurement_simple(psr, noisedict),
            ds.makegp_timing(psr, svd=True, constant=1e-12),
        ])

    # components != npsr / 2, so Phi is not a square (npsr, 2*components) matrix.
    commongp = [
        ds.makecommongp_fourier(psrs, ds.powerlaw, 2, span, name="rn"),
        ds.makecommongp_fourier(psrs, ds.powerlaw, 3, span, name="dm"),
    ]
    plain = ds.ArrayLikelihood([psl(psr) for psr in psrs], commongp=commongp)
    names = plain.logL.params
    theta = _theta(names, log10_A=-13.5, gamma=3.5)
    theta_ref = _theta(names, log10_A=-14.2, gamma=2.8)

    baseline = float(plain.logL(theta))
    assert np.isfinite(baseline)

    referenced = ds.ArrayLikelihood(
        [psl(psr) for psr in psrs], commongp=commongp, reference=theta_ref,
    )
    value = float(referenced.logL(theta))
    assert np.isfinite(value)
    np.testing.assert_allclose(value, baseline, rtol=1e-8, atol=1e-6)
