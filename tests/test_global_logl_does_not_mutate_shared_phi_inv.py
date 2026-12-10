"""GlobalLikelihood.logL must not mutate a shared all-pulsar GP.

``makegp_fourier_allpsr`` stores a 1-D analytic inverse on ``Phi_inv``.
Copying that callable onto ``Phi.inv`` makes the metamath Woodbury add a
1-D precision to a 2-D block matrix (NaN) and poisons any later likelihood
that reuses the same GP object.
"""

from pathlib import Path

import numpy as np
import pytest

import discovery as ds

_WORKTREE = Path(__file__).resolve().parents[1]
_MISSING = object()


class MockPulsar:
    def __init__(self, name, ntoas, seed, pos):
        rng = np.random.default_rng(seed)
        span = 4.0 * 365.25 * 86400.0
        self.name = name
        self.toas = np.linspace(0.0, span, ntoas)
        self.toaerrs = np.full(ntoas, 5e-7)
        self.residuals = rng.normal(0.0, 5e-7, size=ntoas)
        t = (self.toas - self.toas.mean()) / span
        self.Mmat = np.column_stack((np.ones(ntoas), t, t**2))
        self.pos = np.asarray(pos, dtype=float)


def _fixed_noise(psr):
    return {f"{psr.name}_efac": 1.0, f"{psr.name}_log10_t2equad": -8.0}


def _white_timing(psr):
    return [
        psr.residuals,
        ds.makenoise_measurement_simple(psr, _fixed_noise(psr)),
        ds.makegp_timing(psr, svd=True, constant=1e-12),
    ]


def test_global_logl_does_not_mutate_allpsr_phi_inv():
    """Phi.inv stays put, and a later ArrayLikelihood matches its earlier value."""
    assert Path(ds.__file__).resolve().is_relative_to(_WORKTREE / "src")

    ds.config(kernels="metamath")

    psrs = [
        MockPulsar("psrA", ntoas=16, seed=0, pos=(1.0, 0.0, 0.0)),
        MockPulsar("psrB", ntoas=16, seed=1, pos=(0.0, 1.0, 0.0)),
    ]
    T = ds.getspan(psrs)
    components = 2
    crn = ds.makegp_fourier_allpsr(
        psrs, ds.powerlaw, components, T,
        common=["crn_log10_A", "crn_gamma"], name="crn",
    )
    red = ds.makecommongp_fourier(psrs, ds.powerlaw, components, T, name="rn")

    params = {"crn_log10_A": -14.2, "crn_gamma": 3.2}
    for psr in psrs:
        params[f"{psr.name}_rn_log10_A"] = -13.4
        params[f"{psr.name}_rn_gamma"] = 2.8

    def array_likelihood():
        return ds.ArrayLikelihood(
            [ds.PulsarLikelihood(_white_timing(psr)) for psr in psrs],
            commongp=red,
            globalgp=crn,
        )

    before = float(array_likelihood().logL(params))
    assert np.isfinite(before)

    inv_before = getattr(crn.Phi, "inv", _MISSING)

    per_pulsar = ds.GlobalLikelihood(
        [
            ds.PulsarLikelihood(
                _white_timing(psr)
                + [
                    ds.makegp_fourier(
                        psr, ds.powerlaw, components, T=T,
                        common=["crn_log10_A", "crn_gamma"], name="crn",
                    )
                ]
            )
            for psr in psrs
        ]
    )
    reference = float(per_pulsar.logL(params))
    assert np.isfinite(reference)

    global_like = ds.GlobalLikelihood(
        [ds.PulsarLikelihood(_white_timing(psr)) for psr in psrs],
        globalgp=crn,
    )
    global_value = float(global_like.logL(params))

    assert getattr(crn.Phi, "inv", _MISSING) is inv_before
    after = float(array_likelihood().logL(params))
    assert np.isfinite(after)
    assert after == pytest.approx(before, rel=0, abs=0)

    assert np.isfinite(global_value)
    assert global_value == pytest.approx(reference, rel=1e-6, abs=1e-4)
