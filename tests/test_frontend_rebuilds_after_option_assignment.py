"""Assigning ArrayLikelihood options after logL/clogL is built must take effect."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import discovery as ds
from discovery import likelihood_metamath, metamath

_YEAR = 365.25 * 86400.0


class MockPulsar:
    """Minimal pulsar: white noise plus a Fourier common GP, ntoas <= 32."""

    def __init__(self, name, ntoas=16, seed=0):
        rng = np.random.default_rng(seed)
        self.name = name
        self.toas = np.sort(rng.uniform(0.0, 10.0 * _YEAR, ntoas))
        self.toaerrs = np.full(ntoas, 1.0e-6)
        self.residuals = rng.normal(0.0, 1.0e-6, ntoas)
        self.backend_flags = np.array(["B"] * ntoas)


def _psl(psr):
    noisedict = {
        f"{psr.name}_B_efac": 1.0,
        f"{psr.name}_B_log10_t2equad": -8.0,
    }
    return ds.PulsarLikelihood([
        psr.residuals,
        ds.makenoise_measurement(psr, noisedict),
    ])


def _gp(psrs, components):
    return ds.makecommongp_fourier(
        psrs, ds.powerlaw, components=components, T=ds.getspan(psrs), name="rednoise",
    )


def _draw(names, seed):
    rng = np.random.default_rng(seed)
    point = {}
    for name in names:
        if name.endswith(")"):
            size = int(name[name.index("(") + 1:-1])
            point[name] = rng.normal(scale=1.0e-7, size=size)
        elif "log10_A" in name:
            point[name] = -14.0
        else:
            point[name] = 4.0
    return point


def _array(psls, commongp, **kwargs):
    return ds.ArrayLikelihood(psls, commongp=commongp, **kwargs)


def _density(value):
    """Scalar log-density. A decentered clogL returns ``(logp, coefficients)``."""
    return value[0] if isinstance(value, tuple) else value


def test_option_assignment_rebuilds_cached_frontends():
    worktree = Path(__file__).resolve().parents[1]
    assert Path(likelihood_metamath.__file__).resolve().is_relative_to(worktree)

    ds.config(kernels="metamath")
    psrs = [
        MockPulsar("J0000+0000", ntoas=16, seed=1),
        MockPulsar("J1111-1111", ntoas=16, seed=2),
    ]
    psls = [_psl(psr) for psr in psrs]
    model = _array(psls, _gp(psrs, 2))
    params = _draw(model.logL.params, seed=0)
    stale = float(model.logL(params))

    wide = _gp(psrs, 4)
    model.commongp = wide
    updated = float(model.logL(params))
    fresh = float(_array(psls, wide).logL(params))
    np.testing.assert_allclose(updated, fresh, rtol=1e-8, atol=1e-6)
    assert abs(updated - stale) > 1.0e-2

    reference = dict(params)
    model.reference = reference
    with_ref = float(model.logL(params))
    fresh_ref = float(_array(psls, wide, reference=dict(reference)).logL(params))
    np.testing.assert_allclose(with_ref, fresh_ref, rtol=1e-8, atol=1e-6)
    assert isinstance(model.vsm.P_ref, metamath.NoiseMatrix)

    coefficients = _draw(model.clogL.params, seed=1)
    centered = float(_density(model.clogL(coefficients)))
    model.decenter = True
    decentered = float(_density(model.clogL(coefficients)))
    fresh_decenter = _array(psls, wide, reference=dict(reference), decenter=True)
    np.testing.assert_allclose(
        decentered,
        float(_density(fresh_decenter.clogL(coefficients))),
        rtol=1e-8,
        atol=1e-6,
    )
    assert abs(decentered - centered) > 1.0e-4

    cached_residual = model.clogL
    model.clogl_form = "residual"
    assert model.clogl_form_resolved == "residual"
    assert model.clogL is not cached_residual
    fresh_form = _array(
        psls, wide, reference=dict(reference), decenter=True, clogl_form="residual",
    )
    np.testing.assert_allclose(
        float(_density(model.clogL(coefficients))),
        float(_density(fresh_form.clogL(coefficients))),
        rtol=1e-8,
        atol=1e-6,
    )

    kept = model.clogL
    with pytest.raises(ValueError, match="unknown clogl_form"):
        model.clogl_form = "not-a-form"
    assert model.clogl_form == "residual"
    assert model.clogL is kept
