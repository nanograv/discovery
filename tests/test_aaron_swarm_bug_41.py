"""ArrayLikelihood.sample_conditional must return clogL coefficient blocks."""

import numpy as np
import pytest

import jax

import discovery as ds


class _Psr:
    def __init__(self, name, ntoas=8, seed=0):
        rng = np.random.default_rng(seed)
        self.name = name
        self.toas = np.linspace(0.0, 3.0 * 365.25 * 86400.0, ntoas)
        self.toaerrs = np.full(ntoas, 1e-6)
        self.residuals = rng.normal(0.0, 1e-6, ntoas)
        self.pos = np.array([1.0, 0.0, 0.0])


def _wn_psl(psr):
    """White-noise-only pulsar: no per-pulsar GP, so no ``.name``."""
    noise = {f"{psr.name}_efac": 1.0}
    return ds.PulsarLikelihood([
        psr.residuals,
        ds.makenoise_measurement_simple(psr, noise, add_equad=False),
    ])


def _hyper(names):
    out = {}
    for name in names:
        if name.endswith(")"):
            continue
        if "log10_A" in name:
            out[name] = -14.0
        elif "gamma" in name:
            out[name] = 3.0
        else:
            out[name] = 0.0
    return out


def _coeff_names(model):
    return [name for name in model.clogL.params if name.endswith(")")]


@pytest.fixture
def metamath():
    ds.config(kernels="metamath")
    yield
    ds.config(kernels="matrix")


def _array(psrs, commongp):
    psls = [_wn_psl(psr) for psr in psrs]
    assert all(not hasattr(psl, "name") for psl in psls)
    return ds.ArrayLikelihood(psls, commongp=commongp)


def _assert_draw_feeds_clogl(model, draw):
    names = _coeff_names(model)
    assert set(draw) == set(names)
    for name, value in draw.items():
        width = int(name[name.index("(") + 1:-1])
        arr = np.asarray(value)
        assert arr.shape == (width,)
        assert np.all(np.isfinite(arr))
    params = _hyper(model.clogL.params)
    params.update({name: np.asarray(value) for name, value in draw.items()})
    assert np.isfinite(float(model.clogL(params)))


def test_sample_conditional_keys_match_clogl(metamath):
    psrs = [_Psr("J0000+0000", seed=1), _Psr("J0001+0000", seed=2)]
    T = ds.getspan(psrs)
    commongp = ds.makecommongp_fourier(
        psrs, ds.powerlaw, components=2, T=T, name="rednoise")
    model = _array(psrs, commongp)

    key, draw = model.sample_conditional(
        jax.random.PRNGKey(0), _hyper(model.conditional.params))
    assert key.shape == (2,)
    _assert_draw_feeds_clogl(model, draw)


def test_sample_conditional_splits_commongp_list(metamath):
    psrs = [_Psr("J0000+0000", seed=1), _Psr("J0001+0000", seed=2)]
    T = ds.getspan(psrs)
    red = ds.makecommongp_fourier(
        psrs, ds.powerlaw, components=2, T=T, name="rednoise")
    dm = ds.makecommongp_fourier(
        psrs, ds.powerlaw, components=3, T=T, name="dmgp")
    model = _array(psrs, [red, dm])

    _, draw = model.sample_conditional(
        jax.random.PRNGKey(1), _hyper(model.conditional.params))
    _assert_draw_feeds_clogl(model, draw)
    # Each GP is its own block: 2 and 3 Fourier modes, sin and cos.
    assert np.asarray(draw["J0000+0000_rednoise_coefficients(4)"]).shape == (4,)
    assert np.asarray(draw["J0001+0000_dmgp_coefficients(6)"]).shape == (6,)
