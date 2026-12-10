#!/usr/bin/env python3
"""Tests for the parameter transforms in discovery.prior.

``makelogtransform_uniform`` and ``makelogtransform_classic`` map an unbounded
vector ``ys`` to the physical parameters. ``to_dict`` has to do that for a
single point (the likelihood path) and for a batch of samples whose last axis
is the parameter axis, such as the ``(nsamples, ndim)`` chain that NumPyro
returns. No pulsar data needed; the tests wrap a dummy likelihood around a
hand-built parameter-name list.
"""

import numpy as np
import pytest

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

from discovery import prior


# five scalars, each with a different standard prior range
SCALAR = ['B1855+09_efac', 'B1855+09_rednoise_log10_A', 'B1855+09_rednoise_gamma',
          'gw_log10_A', 'B1855+09_dmgp_alpha']

# array-valued parameters first, last and next to scalars: flat size 3 + 1 + 1 + 2 = 7
MIXED = ['B1855+09_red_noise_log10_rho(3)', 'gw_log10_A',
         'B1855+09_rednoise_gamma', 'J1909-3744_red_noise_log10_rho(2)']

# makelogtransform_classic handles scalar parameters only
TRANSFORMS = [
    pytest.param(prior.makelogtransform_uniform, SCALAR, id='uniform-scalar'),
    pytest.param(prior.makelogtransform_uniform, MIXED, id='uniform-mixed'),
    pytest.param(prior.makelogtransform_classic, SCALAR, id='classic-scalar'),
]


def _size(par):
    """Length of an array-valued parameter such as ``name(3)``; None for a scalar."""
    return int(par[par.index('(') + 1:par.index(')')]) if '(' in par else None


def _ndim(params):
    return sum(_size(par) or 1 for par in params)


def _df_columns(par):
    """The ``to_df`` column, or list of columns, that holds ``par``."""
    size = _size(par)
    if size is None:
        return par

    root = par[:par.index('(')]
    return [f'{root}[{i}]' for i in range(size)]


def _make_logl(params):
    """A dummy likelihood that depends on every parameter in ``params``."""
    def logl(p):
        return -0.5 * sum(jnp.sum(p[par]**2) for par in params)

    logl.params = list(params)
    return logl


def _ys(shape):
    return np.random.default_rng(69).uniform(-1.5, 1.5, size=shape)


@pytest.mark.unit
@pytest.mark.parametrize('transform, params', TRANSFORMS)
class TestLogTransform:

    @pytest.mark.parametrize('batch', [(3,), (11,), (2, 3)],
                             ids=['fewer-samples-than-params',
                                  'more-samples-than-params',
                                  'chains-by-samples'])
    def test_to_dict_batch_matches_single_points(self, transform, params, batch):
        """A batch of samples gives every parameter its samples, in batch order."""
        logx = transform(_make_logl(params))
        ndim = _ndim(params)
        ys = _ys(batch + (ndim,))

        batched = logx.to_dict(ys)
        singles = [logx.to_dict(y) for y in ys.reshape(-1, ndim)]

        assert list(batched) == params
        for par in params:
            expected = np.stack([np.asarray(single[par]) for single in singles])
            expected = expected.reshape(batch + expected.shape[1:])

            assert batched[par].shape == expected.shape
            np.testing.assert_allclose(batched[par], expected, rtol=1e-12)

    def test_to_dict_batch_matches_to_df(self, transform, params):
        """``to_dict`` and ``to_df`` return the same samples for a chain."""
        logx = transform(_make_logl(params))
        nsamples, ndim = 11, _ndim(params)
        ys = _ys((nsamples, ndim))

        batched = logx.to_dict(ys)
        df = logx.to_df(ys)

        assert df.shape == (nsamples, ndim)
        assert list(batched) == params
        for par in params:
            expected = df[_df_columns(par)].to_numpy()

            assert batched[par].shape == expected.shape
            np.testing.assert_allclose(batched[par], expected, rtol=1e-12)

    def test_to_dict_single_point_roundtrips_through_to_vec(self, transform, params):
        """A single point maps to scalars and vectors, and ``to_vec`` inverts it."""
        logx = transform(_make_logl(params))
        y = _ys((_ndim(params),))

        point = logx.to_dict(y)

        assert list(point) == params
        for par in params:
            size = _size(par)
            assert point[par].shape == (() if size is None else (size,))

        np.testing.assert_allclose(logx.to_vec(point), y, atol=1e-9)

    def test_transformed_logl_survives_jit_and_grad(self, transform, params):
        """The transformed likelihood still jits and differentiates."""
        logx = transform(_make_logl(params))
        ndim = _ndim(params)
        y = _ys((ndim,))

        np.testing.assert_allclose(jax.jit(logx)(y), logx(y), rtol=1e-12)

        grad = jax.jit(jax.grad(logx))(y)
        assert grad.shape == (ndim,)
        assert np.all(np.isfinite(grad))
