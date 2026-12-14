"""Tests for the parameter transforms in discovery.prior."""

from types import SimpleNamespace

import numpy as np
import pytest

from discovery import prior

SCALAR = ['B1855+09_efac', 'B1855+09_rednoise_log10_A', 'gw_log10_A']
MIXED = ['B1855+09_red_noise_log10_rho(3)', 'gw_log10_A', 'J1909-3744_red_noise_log10_rho(2)']


@pytest.mark.unit
@pytest.mark.parametrize('transform, params, ndim', [
    (prior.makelogtransform_uniform, SCALAR, 3),
    (prior.makelogtransform_uniform, MIXED, 6),
    (prior.makelogtransform_classic, SCALAR, 3),
])
def test_to_dict_gives_each_parameter_its_samples(transform, params, ndim):
    logx = transform(SimpleNamespace(params=params))
    ys = np.random.default_rng(69).uniform(-1.5, 1.5, size=(8, ndim))

    batched, singles = logx.to_dict(ys), [logx.to_dict(y) for y in ys]

    assert list(batched) == params
    for par in params:
        np.testing.assert_allclose(batched[par], np.stack([single[par] for single in singles]))

MATRIX_NAME = 'B1855+09_fgp_variance(6,6)'
MATRIX_PRIOR = {'.*variance.*': [0.0, 1e-12]}


@pytest.mark.unit
def test_flat_size_accepts_scalar_and_1d_and_rejects_2d():
    assert prior._flat_size('gw_log10_A') == 1
    assert prior._flat_size('B1855+09_red_noise_log10_rho(3)') == 3
    with pytest.raises(ValueError, match='matrix-valued.*noisedict='):
        prior._flat_size(MATRIX_NAME)


@pytest.mark.unit
@pytest.mark.parametrize('priordict', [{}, MATRIX_PRIOR])
def test_makelogtransform_uniform_rejects_matrix_parameter(priordict):
    with pytest.raises(ValueError, match='matrix-valued.*noisedict='):
        prior.makelogtransform_uniform(SimpleNamespace(params=[MATRIX_NAME]), priordict)


@pytest.mark.unit
def test_sample_uniform_rejects_matrix_parameter_when_matched():
    with pytest.raises(ValueError, match='matrix-valued.*noisedict='):
        prior.sample_uniform([MATRIX_NAME], MATRIX_PRIOR)
    with pytest.raises(KeyError, match='No known prior'):
        prior.sample_uniform([MATRIX_NAME])
    assert prior.sample_uniform([MATRIX_NAME], fail=False) == {}
