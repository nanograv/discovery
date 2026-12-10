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
