"""project=True must not be silently ignored.

``makegp_timing(..., project=True)`` is the flat-prior limit of the 1e40 timing
block. Only the metamath path with a constant timing basis implements it. Bug 36
left the flag unread for ``variable=True`` and for ``kernels='matrix'``, so those
models kept the 1e40 prior without saying so. Both now raise.
"""
import numpy as np
import pytest

import discovery as ds
from discovery import _kernels


class MockPulsar:
    """One small pulsar: design matrix, residuals, and the attrs makegp_timing reads."""

    def __init__(self, ntoas=16, seed=36):
        rng = np.random.default_rng(seed)
        t = np.linspace(0.0, 10.0, ntoas)
        self.toas = t
        self.name = "J0000+0000"
        self.pos = np.array([1.0, 0.0, 0.0])
        self.residuals = rng.normal(0.0, 1e-6, ntoas)
        self.Mmat = np.column_stack([np.ones_like(t), t, t ** 2, rng.normal(size=ntoas)])


@pytest.fixture(scope="module")
def psr():
    return MockPulsar()


@pytest.fixture(autouse=True)
def _reset_kernels():
    ds.config(kernels="matrix")
    yield
    ds.config(kernels="matrix")


def _likelihood(psr, kernels):
    ds.config(kernels=kernels)
    n = len(psr.residuals)
    white = _kernels.NoiseMatrix1D_novar(np.full(n, 1e-12))
    kept_F = np.random.default_rng(7).standard_normal((n, 2))
    kept = ds.ConstantGP(_kernels.NoiseMatrix1D_novar(np.ones(2)), kept_F)
    timing = ds.makegp_timing(psr, svd=True, project=True)
    return ds.PulsarLikelihood([psr.residuals, white, kept, timing])


def test_variable_timing_projection_raises(psr):
    with pytest.raises(NotImplementedError, match="variable=False"):
        ds.makegp_timing(psr, svd=True, variable=True, project=True)


def test_matrix_backend_projection_raises(psr):
    with pytest.raises(NotImplementedError, match="metamath"):
        _likelihood(psr, "matrix")


def test_metamath_projection_still_builds(psr):
    like = _likelihood(psr, "metamath")
    assert type(like.N).__name__ == "WoodburyProjKernel"
    assert np.isfinite(float(like.logL({})))
