"""project=True must change the timing likelihood in the two configs that dropped it.

``makegp_timing(..., project=True)`` is the flat-prior limit of the 1e40 timing
block. That limit differs from the explicit 1e40 Woodbury by the constant
``0.5 * m_tm * log(1e40)`` (see ``tests/single_precision/test_woodbury_proj.py``).
Bug 36 left the flag unread for ``variable=True`` and for ``kernels='matrix'``,
so those two likelihoods matched the unprojected model exactly.
"""
from __future__ import annotations

import numpy as np
import pytest

import discovery as ds
from discovery import _kernels


SIGMA2 = 1.0e40
NTOAS = 16


class MockPulsar:
    """One small pulsar: design matrix, residuals, and the attrs makegp_timing reads."""

    def __init__(self, ntoas=NTOAS, seed=36):
        rng = np.random.default_rng(seed)
        t = np.linspace(0.0, 10.0, ntoas)
        self.toas = t
        self.name = "J0000+0000"
        self.pos = np.array([1.0, 0.0, 0.0])
        self.residuals = rng.normal(0.0, 1e-6, ntoas)
        cols = [np.ones_like(t), t, t ** 2, rng.normal(size=ntoas)]
        self.Mmat = np.column_stack(cols)


@pytest.fixture(scope="module")
def psr():
    return MockPulsar()


@pytest.fixture(autouse=True)
def _reset_kernels():
    ds.config(kernels="matrix")
    yield
    ds.config(kernels="matrix")


def _logL(psr, *, kernels, variable, project):
    ds.config(kernels=kernels)
    white = _kernels.NoiseMatrix1D_novar(np.full(len(psr.residuals), 1e-12))
    rng = np.random.default_rng(7)
    kept_F = rng.standard_normal((len(psr.residuals), 2))
    kept = ds.ConstantGP(_kernels.NoiseMatrix1D_novar(np.ones(2)), kept_F)
    timing = ds.makegp_timing(psr, svd=True, variable=variable, project=project)
    like = ds.PulsarLikelihood([psr.residuals, white, kept, timing])
    return float(like.logL({})), type(like.N).__name__, timing.F.shape[1]


def _assert_projection_shifts_logL(off, on, m_tm):
    logL_off, kind_off, m_off = off
    logL_on, kind_on, m_on = on
    assert m_off == m_on == m_tm
    assert kind_on == "WoodburyProjKernel"
    assert kind_off != "WoodburyProjKernel"
    assert np.isfinite(logL_on) and np.isfinite(logL_off)
    # Flat-prior projection drops the divergent 1e40 normalisation.
    const = 0.5 * m_tm * np.log(SIGMA2)
    np.testing.assert_allclose(logL_on, logL_off + const, rtol=1e-6, atol=1e-4)


def test_variable_true_project_changes_likelihood(psr):
    """variable=True used to keep the 1e40 block; projection has to move logL."""
    off = _logL(psr, kernels="metamath", variable=True, project=False)
    on = _logL(psr, kernels="metamath", variable=True, project=True)
    _assert_projection_shifts_logL(off, on, m_tm=psr.Mmat.shape[1])


def test_matrix_backend_project_changes_likelihood(psr):
    """The default matrix backend used to ignore project=True."""
    off = _logL(psr, kernels="matrix", variable=False, project=False)
    on = _logL(psr, kernels="matrix", variable=False, project=True)
    _assert_projection_shifts_logL(off, on, m_tm=psr.Mmat.shape[1])


def _matrix_likelihood(psr, *, project, white):
    rng = np.random.default_rng(7)
    kept = ds.ConstantGP(
        ds.NoiseMatrix1D_novar(np.ones(2)),
        rng.standard_normal((len(psr.residuals), 2)),
    )
    timing = ds.makegp_timing(psr, svd=True, variable=False, project=project)
    return ds.PulsarLikelihood([psr.residuals, white, kept, timing])


def test_matrix_free_efac_projection_raises(psr):
    """A free EFAC is a variable kernel; projection must refuse it before solve."""
    ds.config(kernels="matrix")
    n = len(psr.residuals)

    def getN(params):
        return params["efac"] ** 2 * np.full(n, 1e-12)

    getN.params = ["efac"]
    white = ds.NoiseMatrix1D_var(getN)
    with pytest.raises(NotImplementedError):
        _matrix_likelihood(psr, project=True, white=white)


def test_common_basis_gap_is_prior_volume(psr):
    """make_kernelterms feeds GlobalLikelihood; the gap is only the prior volume."""
    ds.config(kernels="matrix")
    n = len(psr.residuals)
    white = ds.NoiseMatrix1D_novar(np.full(n, 1e-12))
    T = np.random.default_rng(3).standard_normal((n, 3))
    off = _matrix_likelihood(psr, project=False, white=white)
    on = _matrix_likelihood(psr, project=True, white=white)

    with pytest.raises(NotImplementedError, match="likelihood-only"):
        on.sample

    a0, b0, c0 = off.N.make_kernelterms(off.y, T)({})
    a1, b1, c1 = on.N.make_kernelterms(on.y, T)({})
    const = 0.5 * psr.Mmat.shape[1] * np.log(SIGMA2)
    np.testing.assert_allclose(a1, a0 + const, rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(b1, b0, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(c1, c0, rtol=1e-6, atol=1e-8)
