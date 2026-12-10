"""Bug 25: outlier likelihood under a metamath session.

``make_outlier_likelihood`` always returns the matrix ``PulsarLikelihood``.
Its components must be matrix kernels even when ``ds.config(kernels='metamath')``
is active, and the session mode must be restored. Matrix and metamath
``PulsarLikelihood`` constructors reject the other family's kernels.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numpyro")

import discovery as ds
from discovery import _kernels, likelihood, likelihood_metamath, matrix, metamath
from discovery.models.nanograv_single_pulsar_outlier import make_outlier_likelihood
from discovery.utils import VariableGP


class _TinyPulsar:
    """Smallest pulsar the outlier builder will accept. No feather file."""

    def __init__(self):
        n = 8
        self.name = "J0000+0000"
        self.toas = np.linspace(0.0, 3.0 * 365.25 * 86400.0, n)
        self.toaerrs = np.full(n, 1e-6)
        self.residuals = np.zeros(n)
        self.freqs = np.full(n, 1400.0)
        self.backend_flags = np.array(["A"] * n)
        self.pos = np.array([1.0, 0.0, 0.0])
        t = np.linspace(-1.0, 1.0, n)
        self.Mmat = np.column_stack([np.ones(n), t, t**2])


def _assert_matrix_woodbury(psrl):
    assert type(psrl) is likelihood.PulsarLikelihood
    assert type(psrl.N) is matrix.WoodburyKernel_varNP
    assert isinstance(psrl.N.N_var, matrix.VariableKernel)


def test_make_outlier_likelihood_under_metamath_builds_matrix_woodbury():
    previous = ds.config()
    try:
        ds.config(kernels="metamath")
        psrl = make_outlier_likelihood(_TinyPulsar(), components=2)
        _assert_matrix_woodbury(psrl)
        assert ds.config() == "metamath"
        assert _kernels.get_mode() == "metamath"
    finally:
        ds.config(kernels=previous)


def test_make_outlier_likelihood_under_matrix_builds_matrix_woodbury():
    previous = ds.config()
    try:
        ds.config(kernels="matrix")
        psrl = make_outlier_likelihood(_TinyPulsar(), components=2)
        _assert_matrix_woodbury(psrl)
        assert ds.config() == "matrix"
        assert _kernels.get_mode() == "matrix"
    finally:
        ds.config(kernels=previous)


def _variable_pair():
    """One white-noise kernel and one GP, both from the caller's kernel family."""

    def values(params):
        return np.ones(4)

    values.params = []

    def phi(params):
        return np.ones(2)

    phi.params = []
    return values, phi


def test_matrix_pulsar_likelihood_rejects_metamath_kernel():
    values, phi = _variable_pair()
    noise = metamath.NoiseMatrix1D(values)
    gp = VariableGP(metamath.NoiseMatrix1D(phi), np.ones((4, 2)))
    with pytest.raises(TypeError, match="does not accept metamath"):
        likelihood.PulsarLikelihood([np.zeros(4), noise, gp])


def test_metamath_pulsar_likelihood_rejects_matrix_kernel():
    values, phi = _variable_pair()
    noise = matrix.NoiseMatrix1D_var(values)
    gp = VariableGP(matrix.NoiseMatrix1D_var(phi), np.ones((4, 2)))
    with pytest.raises(TypeError, match="does not accept matrix"):
        likelihood_metamath.PulsarLikelihood([np.zeros(4), noise, gp])


def test_patched_matrix_names_still_build_pulsar_likelihood():
    from discovery._kernel_switch import patched_kernels

    values, phi = _variable_pair()
    with patched_kernels():
        noise = matrix.NoiseMatrix1D_var(values)
        gp = VariableGP(matrix.NoiseMatrix1D_var(phi), np.ones((4, 2)))
        psrl = likelihood.PulsarLikelihood([np.zeros(4), noise, gp])
    assert type(psrl) is likelihood.PulsarLikelihood
