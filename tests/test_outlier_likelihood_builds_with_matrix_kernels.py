"""Bug 25: outlier likelihood under a metamath session.

``make_outlier_likelihood`` always returns the matrix ``PulsarLikelihood``.
Its components must be matrix kernels even when ``ds.config(kernels='metamath')``
is active, and the session mode must be restored.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numpyro")

import discovery as ds
from discovery import _kernels, likelihood, matrix
from discovery.models.nanograv_single_pulsar_outlier import make_outlier_likelihood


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
