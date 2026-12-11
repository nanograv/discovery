"""Legacy config must reconfigure matrix.py, not only utils.py.

`matrix.config` and `discovery.config(backend=..., factor=...)` used to rebind
the names the legacy kernels read. A later move of `config` into utils.py left
matrix.py holding import-time copies, and `discovery.config` stopped accepting
the numerical keywords.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import discovery as ds
from discovery import likelihood, matrix, prior, utils


@pytest.fixture(autouse=True)
def _restore_backend():
    yield
    jax.config.update("jax_enable_x64", True)
    utils.config(backend="jax", factor="cholesky")


def test_legacy_config_roundtrip():
    kernels = ds.config()

    matrix.config(backend="jax", factor="lu")
    assert matrix.matrix_factor.__name__ == "lu_factor"
    assert matrix.matrix_norm == 1.0
    assert matrix.matrix_factor is utils.matrix_factor
    assert matrix.matrix_solve is utils.matrix_solve

    matrix.config(backend="numpy", factor="cholesky")
    assert matrix.jnp is np
    assert matrix.jnp.__name__ == "numpy"
    sample = matrix.jnparray([1.0])
    assert sample.dtype == np.float64
    assert type(sample[0]).__name__ == "float64"
    assert matrix.matrix_factor.__name__ == "cho_factor"
    assert matrix.matrix_norm == 2.0
    assert prior.jnp is np

    matrix.config(backend="jax", factor="cholesky", regularize_FtNmF=True)
    assert matrix.regularize_FtNmF is True

    # Float32 regularisation is the working= knob (x64 stays on). The legacy
    # names have to follow it; import-time copies stay False.
    jax.config.update("jax_enable_x64", True)
    matrix.config(backend="jax", factor="cholesky", working=jax.numpy.float32)
    assert matrix.single_precision is True
    assert matrix.regularize_FtNmF is True
    assert prior.jnp is matrix.jnp

    # x64 off with the default working dtype does not select float32. The
    # legacy flag must still track that live decision.
    jax.config.update("jax_enable_x64", False)
    matrix.config(backend="jax", factor="cholesky")
    assert matrix.regularize_FtNmF is utils.regularize_FtNmF
    assert matrix.regularize_FtNmF is False

    ds.config(backend="numpy", factor="cholesky")
    assert matrix.jnp is np
    assert matrix.matrix_factor.__name__ == "cho_factor"
    assert matrix.matrix_norm == 2.0
    assert prior.jnp is np
    assert ds.config() == kernels

    ds.config(backend="jax", factor="lu")
    assert matrix.matrix_factor.__name__ == "lu_factor"
    assert matrix.matrix_norm == 1.0
    assert matrix.matrix_factor is utils.matrix_factor
    assert ds.config() == kernels


def test_legacy_likelihood_rejects_metamath_kernels():
    ds.config(kernels="metamath")
    y = np.zeros(3)
    likelihood.PulsarLikelihood([y, matrix.NoiseMatrix1D_novar(y + 1.0)])  # explicit legacy pieces
    with pytest.raises(TypeError, match="discovery.PulsarLikelihood"):
        likelihood.PulsarLikelihood([y, ds.NoiseMatrix1D_novar(y + 1.0)])
