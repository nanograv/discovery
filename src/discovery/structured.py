"""Separable Fourier prior for global GPs.

A single ORF matrix ``Gamma`` and a diagonal Fourier spectrum ``phi`` give the
coefficient covariance ``Gamma kron diag(phi)`` in pulsar-major order. Its
log-density needs only the constant Cholesky factor of ``Gamma``, never the
dense ``(npsr * k, npsr * k)`` matrix.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import jax.numpy as jnp
import jax.scipy as jsp

from . import utils


def diagonal_fourier_covariance(func):
    """Tag a PSD function that returns one independent variance per Fourier
    coefficient (a 1-D array). Untagged PSDs keep the dense covariance path.
    """
    func.fourier_covariance = "diagonal"
    return func


def separable_contrib(c, phi, orf_cholesky, orf_logdet):
    """Log-density of the ``(npsr, k)`` coefficients ``c`` under
    ``Gamma kron diag(phi)``, with ``Gamma = orf_cholesky @ orf_cholesky.T``.
    """
    white = jsp.linalg.solve_triangular(orf_cholesky, c, lower=True)
    logdet = c.shape[1] * orf_logdet + c.shape[0] * jnp.sum(jnp.log(phi))
    return -0.5 * (jnp.sum(white * white / phi) + logdet)


@dataclass(frozen=True)
class SeparableFourierPrior:
    """``Gamma kron diag(spectrum(params))`` with ``Gamma`` factorized once."""

    orf_cholesky: jnp.ndarray
    orf_logdet: float
    orf_diagonal: jnp.ndarray
    spectrum: Callable

    @classmethod
    def build(cls, orf, spectrum):
        """Raise ``numpy.linalg.LinAlgError`` unless ``orf`` is symmetric
        positive definite.
        """
        orf = np.asarray(orf, dtype=np.float64)
        if not np.allclose(orf, orf.T, rtol=1e-13, atol=1e-15):
            raise np.linalg.LinAlgError("separable ORF must be symmetric")
        chol = np.linalg.cholesky(orf)
        return cls(orf_cholesky=utils.jnparray(chol),
                   orf_logdet=2.0 * float(np.sum(np.log(np.diag(chol)))),
                   orf_diagonal=utils.jnparray(np.diag(orf)),
                   spectrum=spectrum)

    @property
    def params(self):
        return list(self.spectrum.params)

    def marginal_precision(self, params):
        """``1 / diag(Gamma kron diag(phi))`` as an ``(npsr, k)`` array."""
        # bake dtype: a float32 reciprocal of a (1 ns)^2-scale variance is
        # quantised and its second derivative overflows.
        phi = jnp.asarray(self.spectrum(params), dtype=utils.bake_dtype())
        orf = jnp.asarray(self.orf_diagonal, dtype=utils.bake_dtype())
        return 1.0 / (orf[:, None] * phi[None, :])
