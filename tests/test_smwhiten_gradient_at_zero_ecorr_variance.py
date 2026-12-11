"""smwhiten gradients stay finite on degenerate ECORR epochs.

A zero-variance epoch and an all-padding exposure column make the
per-epoch factor u exactly zero. The forward whitener is already correct
there; reverse-mode AD through the old rational expression is not.
"""

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from discovery import metamath as mh
from discovery import metamatrix as mm


def test_smwhiten_gradient_finite_for_degenerate_ecorr_epochs():
    # Epoch 0: two TOAs, variance exactly 0. Epoch 1: no TOAs.
    # Epoch 2: one TOA with ordinary variance, so K is not diagonal.
    exposure = np.zeros((3, 3))
    exposure[0, 0] = 1.0
    exposure[1, 0] = 1.0
    exposure[2, 2] = 1.0

    base = np.array([1.0, 1.5, 2.0])
    base_n = jnp.asarray(base)
    y_np = np.array([0.2, -0.4, 0.1])
    y = jnp.asarray(y_np)
    epoch_p = 1.0

    def get_n(params):
        return base_n * params["efac"] ** 2

    get_n.params = ["efac"]

    def get_p(params):
        return jnp.array([0.0, 1.0, epoch_p * 10.0 ** (2.0 * params["lec"])])

    get_p.params = ["lec"]

    whiten = mm.func(mh.NoiseMatrixSM(get_n, exposure, get_p).make_whiten)

    def whitened_sum(efac):
        whitened, _logdet = whiten(y, params={"efac": efac, "lec": 0.0})
        return jnp.sum(whitened)

    efac = 1.0
    gradient = jax.grad(whitened_sum)(efac)
    assert bool(jnp.isfinite(gradient))

    whitened, _logdet = whiten(y, params={"efac": efac, "lec": 0.0})
    variance = efac**2 * base
    expected = np.array(
        [
            y_np[0] / np.sqrt(variance[0]),
            y_np[1] / np.sqrt(variance[1]),
            y_np[2] / np.sqrt(variance[2] + epoch_p),
        ]
    )
    np.testing.assert_allclose(whitened, expected, rtol=1e-12, atol=1e-12)

    # P = 0 kills the rank-1 correction, so only the diagonal whitener depends
    # on efac there. The occupied epoch is a one-TOA rank-1 update.
    scale = efac**2 * base[2] + epoch_p
    expected_grad = (
        -y_np[0] / (efac**2 * np.sqrt(base[0]))
        - y_np[1] / (efac**2 * np.sqrt(base[1]))
        - y_np[2] * efac * base[2] * scale ** -1.5
    )
    np.testing.assert_allclose(gradient, expected_grad, rtol=1e-10, atol=1e-12)
