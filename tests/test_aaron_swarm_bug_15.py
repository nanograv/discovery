"""White-noise logL stays float64 when the working dtype is float32.

The metamath ``normal`` graph (measurement-noise-only likelihood) used to
accumulate and return its scalar in the working dtype. Woodbury logL already
combines in float64; this locks the same contract for the white-noise path.
"""

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import jax.numpy as jnp

import discovery as ds
from discovery import utils


class MockPulsar:
    """One tiny white-noise pulsar; no feather files."""

    def __init__(self, name="J0000+0000", ntoas=16):
        rng = np.random.default_rng(0)
        self.name = name
        self.toas = np.linspace(53000.0, 54000.0, ntoas)
        self.toaerrs = np.full(ntoas, 0.5)
        self.residuals = rng.normal(size=ntoas)


def test_whitenoise_logl_is_float64_under_float32_working():
    psr = MockPulsar(ntoas=16)
    ds.config(kernels="metamath")
    utils.config(backend="jax", working=jnp.float32)
    try:
        assert utils.working_dtype() == jnp.float32
        model = ds.PulsarLikelihood(
            [psr.residuals, ds.makenoise_measurement_simple(psr)]
        )
        logl = model.logL(ds.sample_uniform(model.logL.params))
        assert logl.shape == ()
        assert logl.dtype == jnp.float64
    finally:
        utils.config(backend="jax")
        ds.config(kernels="matrix")
