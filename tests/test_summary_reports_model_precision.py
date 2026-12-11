"""Summary header names the model's own kernel family and working dtype."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import discovery as ds
from discovery import utils


class MockPulsar:
    def __init__(self, name="J0000+0000", ntoas=8):
        self.name = name
        self.toas = np.linspace(0.0, 1.0, ntoas)
        self.toaerrs = np.ones(ntoas)
        self.residuals = np.zeros(ntoas)


def test_summary_header_reports_model_precision_and_backend():
    """A float32 metamath model stays labelled that way after the global mode changes."""
    jax.config.update("jax_enable_x64", True)
    saved = ds.config()
    ds.config(kernels="metamath")
    utils.config(backend="jax", working=jnp.float32)
    try:
        psr = MockPulsar(ntoas=8)
        model = ds.PulsarLikelihood([
            psr.residuals,
            ds.makenoise_measurement_simple(
                psr, {f"{psr.name}_efac": 1.0}, add_equad=False
            ),
        ])
        header = "discovery model summary   (backend: metamath, float32)"
        assert model.summary().splitlines()[0] == header
        assert type(model).__module__ == "discovery.likelihood_metamath"

        ds.config(kernels="matrix")
        assert model.summary().splitlines()[0] == header
    finally:
        utils.config(backend="jax")
        ds.config(kernels=saved)
        jax.config.update("jax_enable_x64", True)
