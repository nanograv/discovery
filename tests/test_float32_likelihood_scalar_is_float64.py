"""Float32 working dtype: logL scalars are combined in float64.

White-noise ``normal`` must return a float64 scalar. Cross-form ``clogL``
(``vectorgpcomponent``) must feed ``c^T F^T N^{-1} F c`` and ``c^T N^{-1} y``
straight into that float64 combine, still computed in float32.
"""

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import jax.numpy as jnp

import discovery as ds
from discovery import metamath, metamatrix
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


def _node(graph, description):
    matches = [name for name, node in graph.items()
               if getattr(node, "description", None) == description]
    assert len(matches) == 1, description
    return matches[0]


def test_vectorgpcomponent_cross_terms_enter_f64_combine():
    """One dummy pulsar, no ext signals: the cross terms are float32 inputs of logp."""
    graph = metamath.vectorgpcomponent(
        [None], [None], [None], None, None, 0.0, [], [])
    dm = metamatrix._dtype_map(graph, jnp.float32)
    logp = graph["logp"]
    quad = _node(graph, "c.T @ FtNmF @ c")
    cross = _node(graph, "sum(c * NmFty)")

    assert logp.f64_combine is True
    assert dm["logp"] is jnp.float64
    assert quad in logp.inputs
    assert cross in logp.inputs
    assert dm[quad] is jnp.float32 and dm[cross] is jnp.float32
    assert graph[quad].pin is False and graph[cross].pin is False
