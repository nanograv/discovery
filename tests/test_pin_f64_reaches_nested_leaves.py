"""pin_f64 must reach nested GraphLeafs.

A pinned consumer only marks ancestors inside its own graph. The nested
solve that produces ``(Nmy, lN)`` is a GraphLeaf and, with a sampled white-noise
hyperparameter, does not constant-fold. Those values have to be built in
float64, matching an inline pin, rather than forwarded from a float32 subgraph.
"""
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import jax.numpy as jnp

from discovery import metamatrix as mm
from discovery import utils


def _noise_graphs(pin):
    rng = np.random.default_rng(1)
    n = 20000
    y = rng.normal(size=n) * 1e-6
    sig2 = (rng.uniform(0.5, 2.0, size=n) * 1e-6) ** 2

    def Nfun(params):
        return params["efac"] ** 2 * jnp.asarray(sig2)

    Nfun.params = ["efac"]

    @mm.graph
    def noisesolve(g, y, N):
        g.node(lambda n, yy: mm.matrix_solve(n, yy), [N, y])

    @mm.graph
    def top(g, y, Nsolve):
        solved = Nsolve(y)
        Nmy = g.node(lambda pair: pair[0], [solved], name="Nmy")
        lN = g.node(lambda pair: pair[1], [solved], name="lN")
        yt = g.dot(y, Nmy, name="ytNmy")
        if pin:
            g.pin_f64(lN)
            g.pin_f64(yt)
        g.pair(yt, lN, name="out")

    efac = 1.3
    N = efac ** 2 * sig2
    ref = (float(np.dot(y, y / N)), float(np.sum(np.log(np.abs(N)))))
    return top(y, noisesolve(None, Nfun)), ref


def test_pin_f64_nested_solve_matches_float64_reference():
    """Pinned lN / y^T N^-1 y from a nested solve agree with a float64 reference."""
    graph, (ref_yt, ref_lN) = _noise_graphs(pin=True)
    utils.config(backend="jax", working=jnp.float32)
    try:
        lN = mm.func(graph, output="lN")(params={"efac": 1.3})
        yt = mm.func(graph, output="ytNmy")(params={"efac": 1.3})
    finally:
        utils.config(backend="jax")

    assert lN.dtype == jnp.float64
    assert yt.dtype == jnp.float64
    # Float64 round-off, not the ~1e-2 / ~1e-5 float32 errors of the nested graph.
    np.testing.assert_allclose(lN, ref_lN, rtol=0, atol=1e-8)
    np.testing.assert_allclose(yt, ref_yt, rtol=0, atol=1e-9)


def test_unpinned_nested_solve_stays_float32():
    """A nested solve with no pin still runs in the working dtype."""
    graph, _ = _noise_graphs(pin=False)
    utils.config(backend="jax", working=jnp.float32)
    try:
        lN = mm.func(graph, output="lN")(params={"efac": 1.3})
    finally:
        utils.config(backend="jax")

    assert lN.dtype == jnp.float32


def test_fold_constants_keeps_pin_on_partial_apply():
    """Partial constant-folding must not drop pin / f64_combine on a rebuilt Apply."""

    @mm.graph
    def inner(g, a, b):
        g.node(lambda x, y: x + y, [a, b])

    @mm.graph
    def outer(g, sub, a):
        b = g.leaf(np.asarray(1.0))
        g.pin_f64(g.apply(sub, a, b))

    graph = outer(inner(None, None), None)
    for node in graph.values():
        if isinstance(node, mm.Node) and node.op is mm.Apply:
            node.f64_combine = True

    folded = mm.fold_constants(graph)
    apply_nodes = [node for node in folded.values()
                   if isinstance(node, mm.Node) and node.op is mm.Apply]
    assert len(apply_nodes) == 1
    assert apply_nodes[0].pin is True
    assert apply_nodes[0].f64_combine is True
