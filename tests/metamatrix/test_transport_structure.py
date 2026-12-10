"""Structural invariants of the transport: wiring, not numerics.

A synthetic 40-TOA fixture with no real data, so this runs in about a second;
`test_transport.py` covers the arithmetic on real pulsars.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import discovery as ds  # noqa: E402
from discovery import transport as tr  # noqa: E402

N_TOA = 40


@pytest.fixture(autouse=True)
def _metamath():
    ds.config(kernels="metamath")
    yield
    ds.config(kernels="matrix")


class _UnitRef:
    """Reference noise N0 = I."""

    description = "unit"

    def solve(self, W):
        return np.asarray(W, dtype=float), None


def _blocks(ks=(3, 2)):
    rng = np.random.default_rng(0)

    def unit_precision(k):
        def precision(params):
            return np.ones(k)
        precision.params = []
        return precision

    return [
        tr.TransportBlock(f"b{i}", rng.standard_normal((N_TOA, k)),
                          {f"c{i}": slice(0, k)}, unit_precision(k))
        for i, k in enumerate(ks)
    ]


def _transport(origin="conditional_mode", ks=(3, 2)):
    rng = np.random.default_rng(1)
    return tr.Transport(
        _blocks(ks),
        reference_noise=_UnitRef(),
        reference_residual=rng.standard_normal(N_TOA),
        origin=origin,
    )


# --- origin ------------------------------------------------------------------


@pytest.mark.parametrize("origin", ["conditional_mode", "zero"])
def test_origin_is_stored(origin):
    t = _transport(origin)
    assert t.origin == origin


def test_unknown_origin_is_refused_at_the_boundary():
    with pytest.raises(ValueError, match="origin must be one of"):
        _transport("middle")


# --- dimensions and the block index ----------------------------------------


def test_dimension_is_an_int_equal_to_the_column_count():
    t = _transport(ks=(3, 2, 4))
    assert t.dimension == 9


def test_block_index_slices_are_contiguous_and_ordered():
    t = _transport(ks=(3, 2, 4))
    spans = [t.index[f"c{i}"] for i in range(3)]
    assert [(s.start, s.stop) for s in spans] == [(0, 3), (3, 5), (5, 9)]


# --- the origin actually reaches the bake ----------------------------------


def test_mode_origin_bakes_a_translation_and_zero_does_not():
    assert _transport("conditional_mode")._b0 is not None
    assert _transport("zero")._b0 is None


def test_mode_origin_requires_a_reference_residual():
    with pytest.raises(ValueError, match="requires reference_residual"):
        tr.Transport(_blocks(), reference_noise=_UnitRef(),
                     origin="conditional_mode")


# --- diagnostics --------------------------------------------------------------


def test_diagnostics_reports_the_structure():
    d = _transport().diagnostics()
    assert d["origin"] == "conditional_mode"
    assert d["dimension"] == 5
    assert [b["name"] for b in d["blocks"]] == ["b0", "b1"]


def test_array_transport_takes_the_common_origin():
    at = tr.ArrayTransport([_transport(), _transport()])
    assert at.origin == "conditional_mode"
    assert at._b0 is not None
    xi = np.zeros((2, 5))
    q, _ = at.apply({}, xi)
    np.testing.assert_allclose(q[0], _transport().apply({}, xi[0])[0], rtol=1e-12)


def test_split_names_the_coefficient_blocks():
    t = _transport()
    parts = t.split(np.arange(5.0))
    assert list(parts) == ["c0", "c1"]
    np.testing.assert_array_equal(parts["c1"], [3.0, 4.0])


def test_array_transport_refuses_a_mixed_origin():
    with pytest.raises(ValueError, match="all-or-none origin"):
        tr.ArrayTransport([_transport("conditional_mode"), _transport("zero")])
