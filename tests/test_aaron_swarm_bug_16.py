"""Positional graph arguments stay put when an output ignores one of them."""
from __future__ import annotations

import pytest

from discovery import metamatrix as mm


@mm.graph
def _two(g, a, b):
    g.node(lambda x: x * 10.0, [a], name="outa")
    g.node(lambda x: x * 1.0, [b], name="outb")


@mm.graph
def _outer(g, sub, a, b):
    sub(a, b)


@mm.graph
def _three(g, a, b, c):
    g.node(lambda x: x * 10.0, [a], name="outa")
    g.node(lambda x: x * 1.0, [c], name="outc")


@mm.graph
def _outer_partial(g, sub, a, c):
    sub(a, g.leaf(7.0, name="bconst"), c)


def test_unused_first_argument_keeps_its_position():
    # Default output is outb, which does not read a.
    f = mm.func(_two(None, None))
    assert f.args == ["a", "b"]
    assert float(f(1.0, 2.0)) == 2.0


def test_unused_argument_in_applied_subgraph():
    f = mm.func(_outer(_two(None, None), None, None))
    assert float(f(1.0, 2.0)) == 2.0


def test_explicitly_pruned_subgraph_does_not_shift_arguments():
    pruned = mm.prune_graph(_two(None, None), output="outb")
    f = mm.func(_outer(pruned, None, None))
    assert float(f(1.0, 2.0)) == 2.0


def test_partially_constant_apply_does_not_shift_later_arguments():
    # b is constant; outc reads only c. a must not capture c's value.
    f = mm.func(_outer_partial(_three(None, None, None), None, None))
    assert float(f(1.0, 2.0)) == 2.0


@mm.graph
def _trailing(g, a, b):
    g.node(lambda x: x * 1.0, [b], name="outb")
    g.leaf(None, name="c")


def test_trailing_argument_does_not_become_the_output():
    graph = _trailing(None, None)
    pruned = mm.prune_graph(graph, output="outb")
    assert next(reversed(pruned)) == "outb"
    f = mm.func(graph, output="outb")
    assert f.args == ["a", "b", "c"]
    assert float(f(1.0, 2.0, 3.0)) == 2.0


def test_wrong_positional_count_raises():
    f = mm.func(_two(None, None))
    with pytest.raises(ValueError):
        f(1.0)
    with pytest.raises(ValueError):
        f(1.0, 2.0, 3.0)
