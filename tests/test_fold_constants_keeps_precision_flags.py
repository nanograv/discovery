"""A partially folded Apply must keep pin and f64_combine flags."""

from __future__ import annotations

from discovery import metamatrix as mm


@mm.graph
def _add(g, a, b):
    g.node(lambda x, y: x + y, [a, b])


def _partial_apply(mark):
    """Apply a subgraph to one constant and one runtime argument, then mark it."""
    g = mm.GraphBuilder()
    sub = g.leaf(_add(None, None), name="sub")
    a = g.leaf(1.0, name="a")
    b = g.leaf(None, name="b")
    applied = sub(a, b)
    mark(g, applied)
    _ = 0.0 + applied
    return g.graph


def _apply_nodes(graph):
    return [node for node in graph.values() if isinstance(node, mm.Node) and node.op is mm.Apply]


def test_partial_fold_keeps_pin_and_f64_combine():
    for mark, attr in (
        (lambda g, node: g.pin_f64(node), "pin"),
        (lambda g, node: g.combine_f64(node), "f64_combine"),
    ):
        graph = _partial_apply(mark)
        before = _apply_nodes(graph)
        assert len(before) == 1
        assert getattr(before[0], attr) is True

        after = _apply_nodes(mm.fold_constants(graph))
        assert len(after) == 1
        assert getattr(after[0], attr) is True
