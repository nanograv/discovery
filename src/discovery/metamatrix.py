from __future__ import annotations

from dataclasses import dataclass, replace
from collections import OrderedDict, deque
from typing import Callable, Dict, List, Union, Iterable, Any, Optional
import functools
import inspect
import ast
from unicodedata import name

import numpy as np

import jax
import jax.numpy as jnp
import jax.scipy as jsp

from . import prior
from . import utils

Array = jax.Array

keepgraph = False


def _cast_to(x, dtype):
    """Convert floating arrays in `x` to `dtype`.

    Tuples and lists are walked so an Apply result or an arg-less GraphLeaf
    value (the `(Nmy, lN)` pair from a nested solve, for example) is cast
    elementwise. A non-float leaf (integer index, bool, Python scalar) passes
    through untouched.

    This is the per-edge cast of the stage-2 graph precision pass: when a node
    reads one of its inputs, the input is converted to *the reading node's*
    dtype. That is what lets one value (e.g. N) feed a float64 consumer (ytNmy)
    and a float32 consumer (FtNmF) at the same time.
    """
    if isinstance(x, tuple):
        return tuple(_cast_to(v, dtype) for v in x)
    if isinstance(x, list):
        return [_cast_to(v, dtype) for v in x]
    dt = getattr(x, "dtype", None)
    if dt is not None and jnp.issubdtype(dt, jnp.floating):
        return jnp.asarray(x, dtype=dtype)
    return x


def _dtype_map(graph: Graph, working) -> Dict[str, Any]:
    """Decide the float dtype of every node in the graph.

    Default target is `working` (float32 in single precision). float64 is
    injected only by pins: any node marked `pin=True`, and every node it depends
    on (its ancestors), are float64 so the pinned value is built entirely in
    float64. Everything else stays `working`.

    A node marked `f64_combine=True` is *also* float64, but it does NOT propagate
    backward: only that node computes in float64 (its inputs are cast up on read),
    its ancestors keep the working dtype. This is the 'Half A' final-combination
    boundary -- the opposite of a pin.

    Returns name -> dtype. When `working` is float64 every node maps to float64,
    so the per-edge cast in build_callable_from_graph is a no-op. (Depends only on
    `working`, not on global config, so visualize_graph can preview any regime;
    in production working_dtype() is float64 exactly when not single precision.)
    """
    if working == jnp.float64:
        return {name: jnp.float64 for name in graph}

    pinned = [name for name, node in graph.items()
              if isinstance(node, Node) and getattr(node, "pin", False)]

    f64 = set()
    q = deque(pinned)
    while q:
        name = q.popleft()
        if name in f64:
            continue
        f64.add(name)
        node = graph.get(name)
        if isinstance(node, Node):
            for inp in node.inputs:
                if inp not in f64:
                    q.append(inp)

    # f64_combine nodes are float64 too, but do NOT seed the backward pass: only
    # the node itself is float64 (inputs cast up on read), ancestors stay working.
    local = {name for name, node in graph.items()
             if isinstance(node, Node) and getattr(node, "f64_combine", False)}

    return {name: (jnp.float64 if (name in f64 or name in local) else working)
            for name in graph}

# ===== Graph library =====

# ---- Leaf node types ----

@dataclass
class ArgLeaf:
    name: Optional[str] = None

@dataclass
class ConstLeaf:
    value: Any

@dataclass
class FuncLeaf:
    fn: Callable[..., Any]

@dataclass
class GraphLeaf:
    graph: Graph

Leaf = Union[ArgLeaf, ConstLeaf, FuncLeaf, GraphLeaf]

# ---- Internal node type ----

@dataclass
class Node:
    op: Callable[..., Array]           # JAX-friendly op
    inputs: List[str]                  # names of upstream nodes
    description: Optional[str] = None  # optional description of the node
    pin: bool = False                  # stage-2 single precision: keep this node
                                       # (and everything it depends on) in float64
                                       # even when the working dtype is float32.
    f64_combine: bool = False          # Piece 2 'Half A': compute THIS node in
                                       # float64 (its inputs are cast *up* on read)
                                       # WITHOUT pulling its ancestors into float64.
                                       # The opposite of `pin` -- used for the final
                                       # logL scalar combination so the O(1) result
                                       # is not rounded to the float32 ulp of a ~1e6
                                       # term, while the upstream factorization stays
                                       # float32.

# Whole graph: name -> Leaf or Node - TODO: it may need to be its own class
Graph = Dict[str, Union[Leaf, Node]]

@dataclass
class Apply:
    pass

def make_leaf(x, name=None) -> Leaf:
    if x is None:
        return ArgLeaf(name=name)
    elif callable(x):
        return FuncLeaf(fn=x)
    elif isinstance(x, OrderedDict):
        return GraphLeaf(graph=x)
    else:
        return ConstLeaf(value=x)


# args takes None and values; the latter will be replaced into ArgLeafs



def fold_constants(graph, args=[]):
    """
    Collapse any all-constant subgraphs into ConstLeafs.
    Assumes graph is in topological order.

    All constant evaluation runs on CPU to avoid GPU memory pressure
    during model construction. Arrays move to GPU only at JIT runtime.
    """
    new_graph = OrderedDict()
    cache = {}
    args_cache = deque(args)

    cpu_device = jax.devices('cpu')[0]

    if len(args_cache) > sum(isinstance(node, ArgLeaf) for node in graph.values()):
        raise ValueError("More args provided than ArgLeafs in the graph")

    # Count downstream references for each node
    # Count downstream references for each node
    refcounts = {}
    for name, node in graph.items():
        if isinstance(node, Node):
            for inp in node.inputs:
                refcounts[inp] = refcounts.get(inp, 0) + 1

    _needed_at_runtime = set()

    def _maybe_evict(inputs, consumer_was_folded):
        """Decrement refcounts and evict fully-consumed values."""
        for inp in inputs:
            if inp in refcounts:
                refcounts[inp] -= 1
                if not consumer_was_folded:
                    _needed_at_runtime.add(inp)
                if refcounts[inp] == 0:
                    if inp in cache:
                        del cache[inp]
                    if (inp in new_graph
                            and isinstance(new_graph[inp], ConstLeaf)
                            and inp not in _needed_at_runtime):
                        new_graph[inp] = ConstLeaf(value=None)

    for name, node in graph.items():
        if isinstance(node, ArgLeaf):
            if len(args_cache) and (argval := args_cache.popleft()) is not None:
                cache[name] = argval
                new_graph[name] = ConstLeaf(value=argval)
            else:
                new_graph[name] = node
        elif isinstance(node, ConstLeaf):
            cache[name] = node.value
            new_graph[name] = node
        elif isinstance(node, FuncLeaf):
            if not getattr(node.fn, 'params', []):
                with jax.default_device(cpu_device):
                    val = node.fn(params={})
                cache[name] = val
                new_graph[name] = ConstLeaf(val)
            else:
                new_graph[name] = node
        elif isinstance(node, GraphLeaf):
            if not any(isinstance(subnode, ArgLeaf) for subnode in node.graph.values()):
                subgraph = fold_constants(node.graph)
                last = subgraph[next(reversed(subgraph))]

                if isinstance(last, ConstLeaf):
                    cache[name] = last.value
                    new_graph[name] = last
                else:
                    new_graph[name] = GraphLeaf(subgraph)
            else:
                new_graph[name] = node

        elif isinstance(node, Node):
            if node.op is Apply:
                first = new_graph[node.inputs[0]]

                if isinstance(first, GraphLeaf):
                    subargs = [cache[argname] if isinstance(new_graph[argname], ConstLeaf) else None
                            for argname in node.inputs[1:]]
                    subgraph = fold_constants(first.graph, args=subargs)
                    last = subgraph[next(reversed(subgraph))]

                    if isinstance(last, ConstLeaf):
                        cache[name] = last.value
                        new_graph[name] = last
                    else:
                        folded_subgraph = node.inputs[0] + '_' + name
                        new_inputs = [input for input, arg in zip(node.inputs[1:], subargs) if arg is None]

                        if new_inputs:
                            new_graph[folded_subgraph] = GraphLeaf(subgraph)
                            new_graph[name] = replace(node, inputs=[folded_subgraph] + new_inputs)
                        else:
                            new_graph[name] = GraphLeaf(subgraph)
                else:
                    raise NotImplementedError(f"Should we be applying {first} to arguments?")

                was_folded = isinstance(new_graph[name], ConstLeaf)
                _maybe_evict(node.inputs, was_folded)

            elif all(isinstance(new_graph.get(input), ConstLeaf) for input in node.inputs):
                with jax.default_device(cpu_device):
                    val = node.op(*[cache[input] for input in node.inputs])
                cache[name] = val
                new_graph[name] = ConstLeaf(val)
                _maybe_evict(node.inputs, True)

            else:
                new_graph[name] = node
                _maybe_evict(node.inputs, False)
        # elif isinstance(node, Node):
        #     if node.op is Apply:
        #         first = new_graph[node.inputs[0]]

        #         if isinstance(first, GraphLeaf):
        #             subargs = [cache[argname] if isinstance(new_graph[argname], ConstLeaf) else None
        #                     for argname in node.inputs[1:]]
        #             subgraph = fold_constants(first.graph, args=subargs)
        #             last = subgraph[next(reversed(subgraph))]

        #             if isinstance(last, ConstLeaf):
        #                 cache[name] = last.value
        #                 new_graph[name] = last
        #             else:
        #                 folded_subgraph = node.inputs[0] + '_' + name
        #                 new_inputs = [input for input, arg in zip(node.inputs[1:], subargs) if arg is None]

        #                 if new_inputs:
        #                     new_graph[folded_subgraph] = GraphLeaf(subgraph)
        #                     new_graph[name] = Node(op=Apply, inputs=[folded_subgraph] + new_inputs, description=node.description)
        #                 else:
        #                     new_graph[name] = GraphLeaf(subgraph)
        #         else:
        #             raise NotImplementedError(f"Should we be applying {first} to arguments?")

        #     elif all(isinstance(new_graph.get(input), ConstLeaf) for input in node.inputs):
        #         with jax.default_device(cpu_device):
        #             val = node.op(*[cache[input] for input in node.inputs])
        #         cache[name] = val
        #         new_graph[name] = ConstLeaf(val)
        #     else:
        #         new_graph[name] = node

        #     # Evict consumed inputs
        #     _maybe_evict(node.inputs)

        else:
            raise TypeError(f"Unknown node type for {name}: {type(node)}")

    new_graph = prune_graph(new_graph)

    return new_graph

def build_callable_from_graph(graph: Graph, working=None):
    """Materialize `graph` as a callable.

    `working` is the float dtype of every non-pinned node (see `_dtype_map`);
    default `utils.working_dtype()`. Boundary modules that bake constants once
    at construction time (e.g. `transport`) pass `working=jnp.float64` so that
    a float32 sampling configuration does not degrade the baked product.
    """
    output_name = next(reversed(graph.keys()))
    working = utils.working_dtype() if working is None else working

    # Decide each node's float dtype once at materialization (func() is called
    # once, at the likelihood boundary). float64 default / no pins -> every node
    # is float64, so the per-edge cast below is the identity.
    # A pin's backward pass stops at a GraphLeaf: the leaf is marked float64 in
    # *this* map, but its body is a separate graph. Materialize that body again
    # in float64 and use it for float64 readers, so a sampled white-noise solve
    # or GP inverse that feeds a pin is built in float64 rather than forwarded
    # from the working dtype. Float32 readers of the same leaf keep the working
    # variant (Nsolve(F) must not follow Nsolve(y) into float64).
    dtype_map = _dtype_map(graph, working)

    arg_leaves: List[str] = []
    const_values: Dict[str, Array] = {}
    func_leaves: Dict[str, Callable[[Any], Array]] = {}
    graph_leaves: Dict[str, Callable[[Any], Array]] = {}
    graph_leaves_f64: Dict[str, Callable[[Any], Array]] = {}
    nodes: OrderedDict[str, Node] = OrderedDict()

    for name, node in graph.items():
        if isinstance(node, ArgLeaf):
            arg_leaves.append(name)
        elif isinstance(node, ConstLeaf):
            const_values[name] = node.value
        elif isinstance(node, FuncLeaf):
            func_leaves[name] = node.fn
        elif isinstance(node, GraphLeaf):
            graph_leaves[name] = build_callable_from_graph(node.graph, working=working)
            if dtype_map[name] == jnp.float64 and working != jnp.float64:
                graph_leaves_f64[name] = build_callable_from_graph(node.graph, working=jnp.float64)
        elif isinstance(node, Node):
            nodes[name] = node
        else:
            raise TypeError(f"Unknown node type for {name}")

    def f(*args, params={}) -> Array:
        env: Dict[str, Array] = {}

        # Leaves enter raw; precision is applied per-edge when each value is read
        # by a consuming node (see the cast in the node loop below).

        # Bind positionally. ArgLeafs are never pruned, so this list is the
        # graph's original argument order; zip would silently shift it if an
        # unused argument had been dropped, or drop a surplus value.
        if len(args) != len(arg_leaves):
            names = ", ".join(arg_leaves)
            raise ValueError(
                f"Expected {len(arg_leaves)} positional arguments ({names}), got {len(args)}"
            )
        for arg, val in zip(arg_leaves, args):
            env[arg] = val

        # Fill constants
        for name, val in const_values.items():
            env[name] = val

        # Evaluate functions
        for name, fn in func_leaves.items():
            env[name] = fn(params=params)

        for name, fn in graph_leaves.items():
            if not fn.args:
                # A shared arg-less value (Pinv, a fully folded solve) has one
                # slot. Float64 wins when any reader is float64: float32 readers
                # cast down on read, the reverse would bake in float32 rounding.
                src = graph_leaves_f64.get(name, fn)
                env[name] = src(params=params)

        # Evaluate internal nodes in (given) topological order. Each input is
        # converted to the reading node's dtype as it is read (cast-on-read).
        for name, node in nodes.items():
            target = dtype_map[name]
            if node.op is Apply:
                first = node.inputs[0]

                if isinstance(graph[first], GraphLeaf):
                    args = [_cast_to(env[input], target) for input in node.inputs[1:]]
                    # f64_combine marks only the Apply, not the leaf, so a combine
                    # still calls the working variant and casts the result up.
                    if target == jnp.float64 and first in graph_leaves_f64:
                        leaf_fn = graph_leaves_f64[first]
                    else:
                        leaf_fn = graph_leaves[first]
                    env[name] = _cast_to(leaf_fn(*args, params=params), target)
                else:
                    raise NotImplementedError(f"Should we apply {first}?")
            else:
                args = [_cast_to(env[input], target) for input in node.inputs]
                env[name] = node.op(*args)

        return env[output_name]

    f.args = arg_leaves
    f.params = sorted(set(sum([getattr(fn, 'params', [])
                               for fdict in [func_leaves, graph_leaves]
                               for fn in fdict.values()], [])))

    if keepgraph:
        f.graph = graph
        f.graph.subgraphs = [graph[subgraphname].graph for subgraphname in graph_leaves]

    return f


def prune_graph(graph: Graph,
                output: str = None) -> Graph:
    """
    Given a (possibly folded) graph and possibly an output node name,
    return a new graph containing only the nodes needed to compute
    the output.

    - Keeps all required ConstLeaf / FuncLeaf / Node entries.
    - Keeps every ArgLeaf, used or not. Dropping an unused argument would
      shift the positions of the ones that remain: callers and Apply both
      bind positionally, in declaration order.
    - Preserves original order, then moves a non-argument output to the end
      so a later ArgLeaf cannot become the result.
    """
    output_name = next(reversed(graph.keys())) if output is None else output

    required = set([output_name])
    q = deque([output_name])

    while q:
        name = q.popleft()
        node = graph[name]

        # Only Nodes have inputs that we need to traverse
        if isinstance(node, Node):
            for inp in node.inputs:
                if inp not in required:
                    required.add(inp)
                    q.append(inp)

    # Rebuild an OrderedDict with only required nodes,
    # preserving original order. Unused ArgLeafs stay so positional
    # arguments do not shift; they are leaves and add no runtime work.
    pruned = OrderedDict(
        (name, node)
        for name, node in graph.items()
        if name in required or isinstance(node, ArgLeaf)
    )

    # An ArgLeaf ordered after the selected output would otherwise become
    # the last key, and the callable returns that key. Moving the output
    # leaves the relative order of the ArgLeafs unchanged.
    if (
        output_name in pruned
        and not isinstance(pruned[output_name], ArgLeaf)
        and next(reversed(pruned)) != output_name
    ):
        pruned[output_name] = pruned.pop(output_name)

    return pruned


def graph_params(graph: Graph) -> List[str]:
    """Sorted parameter names that `graph` depends on: the union of `.params`
    over its FuncLeafs, recursing into GraphLeafs and into graphs attached to
    a leaf callable as `.graph`. Pure inspection: nothing is folded or evaluated.
    """
    params, seen = set(), set()

    def visit(g):
        if id(g) in seen:
            return
        seen.add(id(g))
        for node in g.values():
            if isinstance(node, FuncLeaf):
                params.update(getattr(node.fn, 'params', []))
                if isinstance(getattr(node.fn, 'graph', None), dict):
                    visit(node.fn.graph)
            elif isinstance(node, GraphLeaf):
                visit(node.graph)

    visit(graph)
    return sorted(params)


def visualize_graph(graph: Graph, fold=False, format='svg', rankdir='TB',
                    working=None):
    """
    Visualize a computational graph using Graphviz.

    Args:
        graph: The computational graph to visualize
        fold: If True, apply constant folding and pruning
        format: Output format ('svg', 'png', 'pdf', etc.)
        rankdir: Graph direction ('TB' top-to-bottom, 'LR' left-to-right)
        working: working dtype to preview the single-precision pass with
            (default: utils.working_dtype()). Pass jnp.float32 to see the f64
            pins and the f64 cone they pull back, regardless of the active
            config. With a float64 working dtype every node is float64 (the
            precision pass is inert) so only the pin markers carry information.

    Node colouring reflects the dtype the per-edge cast assigns each node:
    float64 = light red, float32 = light green. Pinned nodes get a bold red
    border and an "f64 PIN" tag.

    Returns:
        graphviz.Digraph object (displays automatically in Jupyter)
    """
    try:
        import graphviz
    except ImportError:
        raise ImportError("Please install graphviz: pip install graphviz")

    if fold:
        graph = fold_constants(graph)

    working = utils.working_dtype() if working is None else working
    dtypes = _dtype_map(graph, working)

    dot = graphviz.Digraph(comment='Computational Graph', format=format)
    dot.attr(rankdir=rankdir)
    dot.attr('node', shape='box', style='rounded,filled', fontname='monospace')

    subgraphs = {}
    for name, node in graph.items():
        if isinstance(node, ArgLeaf):
            label = f"{name}: arg"
            dot.node(name, label, fillcolor='lightblue')
        elif isinstance(node, ConstLeaf):
            value_str, _ = _print_array_summary(node.value)
            label = f"{name}: const\\n{value_str}"
            dot.node(name, label, fillcolor='lightgreen')
        elif isinstance(node, FuncLeaf):
            fn_name = getattr(node.fn, '__name__', str(node.fn))
            label = f"{name}: func\\n{fn_name}"
            dot.node(name, label, fillcolor='lightyellow')
        elif isinstance(node, GraphLeaf):
            num_nodes = len(node.graph)
            label = f"{name}: subgraph\\n({num_nodes} nodes)"
            dot.node(name, label, fillcolor='lavender', shape='box3d')
            subgraphs[name] = node.graph
        elif isinstance(node, Node):
            op_name = node.description if node.description else getattr(node.op, '__name__', 'λ')
            dt = dtypes.get(name)
            dt_name = getattr(dt, '__name__', str(dt))
            is_f64 = dt is jnp.float64
            fill = '#ffd6d6' if is_f64 else '#d6ffd6'      # red=f64, green=f32
            label = f"{name}\\n{op_name}\\n[{dt_name}]"
            if getattr(node, 'pin', False):
                label = f"{name}\\n{op_name}\\n[{dt_name}] f64 PIN"
                dot.node(name, label, fillcolor=fill, color='red', penwidth='3')
            else:
                dot.node(name, label, fillcolor=fill)

    # Add edges
    for name, node in graph.items():
        if isinstance(node, Node):
            for inp in node.inputs:
                dot.edge(inp, name)

    return dot


# helper for print_graph
def _print_array_summary(arr: Any) -> tuple[str, int]:
    if isinstance(arr, (np.ndarray, jnp.ndarray)):
        return (f"array{arr.shape}", arr.size)
    elif isinstance(arr, tuple):
        items = [_print_array_summary(a) for a in arr]
        return (', '.join([item[0] for item in items]), sum([item[1] for item in items]))
    else:
        return (f"{arr}", 0)


def print_graph(graph: Graph, fold=False, name=None, working=None) -> None:
    """
    Pretty-print a computational graph, applying constant folding and pruning if simplify=True

    Node lines are annotated with the dtype the single-precision pass assigns
    them ([float32]/[float64]) and a "PIN" tag on pinned (f64) nodes. Pass
    working=jnp.float32 to preview the single-precision regime; default is
    utils.working_dtype().
    """
    if fold:
        graph = fold_constants(graph)

    working = utils.working_dtype() if working is None else working
    dtypes = _dtype_map(graph, working)

    print(f"## {'graph' if name is None else name}")

    subgraphs, size = {}, 0
    for name, node in graph.items():
        if isinstance(node, ArgLeaf):
            print(f"{name}: arg")
        elif isinstance(node, ConstLeaf):
            const = _print_array_summary(node.value)
            print(f"{name}: const = {const[0]}")
            size = size + const[1]
        elif isinstance(node, FuncLeaf):
            if hasattr(node.fn, 'graph'):
                uname = f"{name}[{np.random.randint(65536):04x}]"
                subgraphs[uname] = node.fn.graph
                print(f"{name}: func = subgraph {uname}")
            else:
                print(f"{name}: func = {node.fn}")
        elif isinstance(node, GraphLeaf):
            uname = f"{name}[{np.random.randint(65536):04x}]"
            subgraphs[uname] = node.graph
            print(f"{name}: graph = subgraph {uname}")
        elif isinstance(node, Node):
            dt = dtypes.get(name)
            dt_name = getattr(dt, '__name__', str(dt))
            tag = f" [{dt_name}]" + (" PIN" if getattr(node, 'pin', False) else "")
            print(f"{name}: node({', '.join(node.inputs)}) = "
                  f"{node.description if node.description else node.op}{tag}")
        else:
            print(f"{name}: unknown node type {type(node)}")

    print(f"# total array constants: {size} elements")

    for name, subgraph in subgraphs.items():
        print('', end='\n')
        size = size + print_graph(subgraph, name=f"subgraph {name}", working=working)

    return size


def sample_graph(graph: Graph, *args, display=False) -> Graph:
    """
    Make a function from a graph, draw parameters from the prior, and evaluate it.
    """
    f = func(graph, jit=False)

    ret = f(*args, params=prior.sample_uniform(f.params))

    if display:
        print(_print_array_summary(ret)[0])
    else:
        return ret


def func(graph: Graph,
         output: str = None,
         working=None) -> Callable[[Any], Array]:
    """
    Given a computational graph, produce a JAX-jittable function
    that computes the graph output. This first folds constant subgraphs,
    then prunes the graph, then builds the callable.

    `working` overrides the float dtype of the materialized nodes (default:
    `utils.working_dtype()`); see `build_callable_from_graph`.
    """
    if output is not None:
        graph = prune_graph(graph, output)

    # First access of a cached logL may happen under jax.jit. Folding there
    # would store tracers in the closure and break every later call.
    with jax.ensure_compile_time_eval():
        graph = fold_constants(graph)

    return build_callable_from_graph(graph, working=working)


# ===== Matrix operations =====


def matrix_inv(amat, params={}):
    if amat.ndim == 1:
        return jnp.diag(1.0 / amat), jnp.sum(jnp.log(jnp.abs(amat)))
    elif amat.ndim == 2:
        if amat.shape[0] == amat.shape[1]:
            # An LU inverse of an ill-conditioned SPD prior (a time-domain
            # kernel whose length scale is several times the node spacing)
            # is not positive definite to working precision. The Woodbury
            # Cholesky of Phi^-1 + F^T N^-1 F then returns NaN or a silently
            # wrong log-determinant. Factor through Cholesky, as
            # matrix.NoiseMatrix2D_var.make_inv does.
            cf, logdet = cholesky_factor(amat)
            eye = jnp.eye(amat.shape[0], dtype=amat.dtype)
            return cholesky_solve(cf, eye), logdet
        else:
            return jnp.eye(amat.shape[1]) * (1.0 / amat)[:, None, :], jnp.sum(jnp.log(jnp.abs(amat)), axis=1)
    elif amat.ndim == 3:
        # Batched dense prior, one (k, k) block per pulsar: (npsr, k, k).
        if amat.shape[-2] != amat.shape[-1]:
            raise ValueError(
                "matrix_inv: ndim-3 array must be square on the last two axes, "
                f"got shape {tuple(amat.shape)}"
            )
        return jnp.linalg.inv(amat), jnp.linalg.slogdet(amat)[1]
    raise ValueError(
        f"matrix_inv: unsupported ndim {amat.ndim} (shape {tuple(amat.shape)})"
    )
matrix_inv.args, matrix_inv.params = ['amat'], []


def matrix_solve(amat, b, params={}):
    if amat.ndim == 1:
        if b.ndim == 1:
            return b / amat, jnp.sum(jnp.log(jnp.abs(amat)))
        else:
            return b / amat[:, None], jnp.sum(jnp.log(jnp.abs(amat)))
    else:
        # could do cholesky generically
        return jnp.linalg.solve(amat, b), jnp.linalg.slogdet(amat)[1]
matrix_solve.args, matrix_solve.params = ['amat', 'b'], []


def cholesky_solver(amat, params={}):
    cf = jsp.linalg.cho_factor(amat)

    def solver(b, params={}):
        return jsp.linalg.cho_solve(cf, b)
    solver.args, solver.params = ['b'], []

    if cf[0].ndim == 2:
        logdet = 2.0 * jnp.sum(jnp.log(jnp.abs(jnp.diag(cf[0]))))
    else:
        i1, i2 = jnp.diag_indices(cf[0].shape[1], ndim=2)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.abs(cf[0][:,i1,i2])), axis=1)

    return solver, logdet
cholesky_solver.args, cholesky_solver.params = ['amat'], []


# do it separately if we want the factor

def cholesky_factor(amat, params={}):
    cf = jsp.linalg.cho_factor(amat, lower=True)

    if cf[0].ndim == 2:
        logdet = 2.0 * jnp.sum(jnp.log(jnp.abs(jnp.diag(cf[0]))))
    else:
        i1, i2 = jnp.diag_indices(cf[0].shape[1], ndim=2)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.abs(cf[0][:,i1,i2])), axis=1)

    return cf, logdet
cholesky_factor.args, cholesky_factor.params = ['amat'], []

def cholesky_solve(cf, b, params={}):
    return jsp.linalg.cho_solve(cf, b)
cholesky_solve.args, cholesky_solve.params = ['cf', 'b'], []


# ===== Symbolic graph builder =====

@dataclass
class Sym:
    name: str
    builder: "GraphBuilder"

    # Transpose
    @property
    def T(self) -> "Sym":
        return self.builder.node(lambda x: x.T, [self], description=f"{self.name}.T")

    # Matrix multiply
    def __matmul__(self, other: "Sym") -> "Sym":
        return self.builder.node(lambda a, b: a @ b, [self, other], description=f"{self.name} @ {other.name}")

    # array multiply
    def __mul__(self, other: "Sym") -> "Sym":
        return self.builder.node(lambda a, b: a * b, [self, other], description=f"{self.name} * {other.name}")

    # Addition
    def __add__(self, other: "Sym") -> "Sym":
        return self.builder.node(lambda a, b: a + b, [self, other], description=f"{self.name} + {other.name}")

    def __sub__(self, other: "Sym") -> "Sym":
        return self.builder.node(lambda a, b: a - b, [self, other], description=f"{self.name} - {other.name}")

    def __radd__(self, other: "Sym") -> "Sym":
        if isinstance(other, (int, float, Array)):
            return self.builder.node(lambda a: other + a, [self], description=f"{other} + {self.name}")
        else:
            return self.__add__(other)

    def __rmul__(self, other: "Sym") -> "Sym":
        if isinstance(other, (int, float, Array)):
            return self.builder.node(lambda a: other * a, [self], description=f"{other} * {self.name}")
        else:
            return self.builder.node(lambda a, b: a * b, [self, other], description=f"{self.name} * {other.name}")

    def solve(self, other: "Sym") -> "Sym":
        return self.builder.node(lambda N, Y: matrix_solve(N, Y), [self, other], description=f"solve({self.name}, {other.name})")

    def inv(self) -> "Sym":
        return self.builder.node(lambda x: matrix_inv(x), [self], description=f"inv({self.name})")

    def dot(self, other: "Sym") -> "Sym":
        return self.builder.node(lambda x, y: x.T @ y, [self, other], description=f"{self.name}.T @ {other.name}")

    def sum(self) -> "Sym":
        return self.builder.node(lambda x: jnp.sum(x), [self], description=f"sum({self.name})")

    # Function or graph application
    def __call__(self, *args: "Sym") -> "Sym":
        return self.builder.node(Apply, [self, *args], description=f"{self.name}({', '.join(arg.name for arg in args)})")

    def pair(self, other: "Sym") -> "Sym":
        return self.builder.node(lambda x, y: (x, y), [self, other], description=f"pair({self.name}, {other.name})")

    # this may lead to problems if we return a list; split may be better
    def split(self) -> tuple["Sym", "Sym"]:
        return (self.builder.node(lambda x: x[0], [self], description=f"{self.name}[0]"),
                self.builder.node(lambda x: x[1], [self], description=f"{self.name}[1]"))

    def __getitem__(self, idx: Union[int, slice]) -> "Sym":
        return self.builder.node(lambda x: x[idx], [self], description=f"{self.name}[{idx}]")

    # deprecate? this may lead to problems if we return a list; split may be better
    def __iter__(self) -> "Iterable[Sym]":
        yield self[0]
        yield self[1]


class GraphBuilder:
    def __init__(self):
        self.graph: Graph = OrderedDict()
        self._counter: int = 0

    def _fresh_name(self, prefix: str = "v") -> str:
        name = f"{prefix}{self._counter}"
        self._counter += 1
        return name

    # --- Leaves ---

    def leaf(self, value_or_fn, name: Optional[str] = None) -> Sym:
        """Create a leaf node for a constant or a fn(runtime)->array."""
        if name is None:
            name = self._fresh_name("leaf")

        if isinstance(value_or_fn, (list, tuple)):
            return [self.leaf(v, f"{name}_{i}") for i, v in enumerate(value_or_fn)]

        self.graph[name] = make_leaf(value_or_fn, name)

        return Sym(name=name, builder=self)

    # --- Generic node creation ---

    def node(self, op: Callable[..., Any], inputs: List[Sym],
             name: Optional[str] = None, description: Optional[str] = None) -> Sym:
        if name is None:
            name = self._fresh_name("n")
        input_names = [s.name for s in inputs]
        self.graph[name] = Node(op=op, inputs=input_names, description=description)
        return Sym(name=name, builder=self)

    def pin_f64(self, symbol: Sym) -> Sym:
        """Mark a node to be computed in float64 even under a float32 working
        dtype (stage-2 single precision). Everything the node depends on is
        pulled into float64 too, so the pinned value is built entirely in
        float64; the result is converted to a consumer's dtype on read. This is
        graph intent set where the kernel math is written -- not a func()/
        materialization call -- so the house rule (methods return graphs) holds.
        Returns the symbol so it can be used inline.
        """
        node = self.graph[symbol.name]
        if not isinstance(node, Node):
            raise TypeError(f"can only pin a Node, not {type(node).__name__} ({symbol.name})")
        node.pin = True
        return symbol

    def combine_f64(self, symbol: Sym) -> Sym:
        """Mark a node to be *computed* in float64 -- its inputs are cast up to
        float64 as they are read -- WITHOUT pulling its ancestors into float64.
        The opposite of `pin_f64`: a pin makes a value born f64 (propagating f64
        back through everything it depends on); `combine_f64` keeps the upstream
        graph in the working dtype and only does THIS node's arithmetic in float64.

        This is Piece 2 'Half A': the final logL scalar combination. The big terms
        (ytNmy ~1e6, FtNmy.mu ~1e6, the logdets) are subtracted in float64 so the
        O(1) result is not rounded to the float32 ulp (~0.06 at 1e6) of those terms,
        while the expensive factorization upstream stays float32. It does NOT make
        FtNmy.mu itself accurate (mu is born from the float32 Cholesky) -- that is
        Piece 2 'Half B' / reference+delta.
        """
        node = self.graph[symbol.name]
        if not isinstance(node, Node):
            raise TypeError(f"can only combine_f64 a Node, not {type(node).__name__} ({symbol.name})")
        node.f64_combine = True
        return symbol

    def combine_logp_f64(self, ytNmy: Sym, quad: Sym, logdets: List[Sym],
                         name: Optional[str] = None) -> Sym:
        """Final marginal-likelihood combination, computed in float64 (`combine_f64`):

            logp = -0.5 * (ytNmy - quad) - 0.5 * sum(logdets)

        `quad` = FtNmy^T mu (float32; mu from the float32 Cholesky) and any float32
        logdet terms are cast up on read; pinned float64 terms (ytNmy, lN, lP) are
        read in without loss. Protects the final subtraction, not the building of mu.
        """
        def op(yt, q, *lds):
            s = lds[0]
            for x in lds[1:]:
                s = s + x
            return -0.5 * (yt - q) - 0.5 * s
        node = self.node(op, [ytNmy, quad] + list(logdets), name=name,
                         description='logp = -0.5(ytNmy - FtNmy.mu) - 0.5 sum(logdets) [f64 combine]')
        return self.combine_f64(node)

    def named(self, symbol: Sym, name: str) -> Sym:
        self.graph[name] = self.graph[symbol.name]
        del self.graph[symbol.name]
        symbol.name = name

        return symbol

    # --- Domain-specific ops ---

    def dot(self, A: Sym, B: Sym, name: Optional[str] = None) -> Sym:
        return self.node(lambda X, Y: X.T @ Y, [A, B], name=name, description=f"{A.name}.T @ {B.name}") # was jnp.sum(X * Y)

    def solve(self, A: Sym, B: Sym, name: Optional[str] = None) -> Sym:
        return self.node(lambda N, Y: matrix_solve(N, Y), [A, B], name=name, description=f"solve({N.name}, {Y.name})")

    def cho_factor(self, A: Sym, name: Optional[str] = None) -> Sym:
        return self.node(lambda amat: cholesky_factor(amat), [A], name=name, description=f'cho_factor({A.name})')

    def cho_solve(self, A: Sym, B: Sym, name: Optional[str] = None) -> Sym:
        return self.node(lambda cf, b: cholesky_solve(cf, b), [A, B], name=name, description=f'cho_solve({A.name}, {B.name})')

    def inv(self, A: Sym, name: Optional[str] = None) -> Sym:
        return self.node(lambda X: jnp.linalg.inv(X), [A], name=name, description=f'inv({A.name})')


    def array(self, args: List[Sym], name: Optional[str] = None) -> Sym:
        return self.node(lambda *vecs: jnp.array(vecs), args, name=name)

    def hstack(self, args: List[Sym], name: Optional[str] = None) -> Sym:
        return self.node(lambda *vecs: jnp.hstack(vecs), args, name=name)

    def block_diag(self, args: List[Sym], name: Optional[str] = None) -> Sym:
        return self.node(lambda *mats: jsp.linalg.block_diag(*mats), args, name=name)


    def sum(self, A: Sym, name: Optional[str] = None) -> Sym:
        return self.node(lambda x: jnp.sum(x), [A], name=name, description=f'sum({A.name})')

    def size(self, A: Sym, name: Optional[str] = None) -> Sym:
        """Return the number of elements of A, like np.size.

        The count is a Python int, so JAX treats it as a constant.
        """
        return self.node(lambda x: x.size, [A], name=name, description=f'size({A.name})')

    def sum_all(self, args: List[Sym], name: Optional[str] = None) -> Sym:
        return self.node(lambda *fts: sum(fts), args, name=name, description=f'sum({",".join(arg.name for arg in args)})')

    def apply(self, A: Sym, *args: Sym, name: Optional[str] = None) -> Sym:
        return self.node(Apply, [A, *args], name=name, description=f'{A.name}({", ".join(arg.name for arg in args)})')

    def pair(self, A: Sym, B: Sym, name: Optional[str] = None) -> Sym:
        return self.node(lambda x, y: (x, y), [A, B], name=name, description=f'pair({A.name}, {B.name})')

    def ntuple(self, args: List[Sym], name: Optional[str] = None) -> Sym:
        return self.node(lambda *xs: tuple(xs), args, name=name, description=f'tuple({", ".join(arg.name for arg in args)})')

    def split(self, AB: Sym, name1: Optional[str] = None, name2: Optional[str] = None) -> tuple[Sym, Sym]:
        return self.node(lambda x: x[0], [AB], name=name1), self.node(lambda x: x[1], [AB], name=name2)

    def stacksolve(self, Nsolve: Sym, y: Sym, F: Sym, name: Optional[str] = None) -> Sym:
        "Combine Nsolve(y) and Nsolve(F) calls, stacking y and F"

        def _stacksolve(solver, y_in, F_in, params={}):
            yF = jnp.hstack([y_in[:, None] if y_in.ndim == 1 else y_in, F_in])

            NmyF, lN = solver(yF, params=params)

            if y_in.ndim == 1:
                Nmy, NmF = NmyF[:, 0], NmyF[:, 1:]
            else:
                Nmy, NmF = NmyF[:, :y_in.shape[1]], NmyF[:, y_in.shape[1]:]

            return ((Nmy, NmF), lN)

        return self.node(_stacksolve, [Nsolve, y, F], name=name, description=f"{Nsolve.name}({y.name}, {F.name})")

    def eval(self, expr: str, args: List[Sym], name: Optional[str] = None) -> Sym:
        raise NotImplementedError("Not ready for prime time...")

        vars = {node.id: None for node in ast.walk(ast.parse(expr, mode='eval')) if isinstance(node, ast.Name)}
        syms = {name: arg.name for name, arg in zip(vars, args)}

        return self.node(eval(f'lambda {", ".join(vars)}: {expr}'), args, description=f'{expr}')


def graph(factory):
    # skip the first arg (the builder)
    argnames = inspect.getfullargspec(factory).args[1:]

    @functools.wraps(factory)
    def makegraph(*args):
        b = GraphBuilder()
        factory(b, *[b.leaf(arg, name) for arg, name in zip(args, argnames)])
        return b.graph

    sig = inspect.signature(factory)
    params = list(sig.parameters.values())[1:]  # Skip first parameter (graph/g/b)
    makegraph.__signature__ = sig.replace(parameters=params)

    return makegraph
