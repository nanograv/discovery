# Metamatrix: developer guide

This page is for **contributors** extending or maintaining the graph kernel
path. For day-to-day model building see the [Metamatrix user guide](metamatrix).

---

## 1. Goals and current state

**Long-term goal.** One kernel implementation: the graph path in
`metamatrix.py` (DSL) + `metamath.py` (kernel/GP classes). The legacy
`matrix.py` / `likelihood.py` stack is a numerical **oracle** during
transition, not a second product line.

**Current state.**

- Default: `discovery.config()` → `"matrix"`. Metamath is opt-in
  (`ds.config(kernels="metamath")` before constructing models).
- Production code builds kernels through the `_kernels` factory;
  `signals.py`, `measurement_noise.py` and `deterministic.py` do not hard-code
  matrix classes.
- `likelihood_metamath.py` composes metamath kernels directly and does not
  import `matrix`.
- `tests/metamatrix/` checks matrix ↔ metamath numerical agreement on the
  topologies the recipes and example notebooks use.
- **Not yet done:** delete `matrix.py` / legacy `likelihood.py`, collapse the
  factory to metamath-only, replace route-vs-route parity with goldens. See
  section 11.

Motivation in one sentence: `matrix.py` enumerates const/var combinations of
$N$, $F$, $P$ as sibling classes (~4–6 copies of each method); the graph path
writes the math once and lets **constant folding** specialise.

---

## 2. Module map

| Module | Role |
|---|---|
| `src/discovery/metamatrix.py` | Graph DSL: leaves, nodes, `@graph`, `fold_constants`, `prune_graph`, `func()`. |
| `src/discovery/metamath.py` | Kernel/GP classes built on the DSL. Methods return **graphs** (not closures). |
| `src/discovery/utils.py` | Path-neutral substrate: numerical `config(backend=…)`, `jnp`/`jsp`/factor aliases, markers (`Kernel`, `GP`, `ConstantGP`, `VariableGP`, `GlobalVariableGP`, `ExtSignal`), Sherman–Morrison index helpers, `make_uind`. |
| `src/discovery/_kernels.py` | Constructor factory. `set_mode("matrix"\|"metamath")` selects classes. Canonical metamath map: `_METAMATH`. |
| `src/discovery/_kernel_switch.py` | **Tests only:** temporarily patch `matrix.*` names to metamath classes so the legacy likelihood can run on new kernels. Shares the map with `_kernels` so they cannot drift. |
| `src/discovery/measurement_noise.py` | Collapsed `makenoise_measurement{,_simple}` (array vs callable chooses fixed vs variable without `_novar`/`_var` classes). Re-exported from `signals`. |
| `src/discovery/signals.py` / `deterministic.py` | Model builders; kernels via factory + utils markers. |
| `src/discovery/likelihood.py` | Legacy likelihoods on `matrix.py` (oracle). |
| `src/discovery/likelihood_metamath.py` | Graph-native `PulsarLikelihood` / `GlobalLikelihood` / `ArrayLikelihood`. |
| `src/discovery/structured.py` | Separable Fourier prior for global GPs (`SeparableFourierPrior`, `diagonal_fourier_covariance`). |
| `src/discovery/summary.py` | Model tables and kernel trees, shared by both likelihood families through `SummaryMixin`. |
| `src/discovery/recipes/` | Importable model zoo shared by tests and the cookbook. |
| `tests/metamatrix/` | Parity suite. |
| `tests/single_precision/` | float32 / reference+delta / projection tests. |

Top-level switch (`discovery.config(kernels=...)` in `src/discovery/__init__.py`):

1. Sets the `_kernels` mode.
2. Rebinds `discovery.PulsarLikelihood` / `GlobalLikelihood` / `ArrayLikelihood`
   to the chosen module.

At import nothing is switched: the star-import from `likelihood` binds the
matrix classes, and both `discovery._KERNELS` and `_kernels._mode` start as
`"matrix"`.

---

## 3. Graph DSL (`metamatrix.py`)

### 3.1 Leaves and nodes

- **`ArgLeaf(name)`** — runtime argument (e.g. residual each call).
- **`ConstLeaf(value)`** — fixed array, baked into the graph.
- **`FuncLeaf(fn)`** — `params → array`, carries `fn.params`.
- **`GraphLeaf(graph)`** — nested graph applied as a unit.
- **`Node(op, inputs, description)`** — JAX-friendly op on upstream names.

### 3.2 Building graphs

```python
import discovery.metamatrix as mm

@mm.graph
def woodbury(g, y, Nsolve, F, Pinv):
    Nmy, lN = Nsolve(y)
    NmF, _ = Nsolve(F)
    FtNmy = g.dot(NmF, y)       # F^T N^{-1} y
    FtNmF = g.dot(F, NmF)
    Pm, lP = Pinv
    cf, lS = g.cho_factor(Pm + FtNmF)
    # ...
    # Last created node is the default graph output.
```

`Sym` overloads (`@`, `*`, `+`, `-`, `.T`, `.dot`, …) so math reads naturally.
**No** `if callable(F)` branches for const vs var.

### 3.3 Materialisation

```python
f = mm.func(graph)           # jittable f(*args, params={})
# f.params collected from FuncLeaf / GraphLeaf
```

`fold_constants` evaluates every node whose inputs are all constant.
`prune_graph` drops nodes unused by the requested output.

**Rule:** call `mm.func` **once**, at the outer boundary (the cached
properties of `likelihood_metamath.py`, via `ffunc`). Kernel methods in
`metamath.py` return graphs and embed subgraphs as leaves.

### 3.4 Precision helpers

Reuse existing patterns from `woodbury` / fused HD paths:

- `GraphBuilder.pin_f64`, `combine_f64`, `combine_logp_f64` for float32 work
  with float64 scalar assembly.
- Do not invent new precision conventions without tests under
  `tests/single_precision/`.

### 3.5 Inspection

`mm.print_graph(graph)` and `mm.visualize_graph(graph)` aid debugging of
fold/prune behaviour. With `mm.keepgraph = True`, callables built by `mm.func`
carry the materialised graph as `.graph`.

---

## 4. House rules for `metamath.py`

We build **graphs**, not closure factories.

1. **Do not** call `mm.func(...)` inside a kernel method to evaluate a subgraph
   at construction and capture it in a closure — that defeats cross-graph folding.
2. **Do not** write `mm.func(subgraph)(args, params={})` to “materialize early.”
   If it is constant, folding bakes it; if not, it stays live.
3. **Do not** branch on `callable(x)` / `isinstance` / `hasattr` to pick constant
   vs variable paths. Express the math once; folding specialises.
4. **`make_sample` is the documented exception** — PRNG key threading does not
   compose cleanly through the DSL, so it returns a plain callable.
5. Porting from `matrix.py`: identify the math, re-express it with
   `GraphBuilder`; discard bookkeeping that only existed to manage const/var.

### Right vs wrong port

```python
# WRONG — freezes the matrix.py assumption "N and F must be constant"
NmFs = [N.solve_2d(F) for N, F in zip(self.Ns, self.Fs)]
def kernelproduct(params): ...
return kernelproduct

# RIGHT — one symbolic path
@mm.graph
def vectorgpcomponent(g, ys, Nsolves, Fs, prior, ...):
    NmFs = [Nsolve(F) for Nsolve, F in zip(Nsolves, Fs)]
    ...
```

The rationale is in the [architecture design note](design/metamatrix/architecture).

---

## 5. Method contracts

Where matrix returned callables, metamath returns graphs (unless noted).

| Method | Returns | Notes |
|---|---|---|
| `NoiseMatrix.make_solve` | graph | $y \mapsto (N^{-1}y, \log\det N)$ |
| `NoiseMatrix.make_inv` | graph | $\mapsto (N^{-1}, \log\det)$ |
| `WoodburyKernel.make_kernelproduct(y)` | graph | scalar log density |
| `WoodburyKernel.make_kernelsolve(y, T)` | callable wrapping graph | matrix-era call sites |
| `WoodburyKernel.make_conditional(y)` | graph | |
| `VectorWoodburyKernel.make_kernelproduct(ys)` | graph | multi-pulsar |
| `VectorWoodburyKernel.make_kernelproduct_gpcomponent(ys, ...)` | graph | `ArrayLikelihood.clogL`, cross form |
| `VectorWoodburyKernel.make_residualproduct(ys, ...)` | graph | `ArrayLikelihood.clogL`, residual form |
| `make_sample` | plain callable | PRNG exception |

Sub-objects (`N.make_solve`, `P.make_inv`, ExtSignal coeff maps, reparams, means)
enter as leaves so one `fold_constants` pass sees the full tree.

---

## 6. Old → new class mapping

Graph folding dissolves const/var and most 1D/2D/vector splits:

| `matrix.py` | metamath / signals | Note |
|---|---|---|
| `WoodburyKernel_{novar,varP,varN,varNP,varFP}` | `metamath.WoodburyKernel` | folding |
| `VectorWoodburyKernel_varP` | `VectorWoodburyKernel` | includes `make_conditional` |
| (ad hoc) | `GlobalWoodburyKernel` | first-class HD kernel |
| `NoiseMatrix1D_{novar,var}` | `NoiseMatrix1D` | array or callable |
| `NoiseMatrix2D_{novar,var}` | `NoiseMatrix2D` | |
| `NoiseMatrixSM_{novar,var}` | `NoiseMatrixSM` | indexed SM |
| `VectorNoiseMatrix{1D,12D}_var` | `NoiseMatrix1D/12D` | vector distinction dissolved |
| `CompoundGP`, `VectorCompoundGP` | `CompoundGP` | mixed-Φ marginal path supported |
| `matrix.CompoundGlobalGP` | `signals.CompoundGlobalGP` | backend-agnostic |
| `CompoundDelay` | `CompoundDelay` | same contract |

Canonical name→class map: `_kernels._METAMATH`. Names not in the map fall
through to `matrix.*`, and matrix mode reads `matrix.*` at call time so the
test monkeypatch still works.

---

## 7. Likelihood assembly (`likelihood_metamath.py`)

### 7.1 Frontends are cached properties

`logL`, `clogL`, `conditional`, `sample` and `sample_conditional` are
`functools.cached_property` attributes that build a graph and materialise it
with `ffunc`. Assigning `residuals` on a `PulsarLikelihood` or
`GlobalLikelihood` drops every cached frontend (`_invalidate`), so each is
rebuilt on next access.

### 7.2 `clogL`

`ArrayLikelihood.clogL` builds one `VectorWoodburyKernel` over the `commongp`
(and `globalgp`, combined through `CompoundGP`) and takes one of two product
graphs from it, chosen by `clogl_form_resolved`:

- **Cross** — `make_kernelproduct_gpcomponent` (graph `vectorgpcomponent`):
  forms $F^\top N^{-1} F$ per pulsar and the cross-terms with each ExtSignal,
  including the cross-terms between ExtSignals.
- **Residual** — `make_residualproduct` (graph `vectorresidualcomponent`):
  forms $r = y - Fc - \sum_e F_{\mathrm{ext},e} c_{\mathrm{ext},e}$ and applies
  one $N$-solve per pulsar.

Both go through `VectorWoodburyKernel._coefficientproduct`, which wires the
prior, reparams, means and ExtSignal leaves; the two graphs take the same
leaves and name the same outputs. Reparameterizations of the coefficients
(`decenter=True`, then `transform=`) and per-GP `means` enter as leaves; their
Jacobians compose.

`clogl_form="auto"` is resolved by `metamatrix.graph_params(graph)`: the sorted
union of `.params` over the graph's `FuncLeaf`s, recursing into `GraphLeaf`s
and into graphs attached to a leaf callable as `.graph`. It is pure inspection;
nothing is folded or evaluated. `ArrayLikelihood.clogl_form_resolved` applies
it to each `psl.N.make_solve` and picks `"residual"` if any has parameters.

`decenter=True` builds its whitening transform as a closure inside `clogL`,
precomputing $F^\top N^{-1} F$ and $F^\top N^{-1} y$ under the assumption that
each pulsar's noise and basis are constant.

**Coefficient prior.** With a `commongp` and a `globalgp`,
`CompoundGP._build_mixed_logprior` sums one prior node per GP: a diagonal
node for a per-pulsar-diagonal $\Phi$; for a dense $\Phi$, the separable
node if `gp.separable_prior` is set, else the dense node (solve plus
`slogdet` of the full matrix).

- `discovery.structured.SeparableFourierPrior` holds `orf_cholesky`,
  `orf_logdet` and the `spectrum(params)` callable.
  `SeparableFourierPrior.build(orf, spectrum)` raises
  `numpy.linalg.LinAlgError` unless `orf` is symmetric positive definite;
  `makeglobalgp_fourier` catches that and attaches nothing.
- `structured.separable_contrib(c, phi, orf_cholesky, orf_logdet)` is the
  log-density of the `(npsr, k)` coefficients under $\Gamma \otimes
  \mathrm{diag}(\phi)$.
- `structured.diagonal_fourier_covariance(psd)` tags a PSD that returns one
  variance per Fourier coefficient; `makeglobalgp_fourier` attaches the
  separable prior only for a single tagged prior with a single ORF.
- Tests: `tests/metamatrix/test_structured_prior.py` (separable against the
  dense log-prior, factory attachment rules, node selection, `clogL` with and
  without the tag), `tests/metamatrix/test_residual_clogl.py` and
  `tests/metamatrix/test_graph_params.py`.

### 7.3 `reference=`

`ArrayLikelihood(reference=...)` is read by `logL` only. `_freeze_reference`
evaluates a GP level's prior covariance at the reference parameters once and
attaches it to the kernel as `P_ref`; a kernel with a `P_ref` routes to its
reference+delta twin (see section 9).

### 7.4 `cglogL`

`ArrayLikelihood.cglogL` is not covered by the parity suite. It depends on the
optional `jaxopt` and `matfree` packages (imported in `utils.py` under a
`try`; not declared in `pyproject.toml`), and with a `globalgp` it calls
`VectorWoodburyKernel.make_kernelterms`, which `metamath.py` does not define.

---

## 8. Factory and test routes

### 8.1 `_kernels.py`

```text
set_mode("metamath")  → constructors resolve via _METAMATH
set_mode("matrix")    → fall through to matrix.* (monkeypatch still flows)
```

### 8.2 Three parity routes (`tests/metamatrix/_routes.py`)

| Route | Likelihood | Kernels |
|---|---|---|
| matrix | `likelihood.py` | matrix |
| mh_patched | `likelihood.py` | metamath via test monkeypatch |
| mh_native | `likelihood_metamath.py` | metamath factory |

`build_routes(factory)` builds the model once per route and touches the cached
frontends inside each route, because they resolve kernel names lazily. The
matrix route is built without setting the mode: it relies on the default being
`"matrix"`, and the native route restores `"matrix"` when it is done. A future
default flip must make the matrix route set its mode explicitly, or every
comparison becomes a self-comparison under metamath.

### 8.3 Coverage

Parity rows exercise, at minimum:

- Single pulsar: white noise, ECORR GP and SM, timing (fixed/variable), power-law
  RN, multi-VGP, fftcov 2D, fixed Fourier variance, delays.
- Global: independent, HD, monopole, compound HD+monopole.
- Array: IRN, combined CRN, HD, decenter, means, CW ExtSignal.

`discovery.recipes` is the shared catalogue with the cookbook. The
constructor → test map is in
[parity_coverage](design/metamatrix/parity_coverage).

---

## 9. Single precision / reference+delta (internals)

Opt-in only; float64 path unchanged when off.

### 9.1 Design points

1. **Reference is a frozen covariance set**, not merely a parameter point.
   Increment math consumes $\{N_{\mathrm{ref}},\Phi_{\mathrm{ref},k}\}$; a
   $\theta_{\mathrm{ref}}\to$ covariance evaluation is a convenience at the
   likelihood boundary.
2. **Respect fused nesting** — do not flatten the two-level HD Woodbury into a
   single dense level; refdelta twins follow the same nest
   (`vectorwoodburyjointsolve_refdelta` → `globalwoodbury_fused_refdelta`).
3. **Opt-in** — `ArrayLikelihood(reference=...)`; no silent dtype changes.
4. **Timing projection** — `makegp_timing(..., project=True)` is the float32-safe
   improper-prior replacement (`woodbury_proj`).

### 9.2 Half A / Half B

- **Half A:** `combine_f64` / `pin_f64` on final quadratic and log-det assembly.
- **Half B:** resolvent-style increment, not current−reference subtraction of two
  large log$L$s. The single-level twins are `woodbury_refdelta` and
  `vectorwoodbury_refdelta`; the fused HD twins are named above.

### 9.3 Tests

`tests/single_precision/` — config, graph precision, woodbury/vector/global
refdelta twins, projection, PSD characterisation, reference wiring.

Tutorial: [Single precision](advanced/single_precision).

### 9.4 Design notes

Durable ADRs and research math:

- [Single-precision design](design/single_precision/README)
- [ADR 0001](design/single_precision/adr/0001-reference-is-a-frozen-covariance),
  [0002](design/single_precision/adr/0002-respect-fused-nesting-no-flattening),
  [0003](design/single_precision/adr/0003-reference-delta-is-opt-in),
  [0004](design/single_precision/adr/0004-timing-model-projection)
- [Single-level increments](design/single_precision/research_refdelta)
- [Nested / fused increments](design/single_precision/research_nested)
- [Deferred SP work](design/single_precision/future)

---

## 10. Extending the stack (checklist)

1. **New kernel math** → `metamath.py` as `@mm.graph`, return graph; compose leaves.
2. **New factory name** → add to `_kernels._METAMATH` (and matrix fallthrough if
   a matrix class still exists).
3. **New user signal** → `signals.py` / `deterministic.py` via factory + markers.
4. **New likelihood behaviour** → prefer `likelihood_metamath.py`; keep legacy
   parity only if the oracle still needs it.
5. **Parity** → add a recipe (if user-facing) + row in `tests/metamatrix/`.
6. **Docs** → user-facing behaviour in [metamatrix.md](metamatrix); design notes
   here.

---

## 11. Deleting the legacy path (follow-up)

When maintainers sign off, follow the ordered cutover in the
[deletion checklist](design/metamatrix/deletion_checklist) (goldens, drop
monkeypatch route, collapse factory, delete `matrix.py` / legacy
`likelihood.py`, deprecation policy, test/docs cleanup).

Nothing in the current dual-path feature set should depend on those steps having
happened.

---

## 12. Pointers

- User guide: [Metamatrix](metamatrix)
- Design notes index: [design/](design/README)
- Cookbook: [tutorials/cookbook_models](tutorials/cookbook_models)
- API: [api/index](api/index)
- Source of truth for behaviour: `src/discovery/metamath.py`,
  `likelihood_metamath.py`, and `tests/metamatrix/`.
