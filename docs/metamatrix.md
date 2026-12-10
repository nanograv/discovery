# Metamatrix: graph-based kernels

*Status of the `metamatrix-meyers` branch. Audience: Discovery developers.*

Source links below point at the `metamatrix-meyers` branch on GitHub.

## TL;DR

`matrix.py` enumerated the Woodbury kernel `Σ = N + FPFᵀ` as a combinatorial
family of hand-written const/var classes. **Metamatrix** replaces that with a
small graph DSL: kernels are expressed once, symbolically, and graph *folding*
specialises constant vs variable inputs at trace time — so the variant explosion
collapses to one class per concept. Both paths are live behind
`ds.config(kernels=…)`, and a suite of tests that build each model both ways and
compare the results certifies the graph path reproduces `matrix.py` to machine
precision — the prerequisite for eventually deprecating `matrix.py`.

This builds directly on Michele's original metamatrix design; the work here
carried it to feature-completeness (Phases 0–4) and added the test scaffolding,
the runtime switch, and the example/cookbook surface.

## Motivation

For `Σ = N + FPFᵀ`, each of `N`, `F`, `P` is independently fixed-at-trace-time
("constant") or parameter-dependent ("variable"). `matrix.py` enumerates the
combinations by hand:

- **Woodbury:** [`WoodburyKernel_novar`, `_varP`, `_varN`, `_varNP`, `_varFP`,
  `VectorWoodburyKernel_varP`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/matrix.py)
  — six classes.
- **NoiseMatrix:** `NoiseMatrix1D_{novar,var}`, `NoiseMatrix2D_{novar,var}`,
  `NoiseMatrixSM_{novar,var}`, `VectorNoiseMatrix{1D,2D}_var` plus the
  `…12D_var` ndim-dispatchers.

Adding a feature meant touching 4–6 sibling classes. The graph rewrite expresses
the math symbolically and lets folding handle const-vs-var, eliminating the
combinatorial surface. See
[`dev_architecture/metamatrix/metamatrix_architecture.md`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/dev_architecture/metamatrix/metamatrix_architecture.md)
for the design rationale and the house rules for writing graph code.

## Architecture / module map

| Module | Role |
|---|---|
| [`metamatrix.py`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/metamatrix.py) | The graph DSL: leaves, nodes, `@graph`, folding/pruning, and `func()` which materialises a graph into a callable. `func()` is called **once**, at the likelihood boundary. |
| [`metamath.py`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/metamath.py) | The kernel/GP layer built on the DSL: `NoiseMatrix{,1D,2D,SM}`, `WoodburyKernel`, `GlobalWoodburyKernel`, `VectorWoodburyKernel`, `CompoundGP`, `CompoundDelay`. Methods return graphs; they never call `func()` or materialise internally. |
| [`utils.py`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/utils.py) | Path-neutral substrate: numerical backend config (`config(backend=…)`, the `jnp`/`jsp`/precision/factorisation globals, `cgsolve`, `make_logdet_estimator`) **and** the GP/Kernel marker types (`Kernel`, `GP`, `ConstantGP`, `VariableGP`, `GlobalVariableGP`, `ExtSignal`) + the indexed Sherman–Morrison helpers. Imported by both paths. |
| [`_kernels.py`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/_kernels.py) | The kernel-constructor **factory**. `signals.py` builds kernels by name through it; `set_mode()` (driven by `ds.config`) selects matrix vs metamath classes. |
| [`_kernel_switch.py`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/_kernel_switch.py) | Used only by the tests: temporarily replaces the `matrix.*` kernel names with their metamath equivalents, so the *legacy* likelihood code can be run on the *new* kernels without editing it. It reads its name→class map from `_kernels`, so the two can never disagree. |
| [`signals.py`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/signals.py) / [`measurement_noise.py`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/measurement_noise.py) | Model builders (`makegp_*`, `makecommongp_*`, `makeglobalgp_*`, `makedelay`, …). Build kernels through the factory + markers, so they are backend-agnostic. |
| [`likelihood.py`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/likelihood.py) | The original closure-based likelihoods built on `matrix.py`. Kept as the reference implementation we compare the new path against; removed once `matrix.py` is deprecated. |
| [`likelihood_metamath.py`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/likelihood_metamath.py) | Metamath-native likelihoods (`PulsarLikelihood`, `GlobalLikelihood`, `ArrayLikelihood`), composing metamath kernels directly. Replaces `likelihood.py` once `matrix.py` is deprecated. |
| [`recipes/`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/recipes/__init__.py) | Importable "model zoo" — the exact models the comparison tests exercise and the [cookbook](tutorials/cookbook_models) renders. |

## Kernel routes and the `config` switch

`ds.config(kernels='matrix'|'metamath')` selects the kernel subsystem (distinct
from `utils.config(backend='numpy'|'jax')`, which selects the numerical backend).
It does two things: sets the `_kernels` factory mode, and rebinds the top-level
`PulsarLikelihood`/`GlobalLikelihood`/`ArrayLikelihood` to the matrix or metamath
implementation. Call it **before** building a model.

`signals.py` never names a kernel implementation — it calls
`kernels.NoiseMatrix1D_var(…)` etc., and the factory resolves the name per mode
(metamath classes from a canonical map, else fall through to `matrix.*`). This
replaced the persistent `matrix.*` monkeypatch that the production metamath path
formerly relied on.

The comparison tests build **every model three ways** and check the results
match:

| How the model is built | What it isolates |
|---|---|
| original likelihood + `matrix.py` kernels | the reference result |
| original likelihood + metamath kernels (swapped in via the test-only monkeypatch) | that the new *kernels* alone reproduce the reference, independent of the likelihood rewrite |
| new metamath likelihood + metamath kernels | that the end-state path reproduces the reference |

The monkeypatch is now used only by these tests; the production metamath path
uses the explicit factory instead.

## Old → new mapping

Graph folding dissolves the const/var (and the 1D/2D/vector) distinctions, so the
matrix variant families collapse to one class each.

| `matrix.py` (old) | metamath (new) | Note |
|---|---|---|
| `WoodburyKernel_{novar,varP,varN,varNP,varFP}` | [`WoodburyKernel`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/metamath.py) | const/var by folding |
| `VectorWoodburyKernel_varP` | `VectorWoodburyKernel` | + `make_conditional` (new; matrix had none) |
| — (assembled ad hoc) | `GlobalWoodburyKernel` | first-class global (HD) kernel |
| `NoiseMatrix1D_{novar,var}` | `NoiseMatrix1D` | array *or* callable |
| `NoiseMatrix2D_{novar,var}` | `NoiseMatrix2D` | array *or* callable |
| `NoiseMatrix12D_var` (dispatch) | `NoiseMatrix12D` | ndim dispatch retained |
| `NoiseMatrixSM_{novar,var}` | `NoiseMatrixSM` | indexed Sherman–Morrison |
| `VectorNoiseMatrix{1D,2D,12D}_var` | `NoiseMatrix1D/2D/12D` | "vector" distinction dissolved |
| `CompoundGP`, `VectorCompoundGP` | `CompoundGP` | + mixed-Φ marginalised path (new) |
| `CompoundGlobalGP` (in `matrix.py`) | `signals.CompoundGlobalGP` | relocated, backend-agnostic |
| `CompoundDelay` | `CompoundDelay` | unchanged contract |

The factory's name→class map is the canonical encoding of this table:
[`_kernels._METAMATH`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/_kernels.py).

## Functionality: changed and added

- **Measurement-noise collapse.** `makenoise_measurement{,_simple}` moved to
  [`measurement_noise.py`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/measurement_noise.py)
  in collapsed form: the four `_novar`/`_var` terminal returns became two
  variant-agnostic factory calls (`NoiseMatrix1D` / `NoiseMatrixSM`), the variant
  chosen from whether the argument is an array or a callable. `signals.py`
  re-exports them.
- **Mixed-Φ `CompoundGP`.** A compound of a per-pulsar-diagonal (1D) GP and a
  dense (2D, e.g. HD) GP. The coefficient-log-prior / `Phi=None` branch is now
  gated to the vector/decentered path; a mixed but *marginalised* compound builds
  a real combined dense Φ (block-diagonal, 1D blocks promoted to dense).
- **`CompoundGlobalGP` relocated** out of `matrix.py` to a backend-agnostic
  `signals.CompoundGlobalGP` (factory + markers), so a list of global GPs
  (e.g. HD + monopole) works under both paths.
- **ExtSignal / continuous wave.** `ExtSignal` (in `utils.py`) carries a
  deterministic signal on its own higher-frequency Fourier basis;
  [`makecw_extsignal`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/deterministic.py)
  + `make_extsignal_fourier` fold it into `ArrayLikelihood` via GP cross-terms,
  with the CW parameters never entering the GP prior.
- **Decentering, means, conditional.** `ArrayLikelihood` supports decentered
  (whitened-coefficient) sampling, per-GP prior `means`, and `conditional` /
  `clogL` on the vector Woodbury path (the latter has no `matrix.py` analogue).
- **2-D covariance bases.** `makegp_fftcov`/`avgcov`/`intcov` and
  `makegp_fourier_variance` (dense `NoiseMatrix2D`) run through the graph path.
- **Backend substrate.** Numerical config and the GP/Kernel markers were pulled
  out of `matrix.py` into `utils.py`, so neither path reaches into the other.

## What has been checked

The comparison tests (`tests/metamatrix/`) check that `logL`, `conditional`,
`clogL`, `sample`, and `sample_conditional` agree — between the original
`matrix.py` path and the new metamath path (both run through the original
likelihood and through the new metamath likelihood) — to machine precision, on
real NANOGrav pulsars. Coverage spans, at minimum:

- **Single pulsar:** white noise (simple + per-backend), ECORR as a GP and folded
  via Sherman–Morrison, marginalised + variable timing models, power-law red
  noise (incl. `concat=False` chained Woodburys), multiple variable GPs (RN + DM),
  2-D `fftcov` and fixed-variance Fourier GPs, deterministic delays.
- **Global:** independent pulsars, HD- and monopole-correlated global GPs, and a
  compound (HD + monopole) global GP.
- **Array:** intrinsic (vectorised) red noise, intrinsic + common-spectrum via
  `make_combined_crn`, intrinsic + HD global, decentered variants, per-GP means,
  and a CW ExtSignal.

Every kernel constructor that production code or the example notebooks emit is
exercised by at least one of these models; the audit and disposition of each is in
[`dev_architecture/metamatrix/phase3_coverage.md`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/dev_architecture/metamatrix/phase3_coverage.md).
These same models are the importable [`discovery.recipes`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/src/discovery/recipes/__init__.py)
rendered in the [cookbook](tutorials/cookbook_models) — so the documented models
and the checked models are the same objects.

A real-scale check (5 pulsars, CW + HD global + decentered common RN) agrees
between the two kernel paths to ~1e-9 relative.

**Decentering with an ExtSignal is compared at equal coefficients.** With
`decenter=True` and `extsignals=[...]` the two paths use different whitened
coordinates: the `matrix.py` closure whitens about `A⁻¹FᵀN⁻¹y`, the metamath
transport about `A⁻¹FᵀN⁻¹(y − F_ext c_ext)`, the conditional mode given the
ExtSignal. Both are exact charts of the same density over the coefficients `c`,
so `logL` agrees, but `clogL` at the same whitened `xi` does not; the tests
compare `clogL` where both paths reach the same `c`
(`test_clogL_decenter_extsignal_equal_coefficients`). The real-scale `clogL`
figure above predates the transport and was taken at equal `xi`. Whitened
samples from one path cannot be replayed on the other; `c` and the
hyperparameters can.

### Not yet cross-checked

- **`cglogL`** — the conjugate-gradient log-likelihood for very large arrays
  (CG solve + stochastic-Lanczos log-det estimator) is implemented on the
  metamath-native path but is **not** in the comparison tests; neither path's
  `cglogL` is currently cross-checked.
- **Performance.** The comparison-test suite checks correctness, not speed — there
  is no general `matrix.py`-vs-metamath timing comparison. (The single-precision
  work *does* have an HD-model benchmark: matrix vs metamath, `float64` vs `float32`;
  see the section below.)
- **GPU.** The comparison tests run on CPU in `float64`. The graph path is
  JAX-native; it has now been exercised on GPU (GH200) for the single-precision HD
  benchmark below, but broader GPU coverage of the comparison suite is still pending.
- **Samplers.** The numpyro samplers ride on `logL`/`clogL` (which are checked),
  but no end-to-end sampling comparison has been run.

## Decentering and transport

On the metamath path, `ArrayLikelihood(decenter=True)` builds a
`discovery.transport.ArrayTransport`: a free-standing reparameterization object
that `clogL` applies to the sampled GP coefficients before any user `transform`.
The same kind of object can be built by hand and passed as `transport=`.
`likelihood.py` (the `matrix` path) keeps its in-likelihood decentering closure
and has no `transport=` argument.

Per pulsar, a transport stacks the bases of its blocks into $W$, freezes a
reference noise $N_0$ and a reference residual $r_0$, and reads a conditioner
precision $p(\theta)$ from the GP priors:

$$
\begin{aligned}
G_0 &= W^\top N_0^{-1} W, \qquad b_0 = W^\top N_0^{-1} r_0 \quad\text{(baked once)},\\
A(\theta) &= G_0 + \mathrm{diag}\,p(\theta) = L L^\top,\\
q &= \mu + L^{-\top}\xi, \qquad \mu = A^{-1} b_0, \qquad
\log\left|\frac{\partial q}{\partial \xi}\right| = -\sum_i \log L_{ii}.
\end{aligned}
$$

The sampler sees the whitened $\xi$; the likelihood and the prior see the
coefficients $q$. $\mu$ is a translation and never enters the Jacobian. For any
positive-definite $A$ the map is a bijection with a tracked Jacobian, so the
transformed density is exact however well $A$ approximates the posterior
precision; only the conditioning of the sampled space depends on it.

### `decenter=True`

```python
ds.config(kernels="metamath")

al = ds.ArrayLikelihood(
    psls,
    commongp=commongp,
    globalgp=globalgp,      # optional
    extsignals=extsignals,  # optional
    decenter=True,
)
```

- A `commongp` is required, and `decenter=True` cannot be combined with
  `transport=`; both raise `ValueError` at construction.
- The transport has one block per `commongp` (exact diagonal prior precision),
  plus, when a `globalgp` is present, a block conditioned on the reciprocal of
  the diagonal of its $\Phi$ (the uncorrelated, CURN part). The exact dense
  prior of the `globalgp` stays in the likelihood.
- Each pulsar's own kernel `psl.N` is frozen as the reference noise, with no
  parameters supplied. If that kernel has free parameters (for example a free
  EFAC), building `clogL` raises a `ValueError` naming them; build the
  transport explicitly instead (below).
- With `extsignals=`, those signals are subtracted from the reference
  residual, so $\mu$ is the conditional mode given the ExtSignal and follows
  its parameters. The Jacobian does not depend on them.

The recipes `decenter_intrinsic_rn`, `decenter_intrinsic_rn_global_hd`,
`decenter_extsignal_cw` and `decenter_extsignal_cw_global_hd` in
`discovery.recipes` are built this way.

### Explicit transport

With free white noise in `psls`, use a parameter-free reference $N_0 = \mathrm{diag}(\sigma_{\rm TOA}^2)$:

```python
from discovery import transport as tr

per_psr = []
for i, psr in enumerate(psrs):
    per_psr.append(tr.Transport(
        [tr.gp_block(commongp, psr_slot=i)],
        reference_noise=tr.reference_noise(psr),
        reference_residual=psr.residuals,
    ))

al = ds.ArrayLikelihood(psls, commongp=commongp,
                        transport=tr.ArrayTransport(per_psr))
```

| API | Role |
|---|---|
| `tr.gp_block(gp, psr_slot=None)` | Block for a GP with a diagonal prior; conditioner precision is the exact $1/\Phi$. `psr_slot=i` selects one pulsar of a `commongp`. |
| `tr.globalgp_curn_block(globalgp, psr_slot, npsr)` | Per-pulsar block for a dense global GP, conditioned on the reciprocal of the diagonal of $\Phi$. |
| `tr.reference_noise(psr)` | $N_0 = \mathrm{diag}(\mathtt{toaerrs}^2)$: EFAC 1, no EQUAD/ECORR, no parameters. |
| `tr.reference_noise_frozen(kernel, params0, description=None)` | Freeze a metamath kernel's solve at `params0` (e.g. a noisedict), which must pin every parameter of the kernel. |
| `tr.Transport(blocks, *, reference_noise, reference_residual=None, origin="conditional_mode", origin_extsignals=None, psr_slot=None, softclip=None)` | One pulsar's map. `apply(params, xi)` returns `(q, ldJ)`; also `params`, `index`, `dimension`, `split(q)`, `validate(params)`, `diagnostics(params=None, noise_solve=None)`, `as_reparam()`. |
| `tr.ArrayTransport(transports)` | The per-pulsar transports as one reparam on `(npsr, k)` coefficients. Requires equal dimension, a common `origin`, and either no ExtSignal origins or the same ones on every pulsar (each built with `psr_slot=i`). Refuses transports with a `softclip`. |
| `tr.array_block(F, index, conditioner_precision, name="external")` | Block for a plain constant basis (e.g. a design matrix). `index` is `{coefficient name: slice(0, k)}`; `conditioner_precision` is the prior precision of the coefficients: a scalar, a `(k,)` vector, or a callable `params -> (k,)` that carries `.params`. It has no default and is not checked when the block is built; `Transport.validate(params)` reports a non-finite or negative value. |
| `tr.MarginalTransport(kernel, y, block, *, origin="conditional_mode")` / `tr.marginal_transport(...)` | One block conditioned on a live kernel instead of a frozen $N_0$ (below). |
| `t.fingerprint()` | On `Transport`, `ArrayTransport` and `MarginalTransport`: `"sha256:…"` digest of the structure reported by `diagnostics()`; independent of parameter values. |
| `t.reference_noise_quadratic(vector)` / `t.reference_noise_standard_deviation()` | On `Transport`: $v^\top N_0^{-1} v$ and $\sqrt{\mathrm{diag}\,N_0}$ per TOA, under its frozen reference noise. The diagonal is available for `reference_noise(psr)` and, with `reference_noise_frozen`, for a `NoiseMatrix`, a `NoiseMatrixSM`, or a Woodbury stack of GPs on either; other kernels raise `NotImplementedError`. |

`origin="zero"` whitens about zero (the prior mean) instead of the conditional
mode: it needs no `reference_residual` and does not accept `origin_extsignals`.

A caller-built transport is used as given. The likelihood's `extsignals` are
not added to its origin (pass `origin_extsignals=` yourself), and its baked
reference residual does not follow a later change of the pulsars' residuals:
the density stays exact, but the transport remains centered on the old data
until it is rebuilt. Its per-pulsar coefficient keys must match the
likelihood's, in order; a mismatch raises `ValueError` when `clogL` is built.

Failure semantics:

- Construction raises: outside the metamath path (`NotImplementedError` from
  `Transport`, `TypeError` from `reference_noise_frozen`), on inconsistent
  shapes or keys, on zero or non-finite basis columns, on a
  parameter-dependent basis, on a reference that leaves kernel parameters
  unpinned, and on a baked Gram matrix $G_0$ that is materially indefinite.
- `validate(params)` checks eagerly that every conditioner precision is finite
  and non-negative and that $A$ is positive definite, and returns the
  diagnostics.
- `apply` runs under JAX and propagates NaN. No floor or ridge is applied to a
  precision anywhere.

### Bounding the origin: `softclip`

`Transport(..., softclip={block name: zmax})` replaces $\mu$ on the named
blocks by $z_{\max}\tanh(\mu / z_{\max})$. It is a translation like $\mu$
itself, so the Jacobian is unchanged and the density stays exact. It requires
`origin="conditional_mode"`, a known block name and a positive `zmax` (each
violation raises `ValueError` at construction), and it is reported under
`"softclip"` in `diagnostics()`. Because blocks are addressed by name, a
`Transport` whose blocks share a name raises `ValueError`, with or without
`softclip`. `ArrayTransport` refuses transports that carry a `softclip`.

### Conditioning on a live kernel: `MarginalTransport`

```python
block = tr.array_block(M, {"psr_timing_coefficients(8)": slice(0, 8)},
                       conditioner_precision=1.0, name="timing")
t = tr.marginal_transport(psl.N, psl.y, block)
```

`MarginalTransport` transports one block with the frozen $N_0$ replaced by
the covariance $C(\theta)$ of `kernel`, a metamath Woodbury stack such as
`PulsarLikelihood.N`:

$$
A(\theta) = W^\top C(\theta)^{-1} W + \mathrm{diag}\,p(\theta), \qquad
\mu = A^{-1} W^\top C(\theta)^{-1} y .
$$

The GPs folded into `kernel` are thereby marginalized and only the block's
coefficients are transported; `y` is a fixed residual. `params` is the union
of the kernel's and the conditioner's parameters. It is metamath-only
(`NotImplementedError` otherwise) and raises `TypeError` for a kernel without
`make_kernelsolve`. Two probes read the live kernel:
`live_kernel_quadratic(params, vector)` ($v^\top C^{-1} v$) and
`live_kernel_standard_deviation(params)` ($\sqrt{\mathrm{diag}\,C}$, for a
`NoiseMatrix`, a `NoiseMatrixSM`, or a Woodbury stack of GPs on either;
other kernels raise `NotImplementedError`). `MarginalTransport` subclasses
`Transport` but has no frozen reference noise, so the inherited
`reference_noise_*` methods are not meaningful on it.

### Which GPs does `clogL` sample: `sampled_gps`

`PulsarLikelihood.sampled_gps` (metamath path) lists the variable GPs among
the pulsar's signals whose coefficients `clogL` samples, leaving out the
global one (`gpname == 'gw'`).

### Baked constants are float64

$G_0$, $b_0$, the ExtSignal products $W^\top N_0^{-1} F_{\rm ext}$ and the
conditioner precisions are computed in `utils.bake_dtype()`: float64 whenever
x64 is enabled, independent of `utils.config(working=float32)`. A float32
solve through a pulsar's kernel can leave $G_0$ indefinite, after which
$G_0 + \mathrm{diag}\,p$ fails to factorize for legal hyperparameters.
Boundary code can request the same for any graph with
`metamatrix.func(graph, working=jnp.float64)`.

### Transport internals

`transport.py` is a boundary module like `likelihood_metamath.py`: it may call
`metamatrix.func` at construction to bake constants, and it enters the `clogL`
graph only through the reparam contract `rp(params, c) -> (c_out, ldJ)` with
`rp.params` (`as_reparam()`). Kernel methods in `metamath.py` stay graph-pure.

- `ArrayLikelihood.clogL` puts the transport first in the reparam list, ahead
  of `transform=`; Jacobians compose.
- `ArrayTransport` evaluates a GP prior once for all pulsars when a block
  position reads rows `0..npsr-1` of the same prior; otherwise it stacks the
  per-pulsar precisions.
- The factorization of $A$ calls `cho_factor` directly rather than the
  `utils.config(factor=...)` alias, so that setting cannot change the map.
- Tests: `tests/metamatrix/test_transport.py` (parity with the former decentering
  closure, Jacobian, error paths, float64 bake) and
  `tests/metamatrix/test_transport_structure.py`.
- `fingerprint()` hashes `{"schema", "structure": diagnostics()}`; the schema
  strings are `discovery-transport-v1`, `discovery-array-transport-v1` and
  `discovery-marginal-transport-v1`.
- `MarginalTransport` reuses `kernel.make_kernelsolve(y, W, working=...)` for
  $(W^\top C^{-1} y,\; W^\top C^{-1} W)$ rather than a second copy of that
  algebra, and materializes it in `utils.bake_dtype()`.
- `WoodburyKernel.make_kernelsolve(y, T, working=None)` passes `working` on
  to `metamatrix.func`.
- A frozen reference noise carries `diagonal()` next to `solve()`;
  `reference_noise_standard_deviation()` reads it. One walker,
  `_kernel_diagonal`, serves both it and `live_kernel_standard_deviation`.
- Tests for these additions: `tests/metamatrix/test_transport_extensions.py`.

## Single precision (float32) on GPU

GPUs are far faster in `float32`, but a PTA marginal `logL` subtracts large numbers
(a quadratic form $\sim 10^6$, log-determinants $\sim 10^4$) to land on an $O(1)$
result. At the `float32` ulp of a $10^6$-scale number ($\approx 0.06$) that result is
swamped, so a blanket-`float32` likelihood is too imprecise to sample with. Three
complementary pieces address this. All are **opt-in** and byte-identical to the
`float64` path when off; the user-facing comparison is in the
[single-precision tutorial](advanced/single_precision).

- **Half A — `float64` final combine.** The expensive factorisations stay in the
  working (`float32`) dtype, but the final scalar assembly (the big `ytNmy − quad`
  subtraction and the log-determinant sum) is done in `float64` (`combine_f64` /
  `pin_f64`), with the per-pulsar raw quadratics and white-noise log-dets pinned to
  `float64` at source. This protects the *combination*, not the building of `mu`
  (which is still born from the `float32` Cholesky).
- **Half B — reference + delta.** Freeze each GP level's prior covariance once at a
  reference point $\theta_{\rm ref}$ (in `float64`), and evaluate
  $\ln L(\theta) = \ln L_{\rm ref} + \Delta\!\ln L$: $\ln L_{\rm ref}$ carries the large
  pieces (`float64`, computed once) and `float32` only ever holds the $O(1)$
  increment, built directly via a resolvent identity (never a current−reference
  subtraction of two large log-likelihoods). Opt in with
  `ArrayLikelihood(..., reference=θ_ref)`. The fused two-level HD path has
  reference+delta twins (`vectorwoodburyjointsolve_refdelta` →
  `globalwoodbury_fused_refdelta`).
- **Timing-model projection.** Handle the timing model $M$ by projection (the exact
  flat-prior limit) instead of a huge-variance prior — `float32`-safe, and it keeps
  the corrections. Opt in with `makegp_timing(..., project=True)`.

Status (12 pulsars, NG15 HD model; precision vs the `float64` truth):

| flavor | max \|ΔlogL\| vs truth | note |
|---|---|---|
| `float64` | $\sim 10^{-8}$ | machine precision |
| blanket `float32` | $\sim 7\times 10^{-2}$ | sampling-fatal; worsens with array size |
| reference+delta `float32` | $\sim 10^{-3}$ (CPU) | on GPU the floor is TF32 ($\sim 10^{-2}$) |

On speed, the reference+delta fused HD kernel now costs **~1.5× the `float64` path's
FLOPs** (and ~1.5× its wall-clock on a GH200), down from ~74× before the outer
log-determinant increment was rewritten to reuse the Cholesky log-dets it already
computes. So the accurate `float32` path is roughly as fast as the normal path while
recovering most of the precision.

**Done:** Half A, Half B (incl. the fused HD reference+delta twins and the
outer-increment speedup), and projection are implemented and have a precision/speed
harness + unit tests. **Remaining:** scaling re-measurement at 45/67 pulsars on GPU;
optionally recovering the GPU TF32 floor with `jax_default_matmul_precision='highest'`;
and routing reference+delta for the single-level (CURN/IRN) `vectorwoodbury` path
(currently HD-only). Design decisions and notes live in
[`dev_architecture/single_precision/`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/dev_architecture/single_precision/)
(README, research notes, and ADRs 0001–0004).

## Status and remaining work

- **The metamath path is feature-complete.** Shared substrate extracted,
  `signals.py` building through the factory, `likelihood_metamath` free of
  `matrix.py`, every used constructor checked, and the last two hard cases closed
  (the all-constant 2-D GP prior, and combining a list of global GPs). Nothing in
  the comparison tests is left failing or skipped.
- **What remains is the deprecation itself:** once we're confident enough to drop
  `matrix.py`, we delete it and the original `likelihood.py`, collapse the factory
  to metamath-only, drop the test monkeypatch, and rename `likelihood_metamath.py`
  → `likelihood.py`. That's deliberately held until the metamath path has been
  exercised on real analyses (this review is part of that).

The step-by-step plan and the conditions for each step are in
[`dev_architecture/metamatrix/exit_plan.md`](https://github.com/meyers-academic/discovery/blob/metamatrix-meyers/dev_architecture/metamatrix/exit_plan.md).

## Pointers

- [Model cookbook](tutorials/cookbook_models) — runnable gallery of every tested model.
- [API reference](api/index) — `[source]` links to each function/class.
- `dev_architecture/metamatrix/` — design notes, exit plan, coverage audit.
