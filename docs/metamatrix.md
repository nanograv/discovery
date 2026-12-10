# Metamatrix: graph-based kernels (user guide)

This page is for **users** of Discovery who build and sample timing-array
models. For internals (graph DSL, house rules, parity suite, porting guidance)
see the [Metamatrix developer guide](metamatrix_dev).

## What metamatrix is

A PTA likelihood evaluates quantities like

$$
\log L(\theta) = -\tfrac12\, y^\top \Sigma(\theta)^{-1} y - \tfrac12\log\det\Sigma(\theta)
$$

with $\Sigma = N + F\,P\,F^\top$ (white noise $N$, design/basis $F$, GP prior
$P$). Historically Discovery implemented every fixed/variable combination of
$N$, $F$, and $P$ as separate classes in `matrix.py`. **Metamatrix** replaces
that with a small **graph** representation: the same math is written once;
constant pieces fold away at construction time and parameter-dependent pieces
stay live.

You almost never touch the graph layer directly. User-facing factories
(`makegp_*`, `makenoise_measurement`, recipes, likelihoods) build models the
same way as before. The graph path (**metamath**) is opt-in; the default
backend remains the legacy closure path (**matrix**).

## Defaults and the kernel switch

At import time Discovery selects the legacy closure backend:

```python
import discovery as ds
assert ds.config() == "matrix"   # default
```

To use the graph path, select it **before** constructing models:

```python
ds.config(kernels="metamath")
# build models *after* this call
```

To force the legacy path explicitly (or roll back after selecting metamath):

```python
ds.config(kernels="matrix")
```

Notes:

- `ds.config(kernels=...)` rebinds `ds.PulsarLikelihood`, `ds.GlobalLikelihood`
  and `ds.ArrayLikelihood` and switches the kernels that the signal factories
  build. Class objects already imported into user code are not rebound, so
  call it before constructing models.
- This is independent of `discovery.utils.config(backend=...)` (numpy vs JAX
  numerics).
- Both backends remain available so you can compare results. The long-term
  plan is a single backend (see the
  [deletion checklist](design/metamatrix/deletion_checklist)).

## Building models (unchanged surface)

Typical single-pulsar and array construction is unchanged:

```python
import discovery as ds
import discovery.recipes as R

# Recipe zoo (same objects the tests and cookbook exercise)
pl = R.full_rn(psr)                       # PulsarLikelihood
al = R.intrinsic_rn_plus_global_hd(psrs)  # ArrayLikelihood

logL = al.logL
print(float(logL(params)))
```

Or hand-assembled:

```python
noise = ds.makenoise_measurement(psr, noisedict)
rn = ds.makegp_fourier(psr, ds.powerlaw, nmodes, T=T)
pl = ds.PulsarLikelihood([psr.residuals, noise, rn])
```

The factories in `signals` and `measurement_noise` are backend-agnostic: they
build kernels through an internal kernel factory, so the same recipe builds
matrix or metamath objects depending on `ds.config()`.

See also:

- [Model cookbook](tutorials/cookbook_models) — runnable gallery of tested models
- [CW ExtSignal tutorial](tutorials/cw_extsignal_example)
- [Single-precision tutorial](advanced/single_precision)
- [Model summary guide](guide/model_summary)

## Likelihood frontends

### Marginal likelihood: `logL`

Integrates GP coefficients analytically (Woodbury). Use this for standard PTA
noise analysis (red noise, DM, HD common process, …).

```python
logL = al.logL
value = logL(params)          # scalar
names = logL.params           # parameter names this callable reads
```

### Coefficient likelihood: `clogL`

Takes the GP coefficients as parameters alongside the hyperparameters. Needed
for decentered parameterizations, continuous-wave ExtSignals, and any analysis
that keeps coefficients as free parameters.

```python
clogL = al.clogL
value = clogL({**hyperparams, **coeff_params})
```

Coefficient parameters are named `{psr}_{signal}_coefficients(N)`; they appear
in `clogL.params`.

#### Choosing the algebra: `clogl_form`

The metamath `ArrayLikelihood` can evaluate `clogL` in two algebraically equal
forms, selected with `clogl_form=`:

```python
ds.config(kernels="metamath")

al = ds.ArrayLikelihood(psls, commongp=commongp, clogl_form="auto")  # default
al.clogl_form_resolved   # "cross" or "residual"
```

| Value | Behaviour |
|---|---|
| `"cross"` | Forms $F^\top N^{-1} F$ and $F^\top N^{-1} y$ per pulsar (plus the ExtSignal cross-terms), then a quadratic in the coefficients. |
| `"residual"` | Forms the residual $r_i = y_i - F_i c_i - \sum_e F_{\mathrm{ext},e,i}\, c_{\mathrm{ext},e,i}$ and applies one $N_i^{-1}$ solve to it. |
| `"auto"` | `"residual"` if any pulsar's kernel solve (`psl.N`) has free parameters, `"cross"` otherwise. |

Any other value raises `ValueError` at construction. `likelihood.py` (the
`matrix` path) has no `clogl_form` argument.

With constant per-pulsar kernels the cross-form products fold at construction,
and each evaluation works in coefficient space only. With free parameters in
a pulsar's kernel (EFAC, EQUAD, ECORR, …) nothing folds: the cross form then
pushes the $(n_{\rm toa} \times k)$ bases through the noise solve at every
evaluation, where the residual form solves for one vector per pulsar.

The two forms return the same value. `tests/metamatrix/test_residual_clogl.py`
compares them to `rtol=1e-10` with a `globalgp`, `means`, one and two
ExtSignals, a `transform`, `decenter=True` and free white noise, and checks
the residual form against an explicit diagonal $N(\theta)$ with free
EFAC/EQUAD.

#### Separable Fourier prior for a global GP

A global GP with one ORF and a diagonal Fourier spectrum has the coefficient
covariance $\Gamma \otimes \mathrm{diag}(\phi)$ ($\Gamma$ the constant ORF
matrix, $\phi(\theta)$ the spectrum). `makeglobalgp_fourier` records that
structure on the GP as `gp.separable_prior`, and on the metamath path
`ArrayLikelihood.clogL` then evaluates the coefficient prior from the Cholesky
factor of $\Gamma$, computed once, without building or factorizing the dense
$(n_{\rm psr} k \times n_{\rm psr} k)$ matrix. The value of `clogL` is
unchanged, and nothing has to be switched on.

The structure is recorded when all of these hold:

- one prior and one ORF are passed (not lists of several);
- the PSD is tagged as returning one independent variance per Fourier
  coefficient. Tagged are `powerlaw`, `brokenpowerlaw`, `freespectrum`, the
  spectra returned by `makepowerlaw_crn`, `make_powerlaw_brokencrn`,
  `make_brokenpowerlaw_brokencrn` and `makefreespectrum_crn`, and a
  `make_combined_crn` of two tagged spectra. `powerlaw_cutoff` is not. A
  custom PSD opts in with
  `discovery.structured.diagonal_fourier_covariance(psd)`;
- the ORF matrix is symmetric positive definite.

Otherwise `separable_prior` is not set and `clogL` evaluates the prior from
the dense matrix. `clogL` is the only consumer; the marginal `logL` does not
read `separable_prior`.

### Conditional distributions

```python
mu, cf = pl.conditional(params)                # mean and Cholesky factor
key, coeffs = pl.sample_conditional(key, params)
```

## Decentering

`ArrayLikelihood(..., decenter=True)` samples the `commongp` (and `globalgp`)
coefficients of `clogL` in a whitened frame. The whitening transform is built
inside the likelihood from each pulsar's noise and basis, which it assumes are
constant. With a `globalgp` it conditions on the diagonal of the global prior
only (the uncorrelated, CURN part); the full prior stays in the likelihood.

The recipes `decenter_intrinsic_rn` and `decenter_intrinsic_rn_global_hd` in
`discovery.recipes` are built this way.

## Single precision (float32) and reference+delta

GPUs prefer `float32`, but PTA log-likelihoods subtract large numbers. Discovery
offers opt-in mitigations on the metamath path that leave the default `float64`
path unchanged:

1. **Final combine in float64** — expensive work can run in float32; the scalar
   assembly of quadratic and log-det pieces is promoted.
2. **Reference + delta** — freeze GP prior covariances at a reference and evaluate
   $\ln L = \ln L_{\mathrm{ref}} + \Delta\ln L$ so float32 only holds an $O(1)$
   increment:

   ```python
   al = ds.ArrayLikelihood(..., reference=params_ref)
   ```

   `reference=` applies to the marginal `logL`: to the `commongp` level, and to
   a dense `globalgp` level on the fused (HD) path. `clogL` does not consult
   it.

3. **Timing-model projection** — `makegp_timing(..., project=True)` uses an exact
   flat-prior projection instead of a huge-variance improper prior (float32-safe).

Details and numbers: [Single-precision tutorial](advanced/single_precision).
Design notes (ADRs, research math): [design/single_precision](design/single_precision/README).

## Inspecting models

```python
print(pl.summary())    # table of signals, bases and parameters
print(pl.tree())       # kernel tree
```

See the [Model summary guide](guide/model_summary).

## Recipes and tests as documentation

`discovery.recipes` is the importable model zoo used by:

- the [cookbook](tutorials/cookbook_models),
- the `tests/metamatrix/` parity tests (matrix vs metamath).

The parity tests build each recipe on both backends and compare `logL`,
`conditional`, `clogL`, `sample` and `sample_conditional`.

## Known limitations (user-facing)

| Topic | Status |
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
- Pulsar delays are subtracted from the reference residual, so $\mu$ follows
  their parameters. The Jacobian does not depend on the residual.

`decenter=True` builds this transport with
`discovery.transport.decenter(psls, commongp, globalgp, extsignals)` when
`clogL` is first built. Call that function yourself to inspect the transport
(`.diagnostics()`, `.validate(params)`) or to pass it on as `transport=`.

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

### Sampled white noise: `class_tracking`

```python
ref = tr.class_tracking(psl.white_noise_kernel, noisedict,
                        toaerrs=psl.measurement_toaerrs)
t = tr.Transport(blocks, reference_noise=ref, reference_residual=psl.y)
```

A frozen $N_0$ whitens against one white-noise point, so the transport
degrades when EFAC, EQUAD or ECORR are sampled away from it.
`class_tracking(kernel, params0, *, toaerrs, sigma_bin_dex=0.2,
dense_threshold=16, validate=True, description=None)` is
`reference_noise_frozen(kernel, params0)` whose $G_0$ and $b_0$ are replaced,
at every evaluation, by those of a class-quantized copy of the kernel
(`discovery.classgram`). Per backend, TOAs are binned in
$\log_{10}\sigma^2$ with width `sigma_bin_dex`; a bin of at least
`dense_threshold` TOAs is a class $m$ whose baked $k\times k$ Gram is rescaled
by one precision ratio

$$
\omega_m(\theta) = \frac{\sum_{i\in m} 1/d_i(\theta)}{\sum_{i\in m} 1/d_i(\theta_0)},
$$

with $d$ the diagonal of the kernel. Every other TOA is kept exactly, and
ECORR enters exactly per epoch. The result equals $W^\top N(\theta)^{-1} W$ at
`params0` and under any EFAC or ECORR move, follows EQUAD to the spread of
`toaerrs` inside a class, and is a Gram matrix for all $\theta$, so the map
stays exact. The white-noise parameters join `Transport.params`.

- `kernel` is a diagonal `NoiseMatrix` or a `NoiseMatrixSM`; anything else
  raises `TypeError`. `PulsarLikelihood.white_noise_kernel` returns it, with
  a fixed `makegp_ecorr(psr, noisedict)` component folded into
  Sherman–Morrison form, and `PulsarLikelihood.measurement_toaerrs` the TOA
  errors that `makenoise_measurement*` recorded. A variable `makegp_ecorr`
  has sampled amplitudes and is a transport block, not white noise.
- `params0` must pin every parameter of `kernel` (`ValueError` otherwise).
  Use a fitted noise dictionary: the transport is best near it.
- `validate` compares the class Gram with the kernel's own solve at
  `params0` when the `Transport` is built.
- `reference_noise_quadratic` and `reference_noise_standard_deviation` stay
  at `params0`.
- `diagnostics()` gains a `"tracking"` entry: the tracked `params`, their
  values `params0`, and the `n_classes`, `n_dense` and `n_epoch` counts.
- Not supported (`NotImplementedError`): `origin_extsignals`, whose baked
  products would stay frozen, and `ArrayTransport`. `decenter=True` therefore
  still requires parameter-free per-pulsar kernels.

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

## Separable Fourier prior for a global GP

A global GP with one ORF and a diagonal Fourier spectrum has the coefficient
covariance $\Gamma \otimes \mathrm{diag}(\phi)$ ($\Gamma$ the constant ORF
matrix, $\phi(\theta)$ the spectrum). `makeglobalgp_fourier` records that
structure on the GP as `gp.separable_prior`, and on the metamath path
`ArrayLikelihood.clogL` then evaluates the coefficient prior from the Cholesky
factor of $\Gamma$, computed once, without building or factorizing the dense
$(n_{\rm psr} k \times n_{\rm psr} k)$ matrix. The value of `clogL` is
unchanged, and nothing has to be switched on.

The structure is recorded when all of these hold:

- one prior and one ORF are passed (not lists of several);
- the PSD is tagged as returning one independent variance per Fourier
  coefficient. Tagged are `powerlaw`, `brokenpowerlaw`, `freespectrum`, the
  spectra returned by `makepowerlaw_crn`, `make_powerlaw_brokencrn`,
  `make_brokenpowerlaw_brokencrn` and `makefreespectrum_crn`, and a
  `make_combined_crn` of two tagged spectra. `powerlaw_cutoff` is not. A
  custom PSD opts in with
  `discovery.structured.diagonal_fourier_covariance(psd)`;
- the ORF matrix is symmetric positive definite.

Otherwise `separable_prior` is not set and the prior is evaluated from the
dense matrix or its analytic inverse (below). `clogL` is the only consumer;
the marginal `logL` does not read `separable_prior`.

### Separable prior internals

- `discovery.structured.SeparableFourierPrior` holds `orf_cholesky`,
  `orf_logdet` and the `spectrum(params)` callable.
  `SeparableFourierPrior.build(orf, spectrum)` raises
  `numpy.linalg.LinAlgError` unless `orf` is symmetric positive definite;
  `makeglobalgp_fourier` catches that and attaches nothing.
- `structured.separable_contrib(c, phi, orf_cholesky, orf_logdet)` is the
  log-density of the `(npsr, k)` coefficients.
- `metamath.CompoundGP._build_mixed_logprior` picks, per dense GP: the
  separable node if `gp.separable_prior` is set; else, when the GP carries an
  analytic `(inverse, logabsdet)` (`gp.Phi_inv` or `gp.Phi.inv`),
  `inverse_coefficient_logprior`, which does not factorize $\Phi$; else
  `dense_coefficient_logprior` (one LU factorization).
- Tests: `tests/metamatrix/test_structured_prior.py` (separable against the
  dense log-prior, factory attachment rules, node selection, the LU and
  analytic-inverse priors against the dense reference, `clogL` with and
  without the tag).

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
| Dual backends | Both `matrix` and `metamath` selectable; default `matrix`. Metamath is opt-in via `ds.config(kernels="metamath")`. |
| `cglogL` | Not covered by the parity tests. It needs the optional `jaxopt` and `matfree` packages, which are not declared dependencies, and on the metamath path it does not support a `globalgp`. Do not rely on it. |
| `globalgp` without `commongp` | `ArrayLikelihood` raises `NotImplementedError`. |
| `reference=`, `clogl_form=` | Arguments of the metamath `ArrayLikelihood` only; `likelihood.py` has neither. |

## Quick reference

```python
import discovery as ds

ds.config()                          # 'matrix'
ds.config(kernels='matrix')          # legacy path (default)
ds.config(kernels='metamath')        # graph path (opt-in)

al = ds.ArrayLikelihood(
    psls,
    commongp=commongp,
    globalgp=globalgp,
    transform=None,
    decenter=False,
    extsignals=None,
    reference=None,                  # metamath only: float32 ref+delta
    clogl_form="auto",               # metamath only: "auto" | "cross" | "residual"
)

al.logL / al.clogL / al.conditional
al.clogl_form_resolved               # metamath only
pl.summary()
```

For architecture, parity design, graph house rules, and how to extend metamath,
continue with the [Metamatrix developer guide](metamatrix_dev).
