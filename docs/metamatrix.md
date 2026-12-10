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
