"""Graph-consistent transport: decentering as a free-standing reparam object.

Like `likelihood_metamath.py` this is a *boundary module*: it may call
`metamatrix.func` at construction time to bake constants, and the object it
returns enters a graph only through the reparam contract
`rp(params, c) -> (c_out, ldJ)` with `rp.params`. Kernel methods in
`metamath.py` stay graph-pure.

Per pulsar, given blocks b = 1..B with constant bases W_b (n_toa, k_b) and
live conditioner precisions p_b(params) (k_b,), a frozen reference noise N0,
and an optional reference residual r0:

    W  = [W_1 | ... | W_B]                        (n_toa, k)
    G0 = W^T N0^-1 W                              baked once
    b0 = W^T N0^-1 r0                             baked, or live in r(theta)
    A(params) = G0 + diag(p(params)) = L L^T
    q   = mu + L^-T xi
    mu  = A^-1 b0                                 0 if origin="zero"
    ldJ = -sum_i log L_ii                         log|dq/dxi|

`origin` only chooses the point the map whitens about: the conditional mode
`A^-1 b0`, or zero (the prior mean). Either way the map is the non-centered
one. mu is a translation and never enters ldJ. When the reference residual
depends on parameters, b0 is `W^T N0^-1 r(theta)` at apply time and only
`N0^-1 W` is baked; a parameter-free residual function is folded and baked
like an array. For any positive-definite A(params) the map is a bijection
with a tracked Jacobian, so the transformed density is exact however well A
approximates the posterior precision.

Failure semantics: construction raises, `validate` raises, and `apply` is
NaN-propagating JAX.
"""
from dataclasses import dataclass, replace

import numpy as np

from . import metamatrix
from . import metamath
from . import classgram
from . import utils as kh
from . import _kernels


#: Where the affine map's origin sits. See the module docstring.
ORIGINS = ("conditional_mode", "zero")

# Relative tolerance on lambda_min(G0) / lambda_max(G0). A float64 bake of a
# rank-deficient Gram sits at ~1e-14; a float32 bake at ~1e-5.
_G0_PSD_RTOL = 1e-9


def _as_bake(a):
    return kh.jnp.asarray(a, dtype=kh.bake_dtype())


# --------------------------------------------------------------------------
# blocks
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TransportBlock:
    """One basis block of a transport. Construct via the adapters below."""
    name: str                       # display name, e.g. 'rednoise'
    F: object                       # (n_toa, k_b) constant ndarray
    index: dict                     # {coefficient name: slice(0, k_b)}
    conditioner_precision: object   # callable params -> (k_b,), with .params
    conditioner_kind: str = "exact_diagonal"   # or "curn_inverse_marginal"


@dataclass(frozen=True)
class _InversePhi:
    """Conditioner precision read from a GP prior `getN(params)`.

    A diagonal prior gives `1 / Phi`. A dense global prior (`npsr` set) gives
    the reciprocal of its diagonal as (npsr, k). A flat 1-D global prior of
    length ``npsr * k`` (``makegp_fourier_allpsr``) is reshaped to (npsr, k)
    first; ``jnp.diag`` on that vector would build an ``(npsr*k, npsr*k)``
    matrix. `slot` selects one pulsar's row. Rows that differ only in `slot`
    share one source, which lets `ArrayTransport` evaluate the prior once for
    all pulsars. A `separable` prior supplies the same (npsr, k) array without
    the dense `getN`.
    """
    getN: object
    npsr: int = None
    slot: int = None
    separable: object = None

    @property
    def params(self):
        return list(getattr(self.separable or self.getN, 'params', []))

    def __call__(self, params):
        if self.separable is not None:
            P = self.separable.marginal_precision(params)
            return P if self.slot is None else P[self.slot]
        # The reciprocal is taken in the bake dtype: a float32 reciprocal of a
        # (1 ns)^2-scale variance is quantized, and its second derivative
        # (phi**-3) overflows.
        N = _as_bake(self.getN(params))
        if self.npsr is not None:
            if N.ndim == 1:
                N = N.reshape((self.npsr, -1))
            else:
                N = kh.jnp.diag(N).reshape((self.npsr, -1))
        return N ** -1 if self.slot is None else N[self.slot] ** -1


def _validate_columns(name, F):
    F = np.asarray(F, dtype=np.float64)
    if F.ndim != 2 or F.shape[1] == 0:
        raise ValueError(f"transport block '{name}': basis must be a 2-D "
                         f"array with at least one column, got shape {F.shape}")
    norms = np.sqrt((F ** 2).sum(axis=0))
    bad = np.flatnonzero(~np.isfinite(norms) | (norms == 0.0))
    if bad.size:
        raise ValueError(
            f"transport block '{name}' has {bad.size} zero or non-finite "
            f"column(s) at indices {bad.tolist()}; every transport column "
            f"must be a finite, nonzero basis vector.")
    return F


def _eval_basis(F):
    """Materialize a constant basis; a graph-valued basis must be
    parameter-free."""
    if isinstance(F, dict):
        f = metamatrix.func(F)
        if f.params:
            raise ValueError(
                f"transport bases must be constant; this basis graph depends "
                f"on parameters {f.params}. Materialize it at reference "
                f"values before building the transport.")
        return np.asarray(f(params={}))
    return np.asarray(F)


def _single_key_index(index, psr_slot, width, name):
    """The one coefficient key of pulsar `psr_slot` in a GP index, localized
    to slice(0, width).

    A per-pulsar GP has a one-entry dict (psr_slot=None); a commongp/globalgp
    has a flat dict with one entry per pulsar; a CompoundGP has a list of
    per-pulsar dicts.
    """
    if isinstance(index, list) or psr_slot is not None:
        entries = (index if isinstance(index, list)
                   else [{key: sli} for key, sli in index.items()])
        if psr_slot is None or not 0 <= psr_slot < len(entries):
            raise ValueError(
                f"transport block '{name}': psr_slot={psr_slot!r} does not "
                f"select one of {len(entries)} pulsar index entries.")
        index = entries[psr_slot]
    if len(index) != 1:
        raise ValueError(
            f"transport block '{name}': index has {len(index)} keys; a block "
            f"carries one coefficient key (pass psr_slot to select a pulsar).")
    (key, sli), = index.items()
    if sli.stop - sli.start != width:
        raise ValueError(
            f"transport block '{name}': coefficient slice for '{key}' has "
            f"width {sli.stop - sli.start}, but the basis has {width} columns.")
    return {key: slice(0, width)}


def gp_block(gp, psr_slot=None):
    """Adapt a discovery GP with a diagonal prior to a TransportBlock.

    - per-pulsar GP (makegp_fourier): psr_slot=None; Phi.getN(params) is (k,).
    - commongp (makecommongp_fourier): psr_slot=i; gp.F is a tuple of
      per-pulsar bases and Phi.getN(params) is (npsr, k), of which row i is
      this pulsar's.
    """
    name = getattr(gp, 'gpname', 'gp')
    F = _validate_columns(
        name, _eval_basis(gp.F if psr_slot is None else gp.F[psr_slot]))
    return TransportBlock(name, F,
                          _single_key_index(gp.index, psr_slot, F.shape[1], name),
                          _InversePhi(gp.Phi.getN, slot=psr_slot))


def array_block(F, index, conditioner_precision, name="external"):
    """Adapt a plain constant basis (e.g. a design matrix) to a TransportBlock.

    `index` is `{coefficient name: slice(0, k)}`. `conditioner_precision` is
    the prior precision of the coefficients: a scalar, a (k,) vector, or a
    callable `params -> (k,)` with `.params`.
    """
    F = _validate_columns(name, _eval_basis(F))
    if not callable(conditioner_precision):
        constant = _as_bake(np.broadcast_to(conditioner_precision, F.shape[1:]))

        def conditioner_precision(params):
            return constant
        conditioner_precision.params = []
    return TransportBlock(name, F,
                          _single_key_index(index, None, F.shape[1], name),
                          conditioner_precision)


def globalgp_curn_block(globalgp, psr_slot, npsr):
    """Per-pulsar conditioner view of a dense global GP: the reciprocal of the
    diagonal of Phi, i.e. its uncorrelated (CURN) part.

    This is an inverse marginal variance, not the dense prior precision. The
    exact dense prior stays in the likelihood; the view only conditions the
    transport.
    """
    if npsr != len(globalgp.Fs) or npsr != len(globalgp.index):
        raise ValueError(
            f"globalgp_curn_block: npsr={npsr}, but the global GP has "
            f"{len(globalgp.Fs)} bases and {len(globalgp.index)} index entries")
    if not 0 <= psr_slot < npsr:
        raise ValueError(
            f"globalgp_curn_block: psr_slot={psr_slot} out of range "
            f"for npsr={npsr}")
    name = getattr(globalgp, 'gpname', 'gw')
    F = _validate_columns(name, _eval_basis(globalgp.Fs[psr_slot]))
    return TransportBlock(name, F,
                          _single_key_index(globalgp.index, psr_slot,
                                            F.shape[1], name),
                          _InversePhi(globalgp.Phi.getN, npsr=npsr, slot=psr_slot,
                                      separable=getattr(globalgp, 'separable_prior', None)),
                          conditioner_kind="curn_inverse_marginal")


# --------------------------------------------------------------------------
# reference noise
# --------------------------------------------------------------------------

class _FrozenSolve:
    """Reference-noise operator: solve(rhs) -> (N0^-1 rhs, logdet), with no
    free parameters, and diagonal() -> diag(N0) where the kernel allows."""
    def __init__(self, solve, description, diagonal=None):
        self.solve, self.description = solve, description
        self.diagonal = diagonal


def _kernel_diagonal(kernel, params):
    """diag of a kernel's covariance at `params`, for a NoiseMatrix, a
    NoiseMatrixSM, or a Woodbury stack of GPs on either."""
    def value(x):
        const, fn = metamath._materialize(x)
        return np.asarray(const if fn is None else fn(params=params),
                          dtype=np.float64)

    if isinstance(kernel, metamath.NoiseMatrix):
        N = value(kernel.N)
        return N if N.ndim == 1 else np.diag(N)
    if isinstance(kernel, metamath.NoiseMatrixSM):
        return value(kernel.N) + value(kernel.F) ** 2 @ value(kernel.P)
    if (isinstance(kernel, metamath.WoodburyKernel)
            and isinstance(kernel.P, metamath.NoiseMatrix)):
        F, P = value(kernel.F), value(kernel.P.N)
        FP = F * P if P.ndim == 1 else F @ P
        return _kernel_diagonal(kernel.N, params) + (FP * F).sum(axis=1)
    raise NotImplementedError(
        f"the covariance diagonal is not implemented for a "
        f"{type(kernel).__name__}")


def reference_noise(psr):
    """Diagonal TOA-error reference N0 = diag(toaerrs**2): EFAC=1, no
    EQUAD/ECORR. Depends on no parameters."""
    n0 = np.asarray(psr.toaerrs, dtype=np.float64) ** 2
    f = metamatrix.func(metamath.NoiseMatrix(kh.jnparray(n0)).make_solve,
                        working=kh.bake_dtype())
    return _FrozenSolve(lambda rhs: f(rhs, params={}),
                        f"toaerrs diagonal ({psr.name})", lambda: n0)


def reference_noise_frozen(kernel, params0, description=None):
    """Freeze a metamath kernel's solve at the reference parameters `params0`
    (e.g. a noisedict), which must pin every parameter of the kernel. Works
    for any kernel, including Sherman-Morrison ECORR and Woodbury stacks."""
    params0 = dict(params0)     # snapshot: later caller mutation cannot alter N0
    make_solve = getattr(kernel, 'make_solve', None)
    if not isinstance(make_solve, dict):
        raise TypeError(
            f"reference_noise_frozen: expected a metamath kernel exposing "
            f"make_solve as a graph, got {type(kernel).__name__}; build the "
            f"model under discovery.config(kernels='metamath').")
    f = metamatrix.func(make_solve, working=kh.bake_dtype())
    missing = [p for p in f.params if p not in params0]
    if missing:
        raise ValueError(f"reference_noise_frozen: params0 is missing "
                         f"{missing}; a frozen reference must pin every "
                         f"parameter of the kernel it freezes.")
    return _FrozenSolve(lambda rhs: f(rhs, params=params0),
                        description or f"frozen kernel at {sorted(params0)}",
                        lambda: _kernel_diagonal(kernel, params0))


class ClassTracking(_FrozenSolve):
    """Reference noise frozen at `params0` whose Gram also follows the
    white-noise parameters. Build it with `class_tracking`."""
    def __init__(self, solve, description, diagonal, struct, params0,
                 toa_class, validate):
        super().__init__(solve, description, diagonal)
        self._layout = struct, params0, toa_class
        self._validate = validate

    def bake(self, W, r0):
        """The `classgram.ClassGram` of the basis W and the residual r0."""
        struct, params0, toa_class = self._layout
        gram = classgram.ClassGram(W, r0, struct, params0, toa_class)
        if self._validate:
            N0mW = np.asarray(self.solve(_as_bake(W))[0], dtype=np.float64)
            for got, exact in zip(gram.gram(params0), (W.T @ N0mW, N0mW.T @ r0)):
                if not np.allclose(got, exact, rtol=0.0,
                                   atol=1e-9 * np.abs(exact).max()):
                    raise ValueError(
                        f"class_tracking: the class Gram does not reproduce "
                        f"the kernel at params0 ({self.description})")
        return gram


def class_tracking(kernel, params0, *, toaerrs, sigma_bin_dex=0.2,
                   dense_threshold=16, validate=True, description=None):
    """Reference noise that follows the white-noise parameters.

    As `reference_noise_frozen(kernel, params0)`, but the transport's Gram
    and projection become those of a class-quantized copy of `kernel` (see
    `classgram`): exact at `params0` and under EFAC moves, exact in ECORR, and
    positive semi-definite everywhere. EQUAD is followed to the spread of
    `toaerrs` inside a class.

    `kernel` is a white-noise kernel (`PulsarLikelihood.white_noise_kernel`)
    and `params0` pins all of its parameters. Per backend, TOAs are binned in
    log10 toaerr^2 with width `sigma_bin_dex`; a bin of at least
    `dense_threshold` TOAs shares one precision ratio, and every other TOA is
    kept exactly. `validate` checks the class Gram against the kernel at
    `params0` when a transport is built.
    """
    params0 = dict(params0)
    frozen = reference_noise_frozen(kernel, params0)
    struct = classgram.measurement_structure(kernel, params0)
    toa_class = classgram.build_layout(
        struct, params0, toaerrs, sigma_bin_dex=sigma_bin_dex,
        dense_threshold=dense_threshold)
    description = description or (
        f"class-tracked white noise at {sorted(params0)} "
        f"({toa_class.max(initial=-1) + 1} classes, "
        f"{np.count_nonzero(toa_class < 0)} dense TOAs, "
        f"{struct.n_epoch} epochs)")
    return ClassTracking(frozen.solve, description, frozen.diagonal,
                         struct, params0, toa_class, validate)


def _require_psd_gram(G0, description):
    """G0 = W^T N0^-1 W is a Gram matrix and must be PSD up to roundoff.

    A materially negative eigenvalue means the reference-noise solve was not
    accurate enough (e.g. a float32 solve through the timing-model Woodbury).
    A = G0 + diag(p) would then go indefinite for legal hyperparameters and
    evaluate to NaN, so it is diagnosed here."""
    lam = np.linalg.eigvalsh(G0)
    scale = max(float(np.max(np.abs(lam))), np.finfo(np.float64).tiny)
    if lam[0] < -_G0_PSD_RTOL * scale:
        raise ValueError(
            f"transport: baked Gram W^T N0^-1 W is indefinite "
            f"(lambda_min={lam[0]:.3e}, lambda_max={lam[-1]:.3e}); the "
            f"reference-noise solve ({description}) is not accurate enough "
            f"to bake from. Bake in float64 (see utils.bake_dtype()).")


# --------------------------------------------------------------------------
# transports
# --------------------------------------------------------------------------

class _Reparam:
    def as_reparam(self):
        """The metamath reparam contract: rp(params, c) -> (c_out, ldJ), with
        the true `.params`."""
        def rp(params, c):
            return self.apply(params, c)
        rp.params = list(self.params)
        return rp


def _resolve_residual(reference_residual):
    """Return `(const_array, None)` or `(None, fn)`.

    An array stays NumPy float64, so the baked `b0` is not rounded by JAX's
    default dtype. A callable or a metamath graph goes through
    `metamath._materialize`; `fn` has `.params` and is called as
    `fn(params=params)`. A parameter-free function is evaluated once and
    returned as a constant array.
    """
    if not callable(reference_residual) and not isinstance(reference_residual, dict):
        return np.asarray(reference_residual, dtype=np.float64), None
    const, fn = metamath._materialize(reference_residual)
    if fn is not None and not (getattr(fn, "params", None) or getattr(fn, "args", None)):
        return np.asarray(fn(params={}), dtype=np.float64), None
    if const is not None:
        return np.asarray(const, dtype=np.float64), None
    return None, fn


class Transport(_Reparam):
    """Per-pulsar frozen-reference transport  xi -> (q, ldJ).

    q = mu(params) + L(params)^-T xi,
    A(params) = G0 + diag(conditioner_precision(params)) = L L^T,
    ldJ = -sum(log diag L).

    `origin_extsignals` (a list of `utils.ExtSignal`, with `psr_slot` naming
    this pulsar's row) subtracts those deterministic signals from the
    reference residual, so mu follows their parameters; ldJ is unchanged.

    A reference residual that depends on parameters (a pulsar delay) is
    evaluated at apply time; only `N0^-1 W` is baked, in the bake dtype.
    A parameter-free residual function is folded to a constant and baked
    like an array. ldJ does not depend on the residual.

    `softclip` (`{block name: zmax}`) bounds mu on those blocks to
    `zmax * tanh(mu / zmax)`; like any translation it leaves ldJ unchanged.

    With a `class_tracking` reference noise, G0 and b0 are replaced at each
    evaluation by their class-quantized values at `params`.
    """

    _tracking = None

    def __init__(self, blocks, *, reference_noise, reference_residual=None,
                 origin="conditional_mode", origin_extsignals=None,
                 psr_slot=None, softclip=None):
        # The reference noise is already a frozen solve of the kernels this
        # model was built with (`reference_noise_frozen` type-checks that).
        # A process-global mode check here rejects a metamath decenter whose
        # clogL is first built, or rebuilt after a residual swap, once
        # discovery.config(kernels='matrix') has been called.
        if origin not in ORIGINS:
            raise ValueError(f"Transport: origin must be one of "
                             f"{list(ORIGINS)}; got {origin!r}")
        if origin == "zero" and origin_extsignals:
            raise ValueError(
                'origin_extsignals requires origin="conditional_mode": it '
                'moves the translation, which is zero under origin="zero"')
        if origin == "zero" and softclip:
            raise ValueError(
                'softclip requires origin="conditional_mode": it clamps the '
                'translation, which is zero under origin="zero"')
        self.origin = origin

        self.blocks = blocks = list(blocks)
        if not blocks:
            raise ValueError("Transport requires at least one block")
        ntoas = {b.F.shape[0] for b in blocks}
        if len(ntoas) != 1:
            raise ValueError(f"transport blocks disagree on n_toa: "
                             f"{sorted(ntoas)}")
        self._ntoa = ntoas.pop()

        # contiguous columns, one coefficient key per block
        self.index, column = {}, 0
        for b in blocks:
            k = b.F.shape[1]
            if len(b.index) != 1:
                raise ValueError(f"block '{b.name}': index must contain "
                                 f"exactly one coefficient key; got "
                                 f"{len(b.index)}")
            (key, sli), = b.index.items()
            if (sli.start, sli.stop) != (0, k):
                raise ValueError(f"block '{b.name}': index slice must be "
                                 f"localized to slice(0, {k}); got {sli}")
            if key in self.index:
                raise ValueError(f"duplicate coefficient key '{key}' across "
                                 f"transport blocks")
            self.index[key] = slice(column, column + k)
            column += k
        self.dimension = column

        # (block name, slice, zmax)
        slices = dict(zip((b.name for b in blocks), self.index.values()))
        if len(slices) != len(blocks):
            raise ValueError(f"duplicate block name among "
                             f"{[b.name for b in blocks]}")
        self._softclip = []
        for name, zmax in (softclip or {}).items():
            if name not in slices:
                raise ValueError(f"softclip names unknown block {name!r}; "
                                 f"blocks: {sorted(slices)}")
            if not zmax > 0.0:
                raise ValueError(f"softclip[{name!r}]={zmax!r} must be positive")
            self._softclip.append((name, slices[name], float(zmax)))

        # bake G0 (and b0, E0 below) once
        W = np.concatenate([np.asarray(b.F, dtype=np.float64) for b in blocks],
                           axis=1)
        self._W = _as_bake(W)
        self._reference_noise = reference_noise
        self._reference_description = reference_noise.description
        N0mW = np.asarray(reference_noise.solve(self._W)[0], dtype=np.float64)
        if not np.all(np.isfinite(N0mW)):
            raise ValueError(f"reference-noise solve produced non-finite "
                             f"values ({reference_noise.description})")
        G0 = W.T @ N0mW
        G0 = 0.5 * (G0 + G0.T)
        _require_psd_gram(G0, reference_noise.description)
        self._G0 = _as_bake(G0)

        self._b0 = None
        self._residual_fn = None
        if origin == "conditional_mode":
            if reference_residual is None:
                raise ValueError(
                    'origin="conditional_mode" requires reference_residual')
            r0, fn = _resolve_residual(reference_residual)
            if fn is None:
                if r0.shape != (self._ntoa,):
                    raise ValueError(f"reference_residual has shape {r0.shape}; "
                                     f"expected ({self._ntoa},)")
                self._b0 = _as_bake(N0mW.T @ r0)
            else:
                # N0^-1 W does not depend on the residual. TOA counts differ
                # across pulsars, so the operator stays per pulsar and the
                # residual is applied at `apply` time.
                self._residual_fn = fn
                self._N0mW = _as_bake(N0mW)

        if isinstance(reference_noise, ClassTracking):
            if origin_extsignals:
                raise NotImplementedError(
                    "class_tracking does not support origin_extsignals: "
                    "their products W^T N0^-1 Fext would stay frozen while "
                    "the projection of the residual follows the noise")
            if self._residual_fn is not None:
                raise NotImplementedError(
                    "class_tracking does not support a reference residual "
                    "that depends on parameters")
            self._tracking = reference_noise.bake(
                W, np.zeros(self._ntoa) if self._b0 is None else r0)

        # (E0, coeffs, slot, name) with E0 = W^T N0^-1 Fext, shape (k, k_ext)
        self._extsignals = []
        for es in origin_extsignals or []:
            slot = 0 if psr_slot is None and len(es.Fs) == 1 else psr_slot
            if slot is None or not 0 <= slot < len(es.Fs):
                raise ValueError(
                    f"origin_extsignals '{es.name}': psr_slot={psr_slot!r} "
                    f"does not select one of {len(es.Fs)} pulsar bases")
            Fext = np.asarray(es.Fs[slot], dtype=np.float64)
            if Fext.ndim != 2 or Fext.shape[0] != self._ntoa:
                raise ValueError(
                    f"origin_extsignals '{es.name}': Fs[{slot}] must be 2-D "
                    f"({self._ntoa}, k_ext); got shape {Fext.shape}")
            self._extsignals.append(
                (_as_bake(N0mW.T @ Fext), es.coeffs, slot, es.name))

        self.params = sorted(set().union(
            *(b.conditioner_precision.params for b in blocks),
            *(coeffs.params for _, coeffs, _, _ in self._extsignals),
            getattr(self._residual_fn, "params", ()) or (),
            self._tracking.struct.params if self._tracking else []))

    def _precision(self, params):
        return kh.jnp.concatenate(
            [b.conditioner_precision(params) for b in self.blocks])

    def _system(self, params):
        G, b = self._G0, self._b0
        if self._tracking is not None:
            G, b = self._tracking.gram(params, kh.jnp)
        pinv = self._precision(params)
        i1, i2 = kh.jnp.diag_indices(self.dimension)
        return kh.jsp.linalg.cho_factor(G.at[i1, i2].add(pinv), lower=True), pinv, b

    def _factor(self, params):
        return self._system(params)[:2]

    def _origin_rhs(self, params, b0):
        """Right-hand side `W^T N0^-1 (r - F_ext c_ext)`, shape `(k,)`; `b0`
        is the constant-residual term from `_system`."""
        if self._residual_fn is None:
            rhs = b0
        else:
            rhs = self._N0mW.T @ kh.jnp.asarray(self._residual_fn(params=params))
        for E0, coeffs, slot, _ in self._extsignals:
            rhs = rhs - E0 @ kh.jnp.asarray(coeffs(params))[slot]
        return rhs

    def apply(self, params, xi):
        cf, _, b0 = self._system(params)
        q = kh.jsp.linalg.solve_triangular(cf[0], xi, trans=1, lower=cf[1])
        ldJ = -kh.jnp.sum(kh.jnp.log(kh.jnp.diag(cf[0])))
        if self.origin == "conditional_mode":
            mu = kh.jsp.linalg.cho_solve(cf, self._origin_rhs(params, b0))
            for _, sli, zmax in self._softclip:
                mu = mu.at[sli].set(zmax * kh.jnp.tanh(mu[sli] / zmax))
            q = q + mu
        return q, ldJ

    def split(self, q):
        """{coefficient key: q[slice]}, in self.index order."""
        return {key: q[sli] for key, sli in self.index.items()}

    def reference_noise_quadratic(self, vector):
        """vector^T N0^-1 vector under the frozen reference noise."""
        vector = _as_bake(vector)
        return float(vector @ self._reference_noise.solve(vector)[0])

    def reference_noise_standard_deviation(self):
        """sqrt(diag(N0)), per TOA."""
        return np.sqrt(self._reference_noise.diagonal())

    def validate(self, params):
        """Eager check that every conditioner precision is finite and
        non-negative and that A(params) is positive definite. No floor is
        applied. Returns `diagnostics(params)`."""
        for b in self.blocks:
            p = np.asarray(b.conditioner_precision(params))
            if p.shape != (b.F.shape[1],):
                raise ValueError(f"block '{b.name}': conditioner_precision "
                                 f"returned shape {p.shape}; expected "
                                 f"({b.F.shape[1]},)")
            bad = np.flatnonzero(~np.isfinite(p) | (p < 0.0))
            if bad.size:
                raise ValueError(
                    f"block '{b.name}': conditioner_precision has non-finite "
                    f"or negative entries at block-local indices "
                    f"{bad.tolist()}; fix the prior or remove the block.")
        diag = np.diag(np.asarray(self._factor(params)[0][0]))
        if not np.all(np.isfinite(diag) & (diag > 0.0)):
            raise ValueError(
                f"transport factorization is not positive definite at the "
                f"given params (min Cholesky diagonal {diag.min():.3e}): "
                f"a conditioned direction has no prior support or the basis "
                f"is degenerate. Blocks: "
                f"{[(b.name, b.F.shape[1]) for b in self.blocks]}")
        return self.diagnostics(params)

    def diagnostics(self, params=None, noise_solve=None):
        """Structural report; with `params`, eager numerical diagnostics too.

        `noise_solve` (a live noise solve; test-scale only) adds the extreme
        eigenvalues of the target precision in xi coordinates. With a CURN
        block they describe the conditioner only: a dense cross-pulsar prior
        cannot be represented per pulsar.
        """
        out = {
            "blocks": [
                {"name": b.name, "k": int(b.F.shape[1]),
                 "params": list(b.conditioner_precision.params),
                 "keys": list(b.index), "conditioner_kind": b.conditioner_kind}
                for b in self.blocks
            ],
            "dimension": self.dimension,
            "origin": self.origin,
            "reference_noise": self._reference_description,
        }
        if self._extsignals:
            out["origin_extsignals"] = [name for *_, name in self._extsignals]
        if self._softclip:
            out["softclip"] = {name: zmax for name, _, zmax in self._softclip}
        if self._tracking is not None:
            gram = self._tracking
            out["tracking"] = {
                "params": gram.struct.params, "params0": gram.params0,
                "n_classes": gram.n_class, "n_dense": gram.n_dense,
                "n_epoch": gram.n_epoch}
        if params is None:
            if noise_solve is not None:
                raise ValueError("diagnostics(noise_solve=...) requires params")
            return out

        cf, pinv = self._factor(params)
        p, L = np.asarray(pinv), np.tril(np.asarray(cf[0]))
        out.update(precision_min=float(p.min()), precision_max=float(p.max()),
                   chol_diag_min=float(np.diag(L).min()),
                   chol_diag_max=float(np.diag(L).max()))

        if noise_solve is not None:
            H = np.asarray(self._W).T @ np.asarray(noise_solve(self._W)[0]) + np.diag(p)
            Linv = np.linalg.inv(L)
            eig = np.linalg.eigvalsh(Linv @ H @ Linv.T)
            out.update(
                metric_kind=("conditioner" if any(
                    b.conditioner_kind == "curn_inverse_marginal"
                    for b in self.blocks) else "local_target"),
                metric_eig_min=float(eig[0]), metric_eig_max=float(eig[-1]))
        return out


class MarginalTransport(Transport):
    """Live-kernel transport of one block  xi -> (q, ldJ).

    As `Transport`, with the frozen N0 replaced by the covariance C(params)
    of `kernel`, a metamath Woodbury stack such as `PulsarLikelihood.N`:

        A(params) = W^T C^-1 W + diag(p(params)),   mu = A^-1 W^T C^-1 y.

    The GPs folded into `kernel` are thereby marginalized, and only the
    block's coefficients are transported. `y` is a fixed residual.
    """

    def __init__(self, kernel, y, block, *, origin="conditional_mode"):
        _kernels.require_metamath("MarginalTransport")

        if origin not in ORIGINS:
            raise ValueError(f"MarginalTransport: origin must be one of "
                             f"{list(ORIGINS)}; got {origin!r}")
        if not hasattr(kernel, "make_kernelsolve"):
            raise TypeError(
                f"MarginalTransport: expected a metamath Woodbury kernel "
                f"exposing make_kernelsolve, got {type(kernel).__name__}")
        y = np.asarray(y, dtype=np.float64)
        if y.shape != block.F.shape[:1]:
            raise ValueError(f"y has shape {y.shape}; expected "
                             f"{block.F.shape[:1]}")

        self.origin, self.blocks, self.index = origin, [block], dict(block.index)
        self.dimension = block.F.shape[1]
        self._W = _as_bake(block.F)
        self._kernel = kernel
        self._reference_description = "live_kernel"
        self._extsignals, self._softclip = [], []

        # params -> (W^T C^-1 y, W^T C^-1 W), and the live C^-1
        self._kernelsolve = kernel.make_kernelsolve(
            _as_bake(y), self._W, working=kh.bake_dtype())
        self._solve = metamatrix.func(kernel.make_solve, working=kh.bake_dtype())
        self.params = sorted({*self._kernelsolve.params,
                              *block.conditioner_precision.params})

    def _system(self, params):
        b, G = self._kernelsolve(params)
        pinv = self._precision(params)
        i1, i2 = kh.jnp.diag_indices(self.dimension)
        return kh.jsp.linalg.cho_factor(G.at[i1, i2].add(pinv), lower=True), pinv, b

    def apply(self, params, xi):
        cf, _, b = self._system(params)
        q = kh.jsp.linalg.solve_triangular(cf[0], xi, trans=1, lower=cf[1])
        ldJ = -kh.jnp.sum(kh.jnp.log(kh.jnp.diag(cf[0])))
        if self.origin == "conditional_mode":
            q = q + kh.jsp.linalg.cho_solve(cf, b)
        return q, ldJ

    def live_kernel_quadratic(self, params, vector):
        """vector^T C(params)^-1 vector under the live kernel."""
        vector = _as_bake(vector)
        return float(vector @ self._solve(vector, params=params)[0])

    def live_kernel_standard_deviation(self, params):
        """sqrt(diag(C(params))), per TOA."""
        return np.sqrt(_kernel_diagonal(self._kernel, params))


def marginal_transport(kernel, y, block, *, origin="conditional_mode"):
    """Build a `MarginalTransport`."""
    return MarginalTransport(kernel, y, block, origin=origin)


def _array_conditioner(transports):
    """Conditioner precision of all pulsars, `params -> (npsr, k)`.

    A block position whose per-pulsar precisions are rows 0..npsr-1 of one GP
    prior evaluates that prior once; any other is stacked pulsar by pulsar.
    """
    npsr = len(transports)

    def batch(rows):
        if (isinstance(rows[0], _InversePhi)
                and rows == [replace(rows[0], slot=i) for i in range(npsr)]):
            source = replace(rows[0], slot=None)
            return lambda params: source(params)[:npsr]
        return lambda params: kh.jnp.stack([row(params) for row in rows])

    if len({tuple(b.F.shape[1] for b in t.blocks) for t in transports}) == 1:
        batches = [batch([b.conditioner_precision for b in blocks])
                   for blocks in zip(*(t.blocks for t in transports))]
    else:                                   # pulsars differ in block layout
        batches = [batch([t._precision for t in transports])]

    def precision(params):
        return kh.jnp.concatenate([b(params) for b in batches], axis=1)
    return precision


def _batched_extsignals(transports):
    """Stack the per-pulsar ExtSignal origins into (E0, coeffs, name) with E0
    of shape (npsr, k, k_ext). Every pulsar must carry the same ExtSignals in
    the same order, each at psr_slot = its position."""
    per_psr = [t._extsignals for t in transports]
    if not any(per_psr):
        return []
    if not all(per_psr):
        raise ValueError("ArrayTransport requires all-or-none ExtSignal origins")
    if len({len(entries) for entries in per_psr}) != 1:
        raise ValueError("ArrayTransport: pulsars disagree on the number of "
                         "ExtSignals in origin_extsignals")
    batched = []
    for entries in zip(*per_psr):
        E0s, coeffs, slots, names = zip(*entries)
        if len(set(names)) != 1:
            raise ValueError(f"ArrayTransport ExtSignal names disagree: "
                             f"{list(names)}")
        if any(c is not coeffs[0] for c in coeffs):
            raise ValueError(
                f"ArrayTransport ExtSignal '{names[0]}': every pulsar must "
                f"use the same coeffs callable (pass the same ExtSignal to "
                f"each Transport)")
        if list(slots) != list(range(len(transports))):
            raise ValueError(
                f"ArrayTransport ExtSignal '{names[0]}' requires psr_slot=i "
                f"in pulsar order; got {list(slots)}")
        if len({E0.shape for E0 in E0s}) != 1:
            raise ValueError(
                f"ArrayTransport ExtSignal '{names[0]}': bases differ in "
                f"width across pulsars")
        batched.append((kh.jnparray(E0s), coeffs[0], names[0]))
    return batched


class ArrayTransport(_Reparam):
    """Per-pulsar transports behind one array reparam on (npsr, k)
    coefficients.

    The transports must have equal dimension k (the array coefficient
    contract is rectangular), a common origin, no softclip, and either no
    ExtSignal origins or the same ones on every pulsar. A `class_tracking`
    reference noise is not supported.
    """

    def __init__(self, transports):
        self.transports = transports = list(transports)
        if not transports:
            raise ValueError("ArrayTransport requires at least one Transport")
        dims = sorted({t.dimension for t in transports})
        if len(dims) != 1:
            raise ValueError(
                f"ArrayTransport requires equal per-pulsar dimension; got "
                f"{dims}. Use equal GP component counts across pulsars.")
        if len({t.origin for t in transports}) != 1:
            raise ValueError(
                "ArrayTransport requires all-or-none origin (a mixed origin "
                "would shift some pulsars and not others)")
        if any(t._softclip for t in transports):
            raise ValueError("ArrayTransport does not support softclip")
        if any(t._tracking for t in transports):
            raise NotImplementedError(
                "ArrayTransport does not support class_tracking")

        self.npsr, self.dimension = len(transports), dims[0]
        self.origin = transports[0].origin
        self.params = sorted(set().union(*(t.params for t in transports)))
        self._conditioner_precision = _array_conditioner(transports)
        self._extsignals = _batched_extsignals(transports)
        self._G0 = kh.jnparray([t._G0 for t in transports])
        # Constant rows are the baked b0. A live residual has a different
        # TOA count on every pulsar, so those rows are filled in `apply`.
        self._live = [i for i, t in enumerate(transports) if t._residual_fn is not None]
        if self.origin != "conditional_mode":
            self._b0 = None
        elif self._live:
            self._b0 = kh.jnparray([
                t._b0 if t._residual_fn is None else np.zeros(self.dimension)
                for t in transports])
        else:
            self._b0 = kh.jnparray([t._b0 for t in transports])

    def apply(self, params, c):
        if c.shape != (self.npsr, self.dimension):        # at trace time
            raise ValueError(
                f"ArrayTransport: coefficient array has shape {c.shape}; the "
                f"transport was built for ({self.npsr}, {self.dimension}).")
        i1, i2 = kh.jnp.diag_indices(self.dimension, ndim=2)
        cf = kh.jsp.linalg.cho_factor(
            self._G0.at[:, i1, i2].add(self._conditioner_precision(params)),
            lower=True)
        q = kh.jsp.linalg.solve_triangular(cf[0], c, trans=1, lower=cf[1])
        ldJ = -kh.jnp.logdet(cf[0][:, i1, i2])            # summed over pulsars
        if self._b0 is not None:
            rhs = self._b0
            for i in self._live:
                t = self.transports[i]
                rhs = rhs.at[i].set(
                    t._N0mW.T @ kh.jnp.asarray(t._residual_fn(params=params)))
            for E0, coeffs, _ in self._extsignals:
                rhs = rhs - kh.jnp.einsum("ijk,ik->ij", E0,
                                          kh.jnp.asarray(coeffs(params)))
            q = q + kh.jsp.linalg.cho_solve(cf, rhs)
        return q, ldJ

    def validate(self, params):
        """Validate every pulsar's transport and the ExtSignal coefficient
        shapes; returns the per-pulsar diagnostics."""
        out = [t.validate(params) for t in self.transports]
        for E0, coeffs, name in self._extsignals:
            shape = np.shape(coeffs(params))
            if shape != (self.npsr, E0.shape[-1]):
                raise ValueError(
                    f"ArrayTransport ExtSignal '{name}': coeffs(params) has "
                    f"shape {shape}; expected ({self.npsr}, {E0.shape[-1]})")
        return out

    def diagnostics(self, params=None, noise_solve=None):
        """Per-pulsar diagnostics; `noise_solve` is None or one live solve
        per pulsar."""
        solves = [None] * self.npsr if noise_solve is None else list(noise_solve)
        if len(solves) != self.npsr:
            raise ValueError(f"ArrayTransport diagnostics expected "
                             f"{self.npsr} noise solves; got {len(solves)}")
        out = {
            "per_pulsar": [t.diagnostics(params=params, noise_solve=s)
                           for t, s in zip(self.transports, solves)],
            "dimension": self.dimension,
            "npsr": self.npsr,
            "params": list(self.params),
        }
        if self._extsignals:
            out["origin_extsignals"] = [name for *_, name in self._extsignals]
        return out


def decenter(psls, commongp, globalgp=None, extsignals=None):
    """The `ArrayLikelihood(decenter=True)` transport, as an `ArrayTransport`.

    Per pulsar: one block per commongp (plus the CURN view of `globalgp`),
    the pulsar's own kernel `psl.N` frozen as reference noise, and the
    conditional mode given its residuals minus any `extsignals` as origin.
    A residual that depends on parameters (a pulsar delay) is evaluated at
    apply time, so the mean follows those parameters.

    A per-pulsar kernel with free parameters cannot be frozen and raises;
    build the ``Transport`` objects by hand with a pinned reference noise instead.
    """
    cgps = commongp if isinstance(commongp, list) else [commongp]
    npsr = len(psls)

    transports = []
    for i, psl in enumerate(psls):
        blocks = [gp_block(gp, psr_slot=i) for gp in cgps]
        if globalgp is not None:
            blocks.append(globalgp_curn_block(globalgp, i, npsr))
        transports.append(Transport(
            blocks,
            reference_noise=reference_noise_frozen(
                psl.N, {}, description=f"frozen per-pulsar kernel "
                                       f"({getattr(psl, 'name', i)})"),
            reference_residual=psl.y,
            origin_extsignals=extsignals, psr_slot=i))

    return ArrayTransport(transports)
