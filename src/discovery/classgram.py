"""Class-quantized white-noise Gram for coefficient transports.

For a basis W (n_toa, k), a residual r0 (n_toa,) and a white-noise kernel

    N(params) = diag(d(params)) + U diag(lam(params)) U^T    (U column-disjoint)

`ClassGram` bakes, at reference parameters params0, the exact Gram and
projection of the class-quantized kernel N^ = diag(d^) + U diag(lam) U^T,

    d^_i = d_i(params0) / omega_m(params),
    omega_m = sum_{i in m} 1/d_i(params) / sum_{i in m} 1/d_i(params0),

for the TOAs i of a class m: per backend, a bin of log10 toaerr^2 holding at
least `dense_threshold` TOAs. Every other TOA is a dense row with d^_i = d_i.

G^ = W^T N^^-1 W equals W^T N^-1 W at params0 and under any per-backend EFAC
move, and is a Gram matrix (PSD) for all params. Dense rows and ECORR (per
epoch Sherman-Morrison on d^) enter exactly; the one approximation is that
the TOAs of a class share a precision ratio. Per evaluation the cost is
O(n_toa) scalars and (n_class + n_dense + n_epoch) k^2.

Pure array code: NumPy at bake, NumPy or jax.numpy (`xp`) at evaluation.
"""
from dataclasses import dataclass

import numpy as np

from . import metamath
from . import utils as kh
from . import _kernels


@dataclass(frozen=True)
class MeasurementStructure:
    """The (d, U, lam) view of a white-noise kernel."""
    diag: object            # callable params -> (n_toa,) variance, with .params
    epoch: np.ndarray       # (n_toa,) ECORR epoch of each TOA, or -1
    weight: np.ndarray      # (n_toa,) entry of U (0 outside any epoch)
    n_epoch: int
    ecorr: object = None    # callable params -> (n_epoch,) variance, or None

    @property
    def params(self):
        return sorted({*self.diag.params, *getattr(self.ecorr, 'params', [])})


def _as_callable(x):
    const, fn = metamath._materialize(x)

    def f(params):
        return const if fn is None else fn(params=params)
    f.params = list(getattr(fn, 'params', []))
    return f


def measurement_structure(kernel, params0):
    """Structure of a diagonal `NoiseMatrix` or a `NoiseMatrixSM`. Any other
    kernel (a Woodbury stack, a dense matrix) is not white noise and raises
    TypeError; see `white_noise_kernel`."""
    if isinstance(kernel, metamath.NoiseMatrixSM):
        F = np.asarray(kernel.F, dtype=np.float64)
        nnz = np.count_nonzero(F, axis=1)
        if nnz.max(initial=0) > 1:
            raise ValueError("classgram: the ECORR exposure matrix is not "
                             "column-disjoint (a TOA lies in several epochs)")
        epoch = np.where(nnz == 1, np.argmax(F != 0.0, axis=1), -1)
        weight = np.where(nnz == 1, F[np.arange(len(F)), epoch], 0.0)
        return MeasurementStructure(_as_callable(kernel.N), epoch, weight,
                                    F.shape[1], _as_callable(kernel.P))
    if isinstance(kernel, metamath.NoiseMatrix):
        diag = _as_callable(kernel.N)
        n = np.shape(diag(params0))
        if len(n) == 1:
            return MeasurementStructure(diag, np.full(n, -1), np.zeros(n), 0)
    raise TypeError(
        f"classgram: a {type(kernel).__name__} is not a white-noise kernel; "
        f"pass a diagonal NoiseMatrix or a NoiseMatrixSM "
        f"(PulsarLikelihood.white_noise_kernel)")


def _is_ecorr_basis(F):
    F = np.asarray(F)
    return (F.ndim == 2 and F.dtype != object
            and bool(np.all((F == 0.0) | (F == 1.0)))
            and bool(np.all(np.count_nonzero(F, axis=1) <= 1)))


def white_noise_kernel(likelihood):
    """The white-noise kernel of a PulsarLikelihood: its measurement kernel,
    with a fixed ECORR GP (`makegp_ecorr(psr, noisedict)`) folded into
    Sherman-Morrison form.

    A variable ECORR GP is not folded in: its amplitudes are sampled
    coefficients, so it is a transport block. Free ECORR hyperparameters with
    marginalized amplitudes are `makenoise_measurement(..., ecorr=True)`.
    """
    kernels = [s for s in likelihood.signals if isinstance(s, kh.Kernel)]
    if len(kernels) != 1 or not isinstance(
            kernels[0], (metamath.NoiseMatrix, metamath.NoiseMatrixSM)):
        raise TypeError("white_noise_kernel: expected one metamath "
                        "measurement-noise kernel among the signals")
    kernel = kernels[0]
    ecorrs = [s for s in likelihood.signals
              if isinstance(s, kh.ConstantGP) and _is_ecorr_basis(s.F)]
    if not ecorrs:
        return kernel
    if len(ecorrs) > 1 or isinstance(kernel, metamath.NoiseMatrixSM):
        raise ValueError("white_noise_kernel: more than one ECORR component")
    folded = _kernels.NoiseMatrixSM(kernel.N, np.asarray(ecorrs[0].F),
                                    ecorrs[0].Phi.N)
    folded.measurement = {**getattr(kernel, 'measurement', {}), 'ecorr': True}
    return folded


def build_layout(struct, params0, toaerrs, *, sigma_bin_dex=0.2,
                 dense_threshold=16):
    """Class id of every TOA, or -1 for a dense row.

    TOAs whose variance responds to the same parameters form a backend. Each
    backend is cut into bins of width `sigma_bin_dex` in log10 toaerr^2, and a
    bin holding at least `dense_threshold` TOAs becomes a class."""
    toaerrs = np.asarray(toaerrs, dtype=np.float64)
    if toaerrs.shape != struct.epoch.shape:
        raise ValueError(f"classgram: toaerrs has shape {toaerrs.shape}; "
                         f"expected {struct.epoch.shape}")
    if not (np.all(np.isfinite(toaerrs)) and np.all(toaerrs > 0.0)):
        raise ValueError("classgram: toaerrs must be finite and positive")
    if not (sigma_bin_dex > 0.0 and dense_threshold >= 1):
        raise ValueError("classgram: sigma_bin_dex must be positive and "
                         "dense_threshold at least 1")

    d0 = np.asarray(struct.diag(params0))
    responds = np.zeros((len(toaerrs), len(struct.diag.params)), dtype=bool)
    for j, name in enumerate(struct.diag.params):
        v = float(params0[name])
        bumped = {**params0, name: v + 1e-3 * (abs(v) or 1.0)}
        responds[:, j] = np.asarray(struct.diag(bumped)) != d0
    _, backend = np.unique(responds, axis=0, return_inverse=True)
    backend = backend.reshape(-1)

    toa_class, n_class = np.full(len(toaerrs), -1), 0
    l10 = np.log10(toaerrs ** 2)
    for g in range(backend.max(initial=-1) + 1):
        rows = np.flatnonzero(backend == g)
        bins = np.floor((l10[rows] - l10[rows].min()) / sigma_bin_dex)
        for b in np.unique(bins):
            sel = rows[bins == b]
            if sel.size >= dense_threshold:
                toa_class[sel] = n_class
                n_class += 1
    return toa_class


def _segment_sum(values, segment, n, xp):
    out = xp.zeros((n,) + values.shape[1:], dtype=values.dtype)
    if xp is np:
        np.add.at(out, segment, values)
        return out
    return out.at[segment].add(values)


class ClassGram:
    """Baked tables for (G^, b^) = (W^T N^^-1 W, W^T N^^-1 r0); see the
    module docstring. `toa_class` is a `build_layout` result.

    Per evaluation, with p = 1 / d(params):

        G_d = sum_m omega_m A_m + W_d^T diag(p_d) W_d
        Y_e = sum_{i in e} u_i p^_i W_i,   t_e = sum_{i in e} u_i^2 p^_i
        G^  = G_d - Y^T diag(1 / (1/lam + t)) Y

    and likewise b^. A_m, and the parts of Y_e and t_e from class TOAs, are
    baked per class and scale with omega_m.
    """

    def __init__(self, W, r0, struct, params0, toa_class):
        W = np.asarray(W, dtype=np.float64)
        r0 = np.asarray(r0, dtype=np.float64)
        p0 = 1.0 / np.asarray(struct.diag(params0), dtype=np.float64)
        if not (np.all(np.isfinite(p0)) and np.all(p0 > 0.0)):
            raise ValueError("classgram: the reference noise diagonal must "
                             "be finite and positive")
        self.struct = struct
        self.params0 = {name: float(params0[name]) for name in struct.params}
        self.n_class = M = int(toa_class.max(initial=-1)) + 1
        self.n_epoch = E = struct.n_epoch

        self._rows = rows = np.flatnonzero(toa_class >= 0)
        self._cls = cls = toa_class[rows]
        self._psum0 = _segment_sum(p0[rows], cls, M, np)
        Wp = W * p0[:, None]
        self._A = np.array([W[toa_class == m].T @ Wp[toa_class == m]
                            for m in range(M)]).reshape((M,) + 2 * W.shape[1:])
        self._a = _segment_sum(Wp[rows] * r0[rows, None], cls, M, np)

        self._dense = dense = np.flatnonzero(toa_class < 0)
        self._Wd, self._rd = W[dense], r0[dense]
        if not E:
            return

        # class TOAs in epochs: tables over (epoch, slot), where the slots of
        # an epoch enumerate the classes present in it
        u = struct.weight
        rows = np.flatnonzero((struct.epoch >= 0) & (toa_class >= 0))
        pairs, pair = np.unique(
            np.stack([struct.epoch[rows], toa_class[rows]], axis=1),
            axis=0, return_inverse=True)
        slot = np.arange(len(pairs)) - np.searchsorted(pairs[:, 0], pairs[:, 0])
        at = (pairs[pair.reshape(-1), 0], slot[pair.reshape(-1)])
        shape = (E, slot.max(initial=-1) + 1)
        self._slot_cls = np.zeros(shape, dtype=np.int64)
        self._slot_cls[pairs[:, 0], slot] = pairs[:, 1]
        up = (u * p0)[rows]
        self._T0, self._V0 = np.zeros(shape), np.zeros(shape)
        self._Y0 = np.zeros(shape + W.shape[1:])
        np.add.at(self._T0, at, u[rows] * up)
        np.add.at(self._V0, at, up * r0[rows])
        np.add.at(self._Y0, at, up[:, None] * W[rows])

        # dense TOAs in epochs
        self._erows = rows = np.flatnonzero((struct.epoch >= 0) & (toa_class < 0))
        self._eseg, self._eu = struct.epoch[rows], u[rows]
        self._eW, self._er = W[rows], r0[rows]

    @property
    def n_dense(self):
        return self._dense.size

    def gram(self, params, xp=np):
        """(G^ (k, k), b^ (k,)) at `params`."""
        p = 1.0 / xp.asarray(self.struct.diag(params))
        omega = (_segment_sum(p[self._rows], self._cls, self.n_class, xp)
                 / xp.asarray(self._psum0))
        pd, Wd = p[self._dense], xp.asarray(self._Wd)
        G = xp.einsum("m,mij->ij", omega, xp.asarray(self._A)) + Wd.T @ (pd[:, None] * Wd)
        b = omega @ xp.asarray(self._a) + Wd.T @ (pd * xp.asarray(self._rd))
        if self.n_epoch:
            E, om = self.n_epoch, omega[self._slot_cls]
            up = xp.asarray(self._eu) * p[self._erows]
            t = (xp.sum(om * xp.asarray(self._T0), axis=1)
                 + _segment_sum(xp.asarray(self._eu) * up, self._eseg, E, xp))
            v = (xp.sum(om * xp.asarray(self._V0), axis=1)
                 + _segment_sum(up * xp.asarray(self._er), self._eseg, E, xp))
            Y = (xp.einsum("ej,ejk->ek", om, xp.asarray(self._Y0))
                 + _segment_sum(up[:, None] * xp.asarray(self._eW), self._eseg, E, xp))
            S = 1.0 / (1.0 / xp.asarray(self.struct.ecorr(params)) + t)
            G = G - Y.T @ (S[:, None] * Y)
            b = b - Y.T @ (S * v)
        return 0.5 * (G + G.T), b
