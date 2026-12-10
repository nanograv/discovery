"""White-noise tracking for transports: `discovery.classgram` and
`transport.class_tracking`.

Synthetic 240-TOA pulsar with three backends and three-TOA ECORR epochs,
checked against the kernel's own solve.
"""

import json
import types

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

import discovery as ds  # noqa: E402
from discovery import classgram  # noqa: E402
from discovery import metamath  # noqa: E402
from discovery import metamatrix  # noqa: E402
from discovery import transport as tr  # noqa: E402

N_TOA, K = 240, 5


@pytest.fixture(autouse=True)
def _metamath():
    ds.config(kernels="metamath")
    yield
    ds.config(kernels="matrix")


def _psr(seed=0):
    rng = np.random.default_rng(seed)
    return types.SimpleNamespace(
        name="J0000+0000",
        pos=np.array([1.0, 0.0, 0.0]),
        toas=np.repeat(53000.0 + 10.0 * np.arange(N_TOA // 3), 3)
        + rng.uniform(0.0, 0.03, N_TOA),
        toaerrs=1e-6 * 10.0 ** rng.uniform(-0.3, 0.3, N_TOA),
        residuals=1e-6 * rng.standard_normal(N_TOA),
        freqs=np.full(N_TOA, 1400.0),
        backend_flags=np.repeat(["a", "b", "c"], N_TOA // 3),
    )


def _params0(psr, ecorr=True):
    return {f"{psr.name}_{b}_{par}": value
            for b in "abc"
            for par, value in [("efac", 1.2), ("log10_t2equad", -6.5)]
            + ([("log10_ecorr", -6.3)] if ecorr else [])}


def _moved(params0, **shifts):
    """`params0` with each `suffix=shift` added, growing with the backend."""
    out = dict(params0)
    for suffix, shift in shifts.items():
        for j, name in enumerate(sorted(n for n in out if n.endswith(suffix))):
            out[name] += shift * (j + 1)
    return out


def _basis(seed=1):
    return np.random.default_rng(seed).standard_normal((N_TOA, K))


def _exact(kernel, W, r, params):
    NmW = np.asarray(metamatrix.func(kernel.make_solve)(jnp.asarray(W),
                                                        params=params)[0])
    return W.T @ NmW, NmW.T @ r


def _class_gram(psr, kernel, params0, W, **layout):
    struct = classgram.measurement_structure(kernel, params0)
    toa_class = classgram.build_layout(struct, params0, psr.toaerrs,
                                       dense_threshold=14, **layout)
    return classgram.ClassGram(W, psr.residuals, struct, params0, toa_class)


def _assert_gram(gram, kernel, W, r, params, xp=np):
    for got, exact in zip(gram.gram(params, xp), _exact(kernel, W, r, params)):
        np.testing.assert_allclose(got, exact, rtol=0,
                                   atol=1e-10 * np.abs(exact).max())


# --- classgram ---------------------------------------------------------------


@pytest.mark.parametrize("ecorr", [False, True])
def test_class_gram_is_exact_at_reference_and_under_efac_and_ecorr(ecorr):
    psr, W = _psr(), _basis()
    kernel = ds.makenoise_measurement(psr, {}, ecorr=ecorr)
    params0 = _params0(psr, ecorr)
    gram = _class_gram(psr, kernel, params0, W)
    assert gram.n_class > 0 and gram.n_dense > 0
    assert (gram.n_epoch > 0) == ecorr

    moved = _moved(params0, efac=0.3, log10_ecorr=0.4)
    for params in (params0, moved):
        _assert_gram(gram, kernel, W, psr.residuals, params)
    _assert_gram(gram, kernel, W, psr.residuals, moved, xp=jnp)


def test_class_gram_follows_equad_to_the_class_width():
    psr, W = _psr(), _basis()
    kernel = ds.makenoise_measurement(psr, {}, ecorr=True)
    params0 = _params0(psr)
    moved = _moved(params0, efac=0.3, log10_t2equad=0.3, log10_ecorr=0.4)
    G = _exact(kernel, W, psr.residuals, moved)[0]

    def metric_eigenvalues(chart):
        L = np.linalg.cholesky(chart)
        return np.linalg.eigvalsh(np.linalg.solve(L, np.linalg.solve(L, G).T))

    # every TOA of a class shares a precision ratio, which is off by at most
    # the 0.2 dex bin width; the frozen Gram is off by the whole move
    tracked = metric_eigenvalues(_class_gram(psr, kernel, params0, W).gram(moved)[0])
    frozen = metric_eigenvalues(_exact(kernel, W, psr.residuals, params0)[0])
    assert 10.0 ** -0.2 < tracked.min() and tracked.max() < 10.0 ** 0.2
    assert frozen.max() / frozen.min() > 2.0 * tracked.max() / tracked.min()

    # with no class at all, every TOA is exact
    dense = _class_gram(psr, kernel, params0, W, sigma_bin_dex=1e-6)
    assert dense.n_class == 0 and dense.n_dense == N_TOA
    _assert_gram(dense, kernel, W, psr.residuals, moved)
    _assert_gram(dense, kernel, W, psr.residuals, moved, xp=jnp)


def test_measurement_structure_refuses_a_non_white_kernel():
    psr = _psr()
    white = ds.makenoise_measurement(psr, _params0(psr))
    stack = metamath.WoodburyKernel(white, _basis(), metamath.NoiseMatrix1D(np.ones(K)))
    with pytest.raises(TypeError, match="not a white-noise kernel"):
        classgram.measurement_structure(stack, {})


# --- PulsarLikelihood.white_noise_kernel ---------------------------------------


def test_white_noise_kernel_folds_a_fixed_ecorr_gp():
    psr, W = _psr(), _basis()
    params0 = _params0(psr, ecorr=False)
    ecorr = {name: value for name, value in _params0(psr).items()
             if name.endswith("ecorr")}
    measurement = ds.makenoise_measurement(psr, {})

    psl = ds.PulsarLikelihood([psr.residuals, measurement])
    assert psl.white_noise_kernel is measurement
    np.testing.assert_array_equal(psl.measurement_toaerrs, psr.toaerrs)

    folded = ds.PulsarLikelihood(
        [psr.residuals, measurement, ds.makegp_ecorr(psr, ecorr)])
    kernel = folded.white_noise_kernel
    assert isinstance(kernel, metamath.NoiseMatrixSM)
    np.testing.assert_array_equal(folded.measurement_toaerrs, psr.toaerrs)
    sherman_morrison = ds.makenoise_measurement(psr, {}, ecorr=True)
    for got, exact in zip(
            _exact(kernel, W, psr.residuals, params0),
            _exact(sherman_morrison, W, psr.residuals, {**params0, **ecorr})):
        np.testing.assert_allclose(got, exact, rtol=1e-12)

    # a variable ECORR GP has sampled amplitudes: it is not white noise
    variable = ds.PulsarLikelihood(
        [psr.residuals, measurement, ds.makegp_ecorr(psr, {})])
    assert variable.white_noise_kernel is measurement


# --- transport.class_tracking ------------------------------------------------


def _transports(psr, kernel, params0, at, **kwargs):
    """A class-tracked transport baked at `params0` and a frozen one at `at`."""
    block = tr.array_block(_basis(), {"timing_z": slice(0, K)}, 1e10, name="timing")
    kwargs.setdefault("reference_residual", psr.residuals)
    tracked = tr.Transport(
        [block], reference_noise=tr.class_tracking(
            kernel, params0, toaerrs=psr.toaerrs, dense_threshold=14), **kwargs)
    frozen = tr.Transport(
        [block], reference_noise=tr.reference_noise_frozen(kernel, at), **kwargs)
    return tracked, frozen


@pytest.mark.parametrize("origin", tr.ORIGINS)
def test_tracked_transport_is_the_frozen_one_at_the_moved_noise(origin):
    psr = _psr()
    kernel = ds.makenoise_measurement(psr, {}, ecorr=True)
    params0 = _params0(psr)
    moved = _moved(params0, efac=0.3, log10_ecorr=0.4)
    xi = jnp.asarray(np.random.default_rng(2).standard_normal(K))

    for params in (params0, moved):
        tracked, frozen = _transports(psr, kernel, params0, params, origin=origin)
        assert isinstance(tracked._reference_noise, tr.ClassTracking)
        assert tracked.params == sorted(params0) and frozen.params == []
        tracked.validate(params)
        for apply in (tracked.apply, jax.jit(tracked.apply)):
            for got, exact in zip(apply(params, xi), frozen.apply(params, xi)):
                np.testing.assert_allclose(got, exact, rtol=1e-9)

    # the probes of the reference noise stay at params0
    v = psr.residuals
    assert tracked.reference_noise_quadratic(v) == pytest.approx(
        _transports(psr, kernel, params0, params0)[1].reference_noise_quadratic(v))


def test_tracking_under_a_float32_working_dtype():
    """The tracked Gram is float64 under `config(working=float32)` and equals
    the float64-config one; float32 parameter values only perturb it at
    float32 precision."""
    psr = _psr()
    params0 = _params0(psr)
    moved = _moved(params0, efac=0.3, log10_ecorr=0.4)
    xi = jnp.asarray(np.random.default_rng(2).standard_normal(K))

    def build():
        kernel = ds.makenoise_measurement(psr, {}, ecorr=True)
        tracked, frozen = _transports(psr, kernel, params0, moved)
        moved32 = {k: jnp.float32(v) for k, v in moved.items()}
        return (tracked._tracking.gram(moved, jnp), tracked.apply(moved, xi),
                frozen.apply(moved, xi), tracked.apply(moved32, xi))

    ref = build()
    ds.utils.config(backend="jax", factor="cholesky", working=jnp.float32)
    try:
        (G, b), (q, ldJ), exact, (q32, ldJ32) = build()
    finally:
        ds.utils.config(backend="jax", factor="cholesky")

    assert G.dtype == b.dtype == q.dtype == jnp.float64
    np.testing.assert_array_equal(G, ref[0][0])
    np.testing.assert_array_equal(q, ref[1][0])
    np.testing.assert_allclose(q, exact[0], rtol=1e-9)
    np.testing.assert_allclose(ldJ, exact[1], rtol=1e-9)
    np.testing.assert_allclose(q32, q, rtol=1e-5)
    np.testing.assert_allclose(ldJ32, ldJ, rtol=1e-5)


def test_diagnostics_report_the_tracking_and_its_bake_point():
    psr = _psr()
    kernel = ds.makenoise_measurement(psr, {}, ecorr=True)
    params0 = _params0(psr)
    moved = _moved(params0, efac=0.3)
    tracked, frozen = _transports(psr, kernel, params0, params0)

    assert "tracking" not in frozen.diagnostics()
    tracking = tracked.diagnostics()["tracking"]
    assert tracking == {
        "params": sorted(params0), "params0": params0,
        "n_classes": tracked._tracking.n_class,
        "n_dense": tracked._tracking.n_dense,
        "n_epoch": tracked._tracking.n_epoch}
    assert tracking["n_classes"] > 0 and tracking["n_dense"] > 0
    assert tracking["n_epoch"] > 0
    json.dumps(tracking)

    assert tracked.diagnostics() == _transports(
        psr, kernel, params0, params0)[0].diagnostics()
    assert tracked.diagnostics() != _transports(
        psr, kernel, moved, moved)[0].diagnostics()


def test_class_tracking_refusals():
    psr = _psr()
    kernel = ds.makenoise_measurement(psr, {})
    params0 = _params0(psr, ecorr=False)

    incomplete = dict(params0)
    incomplete.pop(f"{psr.name}_a_efac")
    with pytest.raises(ValueError, match="missing"):
        tr.class_tracking(kernel, incomplete, toaerrs=psr.toaerrs)
    with pytest.raises(ValueError, match="toaerrs has shape"):
        tr.class_tracking(kernel, params0, toaerrs=psr.toaerrs[:-1])

    ext = types.SimpleNamespace(
        name="cw", Fs=[np.ones((N_TOA, 1))],
        coeffs=types.SimpleNamespace(params=[]))
    with pytest.raises(NotImplementedError, match="origin_extsignals"):
        _transports(psr, kernel, params0, params0, origin_extsignals=[ext])

    def live(params):
        return jnp.asarray(psr.residuals) * params["scale"]
    live.params = ["scale"]
    with pytest.raises(NotImplementedError, match="depends on parameters"):
        _transports(psr, kernel, params0, params0, reference_residual=live)

    tracked, frozen = _transports(psr, kernel, params0, params0)
    with pytest.raises(NotImplementedError, match="class_tracking"):
        tr.ArrayTransport([tracked, frozen])
