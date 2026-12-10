"""Transport extensions: plain-basis blocks, softclip, fingerprints, the
reference-noise scale hooks, and the live-kernel `MarginalTransport`.

Synthetic 40-TOA fixtures, checked against dense NumPy.
"""

import types

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import discovery as ds  # noqa: E402
from discovery import metamath  # noqa: E402
from discovery import transport as tr  # noqa: E402

N_TOA = 40


@pytest.fixture(autouse=True)
def _metamath():
    ds.config(kernels="metamath")
    yield
    ds.config(kernels="matrix")


def _psr(seed=0):
    rng = np.random.default_rng(seed)
    return types.SimpleNamespace(
        name="J0000+0000",
        toas=53000.0 * 86400.0 + np.linspace(0.0, 3000.0 * 86400.0, N_TOA),
        pos=np.array([1.0, 0.0, 0.0]),
        toaerrs=rng.uniform(0.5, 1.5, N_TOA),
        residuals=rng.standard_normal(N_TOA),
    )


def _block(k=3, name="timing", precision=1.0, seed=1):
    W = np.random.default_rng(seed).standard_normal((N_TOA, k))
    return tr.array_block(W, {f"{name}_z": slice(0, k)}, precision, name=name)


def _transport(blocks=None, psr=None, **kwargs):
    psr = psr or _psr()
    kwargs.setdefault("reference_residual", psr.residuals)
    return tr.Transport(blocks or [_block()],
                        reference_noise=tr.reference_noise(psr), **kwargs)


# --- array_block -------------------------------------------------------------


def test_array_block_accepts_scalar_vector_and_callable_precision():
    W = np.random.default_rng(0).standard_normal((N_TOA, 3))
    index = {"z": slice(0, 3)}

    scalar = tr.array_block(W, index, 2.0, name="timing")
    assert (scalar.name, scalar.index) == ("timing", index)
    assert scalar.conditioner_precision.params == []
    np.testing.assert_array_equal(scalar.conditioner_precision({}), [2.0] * 3)

    vector = tr.array_block(W, index, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(vector.conditioner_precision({}), [1.0, 2.0, 3.0])

    def live(params):
        return params["s"] * np.ones(3)
    live.params = ["s"]
    assert tr.array_block(W, index, live).conditioner_precision is live


def test_array_block_validates_basis_and_index():
    W = np.random.default_rng(0).standard_normal((N_TOA, 2))
    with pytest.raises(ValueError, match="one coefficient key"):
        tr.array_block(W, {"a": slice(0, 1), "b": slice(1, 2)}, 1.0)
    with pytest.raises(ValueError, match="has width 1"):
        tr.array_block(W, {"a": slice(0, 1)}, 1.0)
    with pytest.raises(ValueError, match="zero or non-finite"):
        tr.array_block(W * [1.0, 0.0], {"a": slice(0, 2)}, 1.0)


def test_array_block_transport_whitens_about_the_conditional_mode():
    psr, block = _psr(), _block(precision=[1.0, 2.0, 3.0])
    t = _transport([block], psr)
    W, n0 = block.F, psr.toaerrs ** 2
    A = W.T @ (W / n0[:, None]) + np.diag([1.0, 2.0, 3.0])
    mu = np.linalg.solve(A, W.T @ (psr.residuals / n0))

    xi = np.array([0.3, -1.0, 2.0])
    q, ldJ = t.apply({}, xi)
    L = np.linalg.cholesky(A)
    np.testing.assert_allclose(q, mu + np.linalg.solve(L.T, xi), rtol=1e-10)
    np.testing.assert_allclose(ldJ, -np.sum(np.log(np.diag(L))), rtol=1e-10)


# --- softclip ----------------------------------------------------------------


def test_softclip_clamps_only_the_named_block():
    blocks = [_block(2, "timing", 1e-3), _block(3, "rednoise", 1e-3, seed=2)]
    mu = np.asarray(_transport(blocks).apply({}, np.zeros(5))[0])
    assert np.abs(mu[:2]).min() > 0.02

    t = _transport(blocks, softclip={"timing": 0.02})
    q = np.asarray(t.apply({}, np.zeros(5))[0])
    np.testing.assert_allclose(q[:2], 0.02 * np.tanh(mu[:2] / 0.02), rtol=1e-12)
    np.testing.assert_array_equal(q[2:], mu[2:])
    assert t.diagnostics()["softclip"] == {"timing": 0.02}


def test_softclip_is_validated():
    with pytest.raises(ValueError, match="softclip requires origin"):
        _transport(origin="zero", softclip={"timing": 4.0})
    with pytest.raises(ValueError, match="unknown block 'nope'"):
        _transport(softclip={"nope": 4.0})
    with pytest.raises(ValueError, match="must be positive"):
        _transport(softclip={"timing": 0.0})
    with pytest.raises(ValueError, match="does not support softclip"):
        tr.ArrayTransport([_transport(softclip={"timing": 4.0})])


def test_duplicate_block_names_are_refused():
    twin = tr.array_block(_block().F, {"other_z": slice(0, 3)}, 1.0, name="timing")
    with pytest.raises(ValueError, match="duplicate block name"):
        _transport([_block(), twin])


# --- fingerprint -------------------------------------------------------------


def test_fingerprint_follows_the_structure_not_the_values():
    reference = _transport().fingerprint()
    assert reference.startswith("sha256:")
    assert _transport([_block(precision=5.0)]).fingerprint() == reference

    for other in (_transport([_block(name="dm")]),
                  _transport([_block(k=2)]),
                  _transport(origin="zero"),
                  _transport(softclip={"timing": 4.0}),
                  tr.ArrayTransport([_transport()])):
        assert other.fingerprint() != reference


# --- reference-noise hooks ---------------------------------------------------


def test_reference_noise_quadratic_and_standard_deviation():
    psr = _psr()
    t = _transport(psr=psr)
    v = np.random.default_rng(3).standard_normal(N_TOA)
    np.testing.assert_allclose(t.reference_noise_quadratic(v),
                               v @ (v / psr.toaerrs ** 2), rtol=1e-12)
    np.testing.assert_allclose(t.reference_noise_standard_deviation(),
                               psr.toaerrs, rtol=1e-12)


def test_frozen_reference_diagonal_includes_ecorr():
    rng = np.random.default_rng(4)
    N, P = rng.uniform(0.5, 1.5, N_TOA), np.array([10.0, 20.0])
    F = np.repeat(np.eye(2), N_TOA // 2, axis=0)

    def getN(params):
        return params["efac"] ** 2 * ds.utils.jnparray(N)
    getN.params = ["efac"]

    kernel = metamath.NoiseMatrixSM(getN, F, ds.utils.jnparray(P))
    ref = tr.reference_noise_frozen(kernel, {"efac": 2.0})
    np.testing.assert_allclose(ref.diagonal(), 4.0 * N + F @ P, rtol=1e-12)

    t = tr.Transport([_block()], reference_noise=ref, origin="zero")
    np.testing.assert_allclose(t.reference_noise_standard_deviation(),
                               np.sqrt(4.0 * N + F @ P), rtol=1e-12)
    v = rng.standard_normal(N_TOA)
    C = np.diag(4.0 * N) + (F * P) @ F.T
    np.testing.assert_allclose(t.reference_noise_quadratic(v),
                               v @ np.linalg.solve(C, v), rtol=1e-10)


# --- MarginalTransport -------------------------------------------------------


def _marginal(seed=0, **kwargs):
    """White noise, a power-law GP, an improper (1e40) block and a
    unit-normal block folded into one Woodbury stack, as in a marginalized
    `PulsarLikelihood.N`; plus what a dense oracle needs."""
    rng = np.random.default_rng(seed)
    psr = _psr(seed)
    gps = [ds.makegp_fourier(psr, ds.powerlaw, 3, name="rednoise"),
           ds.makegp_improper(psr, rng.standard_normal((N_TOA, 2)), name="tm"),
           ds.makegp_improper(psr, rng.standard_normal((N_TOA, 2)),
                              constant=1.0, name="unit")]
    n0 = psr.toaerrs ** 2
    kernel = metamath.NoiseMatrix(ds.utils.jnparray(n0))
    for gp in gps:
        kernel = metamath.WoodburyKernel(kernel, gp.F, gp.Phi)
    F = np.concatenate([np.asarray(gp.F) for gp in gps], axis=1)

    eta = {name: (-0.5 if "log10_A" in name else 3.0)
           for name in gps[0].Phi.N.params}
    phi = np.concatenate([np.asarray(gps[0].Phi.N(eta)), 1e40 * np.ones(2),
                          np.ones(2)])

    block, y = _block(), rng.standard_normal(N_TOA)
    t = tr.marginal_transport(kernel, y, block, **kwargs)
    return types.SimpleNamespace(t=t, kernel=kernel, block=block, y=y, eta=eta,
                                 n0=n0, F=F, phi=phi)


def _oracle(m, W, y):
    """(W^T C^-1 W, W^T C^-1 y) for C = diag(n0) + F diag(phi) F^T by an
    independent Woodbury, which stays stable with the 1e40 entries."""
    NiF, NiW, Niy = m.F / m.n0[:, None], W / m.n0[:, None], y / m.n0
    S = np.diag(1.0 / m.phi) + m.F.T @ NiF
    return (W.T @ NiW - NiW.T @ m.F @ np.linalg.solve(S, m.F.T @ NiW),
            W.T @ Niy - NiW.T @ m.F @ np.linalg.solve(S, m.F.T @ Niy))


def test_marginal_transport_matches_the_dense_oracle():
    m = _marginal()
    G, b = _oracle(m, m.block.F, m.y)
    A = G + np.eye(3)
    L = np.linalg.cholesky(A)

    xi = np.array([0.3, -1.0, 2.0])
    q, ldJ = m.t.apply(m.eta, xi)
    np.testing.assert_allclose(
        q, np.linalg.solve(A, b) + np.linalg.solve(L.T, xi), rtol=1e-8)
    np.testing.assert_allclose(ldJ, -np.sum(np.log(np.diag(L))), rtol=1e-8)
    assert m.t.split(q)["timing_z"].shape == (3,)

    q0, ldJ0 = _marginal(origin="zero").t.apply(m.eta, xi)
    np.testing.assert_allclose(q0, np.linalg.solve(L.T, xi), rtol=1e-8)
    np.testing.assert_allclose(ldJ0, ldJ, rtol=1e-12)


@pytest.mark.parametrize("origin", tr.ORIGINS)
def test_marginal_transport_jacobian_matches_ldJ(origin):
    m = _marginal(origin=origin)
    jac = jax.jacfwd(lambda xi: m.t.apply(m.eta, xi)[0])(jax.numpy.zeros(3))
    np.testing.assert_allclose(np.linalg.slogdet(jac)[1],
                               m.t.apply(m.eta, jax.numpy.zeros(3))[1], rtol=1e-10)


def test_marginal_transport_declares_params_and_structure():
    m = _marginal()
    assert m.t.params == sorted(m.eta)
    assert m.t.as_reparam().params == m.t.params
    assert (m.t.dimension, m.t.index) == (3, {"timing_z": slice(0, 3)})

    d = m.t.validate(m.eta)
    assert (d["reference_noise"], d["origin"]) == ("live_kernel", "conditional_mode")
    assert [blk["name"] for blk in d["blocks"]] == ["timing"]
    assert m.t.fingerprint() == _marginal(seed=1).t.fingerprint()
    assert m.t.fingerprint() != _marginal(origin="zero").t.fingerprint()


def test_marginal_transport_live_kernel_hooks():
    m = _marginal()
    v = np.random.default_rng(5).standard_normal(N_TOA)
    quadratic, _ = _oracle(m, v[:, None], v)
    np.testing.assert_allclose(m.t.live_kernel_quadratic(m.eta, v),
                               quadratic[0, 0], rtol=1e-8)
    np.testing.assert_allclose(m.t.live_kernel_standard_deviation(m.eta),
                               np.sqrt(m.n0 + m.F ** 2 @ m.phi), rtol=1e-10)


def test_kernel_diagonal_refuses_an_unsupported_kernel():
    m = _marginal()
    proj = metamath.WoodburyProjKernel(m.kernel.N.N.N, m.F[:, 6:], m.F[:, :6],
                                       m.kernel.N.N.P)
    with pytest.raises(NotImplementedError, match="WoodburyProjKernel"):
        tr._kernel_diagonal(proj, m.eta)


def test_marginal_transport_is_validated():
    m = _marginal()
    with pytest.raises(TypeError, match="make_kernelsolve"):
        tr.marginal_transport(m.kernel.N.N.N, m.y, m.block)
    with pytest.raises(ValueError, match="y has shape"):
        tr.marginal_transport(m.kernel, m.y[:-1], m.block)
    with pytest.raises(ValueError, match="origin must be one of"):
        tr.marginal_transport(m.kernel, m.y, m.block, origin="mode")

    ds.config(kernels="matrix")
    with pytest.raises(NotImplementedError, match="metamath"):
        tr.marginal_transport(m.kernel, m.y, m.block)


def test_marginal_transport_bakes_float64_under_float32_working():
    m = _marginal()
    ds.utils.config(backend="jax", factor="cholesky", working=jax.numpy.float32)
    try:
        t32 = tr.marginal_transport(m.kernel, m.y, m.block)
    finally:
        ds.utils.config(backend="jax", factor="cholesky")

    xi = np.array([0.3, -1.0, 2.0])
    q32, ldJ32 = t32.apply(m.eta, xi)
    q64, ldJ64 = m.t.apply(m.eta, xi)
    assert q32.dtype == jax.numpy.float64
    np.testing.assert_allclose(q32, q64, rtol=1e-10)
    np.testing.assert_allclose(ldJ32, ldJ64, rtol=1e-10)


# --- PulsarLikelihood.sampled_gps --------------------------------------------


def test_sampled_gps_are_the_variable_gps_without_the_global_one():
    psr = _psr()
    rn = ds.makegp_fourier(psr, ds.powerlaw, 3, name="rednoise")
    gw = ds.makegp_fourier(psr, ds.powerlaw, 3, name="gw")
    tm = ds.makegp_improper(psr, np.random.default_rng(0).standard_normal((N_TOA, 2)))
    noise = metamath.NoiseMatrix(ds.utils.jnparray(psr.toaerrs ** 2))

    psl = ds.PulsarLikelihood([psr.residuals, noise, tm, rn, gw])
    assert psl.sampled_gps == [rn]
    assert list(tr.gp_block(rn).index) == list(rn.index)
