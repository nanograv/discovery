"""Transport: `Transport` / `ArrayTransport` as free-standing reparam objects.

They declare their true `.params`, take an exact conditioner precision (no
floors, no ridges), and fail at construction or in `validate`, not silently.
"""
import types

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)

import discovery as ds  # noqa: E402
import discovery.recipes as R  # noqa: E402
from discovery import utils as kh  # noqa: E402
from discovery import metamath, metamatrix  # noqa: E402
from discovery import transport as tr  # noqa: E402


@pytest.fixture
def metamath_backend():
    ds.config(kernels="metamath")
    yield
    ds.config(kernels="matrix")


@pytest.fixture
def cholesky_backend(metamath_backend):
    """The transport parity anchor is the closure's DEFAULT Cholesky config."""
    ds.utils.config(backend="jax", factor="cholesky")
    assert ds.utils.matrix_norm == 2.0
    yield


def _decenter_transport(model):
    """The transport `decenter=True` builds for `model`."""
    return tr.decenter(model.psls, model.commongp, model.globalgp, model.extsignals)


# ==========================================================================
# 1. Parity with the decenter closure that the transport replaced
# ==========================================================================

def _legacy_decenter_transform(model):
    """Replica of the in-likelihood decenter closure: rp(params, c) -> (q, ldL)."""
    cgps = model.commongp if isinstance(model.commongp, list) else [model.commongp]
    gps = cgps + ([model.globalgp] if model.globalgp is not None else [])
    Fs = [kh.jnp.asarray(metamatrix.func(F)(params={}) if isinstance(F, dict) else F)
          for F in metamath.CompoundGP(gps).F]
    NmFs = [metamatrix.func(psl.N.make_solve)(F, params={})[0]
            for psl, F in zip(model.psls, Fs)]
    FtNmF = kh.jnparray([F.T @ NmF for F, NmF in zip(Fs, NmFs)])
    NmFty = kh.jnparray([NmF.T @ psl.y for NmF, psl in zip(NmFs, model.psls)])

    def decenter_transform(params, c):
        phis_invs = [gp.Phi.getN(params) ** -1 for gp in cgps]
        if model.globalgp is not None:
            phis_invs.append(kh.jnp.diag(
                model.globalgp.Phi.getN(params) ** -1
            ).reshape((len(model.psls), -1)))
        phis_invs = kh.jnp.concatenate(phis_invs, axis=1)
        i1, i2 = kh.jnp.diag_indices(phis_invs.shape[1], ndim=2)
        cf = kh.matrix_factor(FtNmF.at[:, i1, i2].add(phis_invs), lower=True)
        am = kh.jsp.linalg.solve_triangular(cf[0], c, trans=1, lower=cf[1])
        mus = kh.matrix_solve(cf, NmFty)
        ldL = -kh.jnp.logdet(cf[0][:, i1, i2])
        return am + mus, ldL

    decenter_transform.params = []
    return decenter_transform


DECENTER_RECIPES = ["decenter_intrinsic_rn", "decenter_intrinsic_rn_global_hd"]


@pytest.mark.parametrize("recipe", DECENTER_RECIPES)
def test_transport_matches_the_decenter_closure(psrs, cholesky_backend, recipe):
    """ldJ matches to rtol=1e-9. Coefficients match to 1e-6 of their overall
    scale plus a 1e-13 floor: near-zero entries carry no meaningful relative
    tolerance. The two paths factor the same system in a different order, and
    draws near the prior ceiling are conditioned badly enough to cost them
    several digits; the difference is picoseconds."""
    model = getattr(R, recipe)(psrs)
    legacy = _legacy_decenter_transform(model)
    transport = _decenter_transport(model)
    rp = transport.as_reparam()

    hyper = [p for p in sorted(model.clogL.params) if "_coefficients(" not in p]

    np.random.seed(20260716)
    for _ in range(20):
        params = ds.sample_uniform(hyper)
        xi = kh.jnparray(np.random.randn(len(psrs), transport.dimension))

        q_old, ldj_old = legacy(params, xi)
        q_new, ldj_new = rp(params, xi)

        qo, qn = np.asarray(q_old), np.asarray(q_new)
        assert np.max(np.abs(qn - qo)) <= 1e-6 * np.max(np.abs(qo)) + 1e-13
        np.testing.assert_allclose(float(ldj_new), float(ldj_old), rtol=1e-9)


@pytest.mark.parametrize("recipe", DECENTER_RECIPES)
def test_decenter_clogl_matches_the_closure_likelihood(psrs, cholesky_backend, recipe):
    """clogL(decenter=True) equals clogL with the closure as a transform."""
    model = getattr(R, recipe)(psrs)
    closure_clogl = ds.ArrayLikelihood(
        model.psls, commongp=model.commongp, globalgp=model.globalgp,
        transform=_legacy_decenter_transform(model)).clogL
    transport_clogl = model.clogL

    coeff = [p for p in transport_clogl.params if "_coefficients(" in p]
    hyper = [p for p in transport_clogl.params if p not in coeff]

    np.random.seed(20260716)
    for _ in range(20):
        p0 = ds.sample_uniform(hyper)
        for key in coeff:
            p0[key] = np.random.randn(int(key[key.index("(") + 1:key.index(")")]))
        np.testing.assert_allclose(float(transport_clogl(p0)[0]),
                                   float(closure_clogl(p0)[0]), rtol=1e-9)


# ==========================================================================
# helpers for the standalone-block tests
# ==========================================================================

def _commongp(psrs, components=10):
    return ds.makecommongp_fourier(psrs, ds.powerlaw, components=components,
                                   T=ds.getspan(psrs), name="rednoise")


def _globalgp(psrs, components=5):
    return ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf,
                                   components=components, T=ds.getspan(psrs),
                                   name="gw")


def _transport_for(psr, psrs, i, *, origin="conditional_mode", extra_globalgp=None):
    gp = _commongp(psrs)
    blocks = [tr.gp_block(gp, psr_slot=i)]
    if extra_globalgp is not None:
        blocks.append(tr.globalgp_curn_block(extra_globalgp, i, len(psrs)))
    return tr.Transport(
        blocks,
        reference_noise=tr.reference_noise(psr),
        reference_residual=(np.asarray(psr.residuals)
                            if origin == "conditional_mode" else None),
        origin=origin)


# ==========================================================================
# 2. Jacobian
# ==========================================================================

@pytest.mark.parametrize("origin", ["zero", "conditional_mode"])
def test_jacobian_matches_returned_ldJ(psr, metamath_backend, origin):
    """jac slogdet of xi -> q equals the returned ldJ (rtol=1e-10), with and
    without centering (centering is a translation and must not change ldJ)."""
    psrs = [psr]
    t = _transport_for(psr, psrs, 0, origin=origin)
    params = ds.sample_uniform(t.params)

    def q_of_xi(xi):
        return t.apply(params, xi)[0]

    xi = kh.jnparray(np.random.default_rng(0).normal(size=t.dimension))
    J = jax.jacfwd(q_of_xi)(xi)
    sign, logdet = np.linalg.slogdet(np.asarray(J))

    _, ldJ = t.apply(params, xi)

    assert sign > 0
    np.testing.assert_allclose(logdet, float(ldJ), rtol=1e-10)


# ==========================================================================
# 3. Reparam contract — true .params
# ==========================================================================

def test_as_reparam_declares_the_true_params(psrs, metamath_backend):
    """The reparam reports the union of its blocks' conditioner hyperparameters
    (the closure it replaced declared none)."""
    gp = _commongp(psrs)
    t = _transport_for(psrs[0], psrs, 0)

    expected = sorted(set(gp.Phi.getN.params))
    assert t.as_reparam().params == expected
    assert expected           # a powerlaw commongp has hyperparameters


# ==========================================================================
# 4. Scale matching — the anti-ridge regression
# ==========================================================================

def _unit_column_ref(n_toa, n0_scalar):
    """Reference-noise solve for a diagonal N0 = n0_scalar * I over `n_toa`."""
    n0 = np.full(n_toa, float(n0_scalar))

    def solve(rhs):
        rhs = np.asarray(rhs)
        d = n0[:, None] if rhs.ndim == 2 else n0
        return rhs / d, float(np.sum(np.log(n0)))

    return tr._FrozenSolve(solve, f"diag({n0_scalar})")


def _one_by_one_A(transport):
    """The scalar precision A = L^2 of a 1-block, 1-column transport at params={}."""
    cf, _ = transport._factor({})
    L = np.asarray(cf[0])
    return float(L[0, 0]) ** 2


def test_anti_ridge_whitening_at_exact_precision_only(metamath_backend):
    """The anti-ridge regression, tested on the TRANSFORMED POSTERIOR directly
    (not via the diagnostics metric, which structurally cannot see a ridge --
    it builds its target with the block's own precision, so the precision
    cancels in H/A).

    Physical posterior precision M = lambda + p (data curvature + TRUE prior
    precision). The transport whitens with A = lambda0 + conditioner. In xi
    coordinates (q = L^-T xi, A = L L^T) the transformed posterior eigenvalue is
    M / A. With the reference noise equal to the true noise (lambda0 = lambda):

        conditioner = p      -> M/A = (lambda+p)/(lambda+p)     = 1     (whitened)
        conditioner = 100 p  -> M/A = (lambda+p)/(lambda+100 p) != 1

    All quantities are O(1) so the two cases are far apart: a transport that
    floored/ridged the conditioner, or ignored it, changes A and fails here.
    """
    rng = np.random.default_rng(1)
    n_toa = 16
    w = rng.normal(size=(n_toa, 1))
    w = w / np.linalg.norm(w)                     # w^T w = 1  ->  lambda = 1
    ref = _unit_column_ref(n_toa, 1.0)            # N0 = N = I  ->  lambda0 = lambda

    lam = float(w[:, 0] @ w[:, 0])                # = 1 (unit column, N=I)
    p_true = 1.0
    M_phys = lam + p_true                         # TRUE posterior precision (indep. of conditioner)

    def transport(precision):
        return tr.Transport([_const_block(w, [precision], name="s")],
                            reference_noise=ref, origin="zero")

    # exact conditioner -> whitened.
    A_exact = _one_by_one_A(transport(p_true))
    np.testing.assert_allclose(M_phys / A_exact, 1.0, rtol=1e-10)

    # 100x-wrong conditioner -> (lambda+p)/(lambda+alpha), emphatically NOT 1.
    alpha = 100 * p_true
    A_wrong = _one_by_one_A(transport(alpha))
    np.testing.assert_allclose(M_phys / A_wrong, (lam + p_true) / (lam + alpha),
                               rtol=1e-10)
    assert abs(M_phys / A_wrong - 1.0) > 0.9      # genuinely un-whitened, no swamping


def test_diagnostics_metric_reports_reference_noise_mismatch(metamath_backend):
    """Honest coverage of `diagnostics(noise_solve=...)`. The metric it returns is
    (lambda + p)/(lambda0 + p) with lambda from the live noise solve and lambda0
    from the frozen reference -- i.e. it measures how well the reference noise N0
    approximates the true N (at the block's scale), and is exactly 1.0 when
    N0 = N. It does NOT (and cannot) reveal a conditioner ridge; the anti-ridge
    property is covered by `test_anti_ridge_whitening_at_exact_precision_only`.
    """
    rng = np.random.default_rng(3)
    n_toa = 16
    w = rng.normal(size=(n_toa, 1))
    w = w / np.linalg.norm(w)                     # w^T w = 1
    p = 3.0

    t = tr.Transport([_const_block(w, [p], name="s")],
                     reference_noise=_unit_column_ref(n_toa, 2.0), origin="zero")  # N0 = 2 I

    # true noise N = I  ->  lambda = 1, lambda0 = 1/2
    def true_solve(rhs):
        rhs = np.asarray(rhs)
        return rhs, 0.0                           # N = I

    d = t.diagnostics(params={}, noise_solve=true_solve)
    lam, lam0 = 1.0, 0.5
    np.testing.assert_allclose(d["metric_eig_min"], (lam + p) / (lam0 + p), rtol=1e-8)
    assert d["metric_kind"] == "local_target"     # no CURN block present

    # N0 == N  ->  metric exactly 1.
    d_match = t.diagnostics(params={},
                            noise_solve=lambda rhs: (np.asarray(rhs) / 2.0, 0.0))
    np.testing.assert_allclose(d_match["metric_eig_min"], 1.0, rtol=1e-8)


# ==========================================================================
# 5. Adapter correctness
# ==========================================================================

def test_gp_block_selects_the_pulsar_row(psrs, metamath_backend):
    gp = _commongp(psrs)
    params = ds.sample_uniform(gp.Phi.getN.params)

    block = tr.gp_block(gp, psr_slot=1)
    got = np.asarray(block.conditioner_precision(params))

    expected = np.asarray(gp.Phi.getN(params))[1] ** -1
    np.testing.assert_allclose(got, expected, rtol=1e-12)

    k = np.asarray(gp.F[1]).shape[1]
    assert got.shape == (k,)
    assert len(block.index) == 1
    (key, sli), = block.index.items()
    assert psrs[1].name in key and sli == slice(0, k)


def test_globalgp_curn_block_matches_the_reshaped_diagonal(psrs, metamath_backend):
    gg = _globalgp(psrs)
    params = ds.sample_uniform(gg.Phi.getN.params)

    block = tr.globalgp_curn_block(gg, 1, len(psrs))
    got = np.asarray(block.conditioner_precision(params))

    expected = np.asarray(
        kh.jnp.diag(gg.Phi.getN(params) ** -1).reshape((len(psrs), -1))[1])
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    assert block.conditioner_kind == "curn_inverse_marginal"


def test_decenter_separable_conditioner_skips_the_dense_prior(psrs, metamath_backend):
    def untagged(f, df, log10_A, gamma):
        return ds.powerlaw(f, df, log10_A, gamma)

    calls = []

    def model(prior):
        gg = ds.makeglobalgp_fourier(psrs, prior, ds.hd_orf, components=5,
                                     T=ds.getspan(psrs), name="gw")
        getN = gg.Phi.getN

        def counted(params):
            calls.append(prior)
            return getN(params)
        counted.params, counted.type = getN.params, getN.type
        gg.Phi.getN = counted
        return ds.ArrayLikelihood(
            [ds.PulsarLikelihood([psr.residuals,
                                  ds.makenoise_measurement(psr, psr.noisedict),
                                  ds.makegp_timing(psr, svd=True)])
             for psr in psrs],
            commongp=_commongp(psrs), globalgp=gg, decenter=True)

    separable, dense = model(ds.powerlaw).clogL, model(untagged).clogL
    assert separable.params == dense.params

    rng = np.random.default_rng(0)
    p0 = ds.sample_uniform([par for par in dense.params if not par.endswith(")")])
    for par in dense.params:
        if par.endswith(")"):
            p0[par] = rng.normal(size=int(par[par.index("(") + 1:-1]))

    got, ref = separable(p0), dense(p0)
    np.testing.assert_allclose(got[0], ref[0], rtol=1e-10)
    np.testing.assert_allclose(got[1], ref[1], rtol=1e-10)
    assert untagged in calls and ds.powerlaw not in calls


# ==========================================================================
# 6. Validation errors (each asserts the message content)
# ==========================================================================

def _diag_ref(psr):
    n0 = np.asarray(psr.toaerrs, dtype=np.float64) ** 2

    def solve(rhs):
        rhs = np.asarray(rhs)
        d = n0[:, None] if rhs.ndim == 2 else n0
        return rhs / d, float(np.sum(np.log(n0)))

    return tr._FrozenSolve(solve, "diag")


def _const_block(F, precision, name="b", kind="exact_diagonal"):
    F = np.asarray(F, dtype=np.float64)
    prec = np.atleast_1d(np.asarray(precision, dtype=np.float64))

    def cond(params):
        return kh.jnp.asarray(prec)
    cond.params = []
    return tr.TransportBlock(name, F, {f"{name}_coefficients({F.shape[1]})":
                                       slice(0, F.shape[1])}, cond, kind)


def test_zero_column_basis_raises_naming_indices(psr, metamath_backend):
    """The adapters' construction-time column validator (`_validate_columns`)
    names the offending column index. It is the gate the GP adapters run before
    building a block."""
    F = np.asarray(psr.residuals)[:, None] * np.array([[1.0, 0.0]])
    with pytest.raises(ValueError, match=r"zero or non-finite column.*\[1\]"):
        tr._validate_columns("rednoise", F)


def test_empty_block_list_raises(psr, metamath_backend):
    with pytest.raises(ValueError, match="at least one block"):
        tr.Transport([], reference_noise=_diag_ref(psr), origin="zero")


def test_multi_key_block_index_raises(psr, metamath_backend):
    F = np.asarray(psr.residuals)[:, None]

    def cond(params):
        return kh.jnp.array([1.0])
    cond.params = []
    bad = tr.TransportBlock("b", F, {"a(1)": slice(0, 1), "b(1)": slice(0, 1)},
                            cond)
    with pytest.raises(ValueError, match="exactly one coefficient key"):
        tr.Transport([bad], reference_noise=_diag_ref(psr), origin="zero")


def test_duplicate_coefficient_key_across_blocks_raises(psr, metamath_backend):
    F = np.asarray(psr.residuals)[:, None]
    b1 = _const_block(F, [1.0], name="dup")
    b2 = _const_block(F, [1.0], name="dup")
    with pytest.raises(ValueError, match="duplicate coefficient key"):
        tr.Transport([b1, b2], reference_noise=_diag_ref(psr), origin="zero")


def test_non_localized_slice_raises(psr, metamath_backend):
    F = np.asarray(psr.residuals)[:, None]

    def cond(params):
        return kh.jnp.array([1.0])
    cond.params = []
    bad = tr.TransportBlock("b", F, {"b_coefficients(1)": slice(3, 4)}, cond)
    with pytest.raises(ValueError, match="localized to slice"):
        tr.Transport([bad], reference_noise=_diag_ref(psr), origin="zero")


def test_ntoa_mismatch_raises(psr, metamath_backend):
    F1 = np.asarray(psr.residuals)[:, None]
    F2 = np.asarray(psr.residuals)[:-1, None]
    with pytest.raises(ValueError, match="disagree on n_toa"):
        tr.Transport([_const_block(F1, [1.0], name="a"),
                      _const_block(F2, [1.0], name="b")],
                     reference_noise=_diag_ref(psr), origin="zero")


def test_mode_origin_without_residual_raises(psr, metamath_backend):
    F = np.asarray(psr.residuals)[:, None]
    with pytest.raises(ValueError, match="requires reference_residual"):
        tr.Transport([_const_block(F, [1.0])], reference_noise=_diag_ref(psr),
                     origin="conditional_mode")


def test_frozen_kernel_with_free_params_lists_missing(psr, metamath_backend):
    kernel = ds.makenoise_measurement(psr, {})       # free EFAC/EQUAD
    with pytest.raises(ValueError, match=r"missing.*efac"):
        tr.reference_noise_frozen(kernel, params0={})


def test_non_metamath_kernel_to_frozen_raises_typeerror(psr):
    ds.config(kernels="matrix")
    try:
        kernel = ds.makenoise_measurement(psr, psr.noisedict)
        with pytest.raises(TypeError, match="metamath kernel"):
            tr.reference_noise_frozen(kernel, params0=psr.noisedict)
    finally:
        ds.config(kernels="matrix")


def test_matrix_mode_transport_construction_raises():
    """A frozen reference constructs under kernels='matrix'.

    Transport no longer consults the process-global mode. The reference here
    is already a frozen solve, so construction succeeds after the switch.
    """
    ds.config(kernels="matrix")
    try:
        psr = types.SimpleNamespace(
            toaerrs=np.full(8, 1e-6), residuals=np.ones(8))
        F = np.asarray(psr.residuals)[:, None]
        transport = tr.Transport(
            [_const_block(F, [1.0])], reference_noise=_diag_ref(psr),
            origin="zero")
        assert isinstance(transport, tr.Transport)
        assert transport.dimension == 1
    finally:
        ds.config(kernels="matrix")


def test_validate_negative_precision_raises_with_local_indices(psr, metamath_backend):
    F = np.asarray(psr.residuals)[:, None] * np.array([[1.0, 1.0]])
    t = tr.Transport([_const_block(F, [1.0, -2.0], name="neg")],
                     reference_noise=_diag_ref(psr), origin="zero")
    with pytest.raises(ValueError, match=r"negative.*\[1\]"):
        t.validate({})


def test_validate_rank_deficient_basis_with_zero_precision_fails_pd(psr, metamath_backend):
    """Two NONZERO collinear columns (F[:,1] = 2 F[:,0]) make G0 rank-1. With
    zero conditioner precision the null direction is unconstrained and A is
    singular, so the PD check fails. A strictly positive diagonal precision
    would add eps*I and correctly keep A PD -- the point of forbidding a floor:
    the pathology must surface, not be silently patched."""
    c0 = np.asarray(psr.residuals)[:, None]
    F = np.concatenate([c0, 2.0 * c0], axis=1)
    t = tr.Transport([_const_block(F, [0.0, 0.0], name="rank")],
                     reference_noise=_diag_ref(psr), origin="zero")
    with pytest.raises(ValueError, match="not positive definite"):
        t.validate({})

    # a strictly positive diagonal precision restores PD.
    t_pd = tr.Transport([_const_block(F, [1e-3, 1e-3], name="rank")],
                        reference_noise=_diag_ref(psr), origin="zero")
    t_pd.validate({})   # does not raise


def test_globalgp_curn_block_mismatched_npsr_raises(psrs, metamath_backend):
    gg = _globalgp(psrs)
    with pytest.raises(ValueError, match="npsr="):
        tr.globalgp_curn_block(gg, 0, len(psrs) + 1)


def test_globalgp_curn_block_out_of_range_slot_raises(psrs, metamath_backend):
    gg = _globalgp(psrs)
    with pytest.raises(ValueError, match="out of range"):
        tr.globalgp_curn_block(gg, len(psrs), len(psrs))


def test_array_transport_unequal_dimensions_raises(psrs, metamath_backend):
    a = _transport_for(psrs[0], psrs, 0)
    # a second transport with a DIFFERENT dimension (fewer components)
    gp_small = ds.makecommongp_fourier(psrs, ds.powerlaw, components=5,
                                       T=ds.getspan(psrs), name="rednoise")
    b = tr.Transport([tr.gp_block(gp_small, psr_slot=1)],
                     reference_noise=tr.reference_noise(psrs[1]),
                     reference_residual=np.asarray(psrs[1].residuals))
    with pytest.raises(ValueError, match="equal per-pulsar dimension"):
        tr.ArrayTransport([a, b])


def test_array_transport_mixed_origin_raises(psrs, metamath_backend):
    a = _transport_for(psrs[0], psrs, 0, origin="conditional_mode")
    b = _transport_for(psrs[1], psrs, 1, origin="zero")
    with pytest.raises(ValueError, match="all-or-none origin"):
        tr.ArrayTransport([a, b])


def test_reparam_shape_mismatch_raises(psrs, metamath_backend):
    at = tr.ArrayTransport([_transport_for(p, psrs, i)
                            for i, p in enumerate(psrs)])
    rp = at.as_reparam()
    wrong = kh.jnparray(np.zeros((at.npsr, at.dimension + 1)))
    with pytest.raises(ValueError, match="coefficient array has shape"):
        rp({}, wrong)


def test_arraylikelihood_decenter_and_transport_mutually_exclusive(psrs, metamath_backend):
    at = tr.ArrayTransport([_transport_for(p, psrs, i)
                            for i, p in enumerate(psrs)])
    with pytest.raises(ValueError, match="mutually exclusive"):
        ds.ArrayLikelihood([ds.PulsarLikelihood(
            [p.residuals, ds.makenoise_measurement(p, p.noisedict)]) for p in psrs],
            commongp=_commongp(psrs), decenter=True, transport=at)


def test_arraylikelihood_transport_layout_mismatch_raises(psrs, metamath_backend):
    at = tr.ArrayTransport([_transport_for(p, psrs, i)
                            for i, p in enumerate(psrs)][:2])
    model = ds.ArrayLikelihood([ds.PulsarLikelihood(
        [p.residuals, ds.makenoise_measurement(p, p.noisedict)]) for p in psrs],
        commongp=_commongp(psrs), transport=at)
    with pytest.raises(ValueError, match="coefficient keys per pulsar"):
        model.clogL


# ==========================================================================
# 7. Reference-noise geometry, without a false density invariant
# ==========================================================================

def test_inverse_map_round_trip_and_shared_target(psr, metamath_backend):
    """Build two 2-D transports (toaerr-diagonal vs frozen noisedict). For each,
    invert q = mu + L^-T xi via xi = L^T (q - mu) and recover the same physical
    q. The target logp(q) is identical because it is the same likelihood. Do NOT
    assert equality of logp(q)+ldJ across transports: those are densities w.r.t.
    different xi coordinates and their Jacobians legitimately differ."""
    psrs = [psr]
    gp = _commongp(psrs)
    params = ds.sample_uniform(gp.Phi.getN.params)

    def build(ref):
        return tr.Transport([tr.gp_block(gp, psr_slot=0)], reference_noise=ref,
                            origin="zero")

    t_diag = build(tr.reference_noise(psr))
    t_frozen = build(tr.reference_noise_frozen(
        ds.makenoise_measurement(psr, psr.noisedict), params0=psr.noisedict))

    q_phys = kh.jnparray(np.random.default_rng(3).normal(size=t_diag.dimension))

    for t in (t_diag, t_frozen):
        cf, _ = t._factor(params)
        # xi = L^T (q - mu); here origin="zero" so mu=0
        xi = np.asarray(cf[0]).T @ np.asarray(q_phys)
        q_back, _ = t.apply(params, kh.jnparray(xi))
        np.testing.assert_allclose(np.asarray(q_back), np.asarray(q_phys), rtol=1e-8)


# ==========================================================================
# 8. Parameter-dependent basis rejection
# ==========================================================================

def test_parameter_dependent_basis_is_rejected(psrs, metamath_backend):
    """A graph-valued basis carrying a live parameter is refused, naming it."""
    from collections import OrderedDict

    def getF(params):
        return np.ones((5, 2)) * params["x_live"]
    getF.params = ["x_live"]
    live_graph = OrderedDict([("F", metamatrix.FuncLeaf(fn=getF))])

    with pytest.raises(ValueError, match=r"depends on parameters \['x_live'\]"):
        tr._eval_basis(live_graph)


# ==========================================================================
# free-EFAC under decenter=True
# ==========================================================================

def _psl_freewn(psr):
    return ds.PulsarLikelihood([psr.residuals, ds.makenoise_measurement(psr, {})])


def test_decenter_with_free_efac_raises_naming_missing_params(psrs, metamath_backend):
    """decenter=True freezes each per-pulsar kernel at params0={}; a free EFAC
    makes that freeze incomplete, converting the old closure's silent
    constant-N assumption into a diagnosed error."""
    model = ds.ArrayLikelihood([_psl_freewn(p) for p in psrs],
                               commongp=_commongp(psrs), decenter=True)
    with pytest.raises(ValueError, match=r"missing.*efac"):
        model.clogL


def test_free_efac_via_explicit_transport_evaluates_finitely(psrs, metamath_backend):
    """The same varying-white-noise model builds and evaluates when the
    transport uses a dependency-free reference_noise(psr)."""
    per_psr = []
    for i, p in enumerate(psrs):
        per_psr.append(tr.Transport(
            [tr.gp_block(_commongp(psrs), psr_slot=i)],
            reference_noise=tr.reference_noise(p),
            reference_residual=np.asarray(p.residuals), origin="conditional_mode"))
    at = tr.ArrayTransport(per_psr)

    model = ds.ArrayLikelihood([_psl_freewn(p) for p in psrs],
                               commongp=_commongp(psrs), transport=at)

    clogl = model.clogL
    coeff = [p for p in clogl.params if "_coefficients(" in p]
    p0 = ds.sample_uniform([p for p in clogl.params if p not in coeff])
    rng = np.random.default_rng(0)
    for key in coeff:
        p0[key] = rng.normal(size=int(key[key.index("(") + 1:key.index(")")]))

    out = clogl(p0)
    logp = float(out[0]) if isinstance(out, tuple) else float(out)
    assert np.isfinite(logp)


# ==========================================================================
# pathology matrix — legal extreme still factorizes
# ==========================================================================

def test_legal_extreme_still_factorizes(psrs, metamath_backend):
    """validate passes at a nominal draw; then a draw that drives the stochastic
    block's precision to a legal extreme (log10_A at its prior bound) still
    factorizes -- PD holds because the exact prior precision is present."""
    t = _transport_for(psrs[0], psrs, 0, origin="zero")

    nominal = ds.sample_uniform(t.params)
    t.validate(nominal)                              # does not raise

    extreme = dict(nominal)
    for key in t.params:
        if key.endswith("_log10_A"):
            lo, hi = ds.getprior_uniform(key)
            extreme[key] = hi                        # smallest prior variance
    diag = t.validate(extreme)                       # still PD
    assert diag["chol_diag_min"] > 0.0


# ==========================================================================
# ExtSignal-subtracted origin
# ==========================================================================


class _FakeExtSignal:
    """Minimal ExtSignal duck for origin_extsignals tests: .Fs, .coeffs, .name."""

    def __init__(self, Fs, kext, name="cw"):
        self.Fs, self.name = Fs, name

        def coeffs(params):
            return kh.jnp.asarray(
                [[params[f"{name}_c{j}"] for j in range(kext)] for _ in Fs])

        coeffs.params = [f"{name}_c{j}" for j in range(kext)]
        self.coeffs = coeffs


def test_extsignal_subtracted_centering_matches_manual(psr, metamath_backend):
    r0 = np.asarray(psr.residuals, dtype=float)
    ntoa = r0.shape[0]
    F = r0[:, None] * np.array([[1.0, 0.5, -0.3]])
    rng = np.random.default_rng(3)
    Fext = rng.standard_normal((ntoa, 2))
    es = _FakeExtSignal([Fext], 2, name="cw")
    ref = _diag_ref(psr)

    t = tr.Transport([_const_block(F, [1.0, 1.0, 1.0], name="timing")],
                     reference_noise=ref, reference_residual=r0, origin="conditional_mode",
                     origin_extsignals=[es], psr_slot=0)
    assert set(["cw_c0", "cw_c1"]).issubset(set(t.params))

    params = {"cw_c0": 0.7, "cw_c1": -0.3}
    q, _ = t.apply(params, kh.jnp.zeros(3))

    n0 = np.asarray(psr.toaerrs) ** 2
    A = F.T @ (F / n0[:, None]) + np.eye(3)
    b0 = F.T @ (r0 / n0)
    E0 = F.T @ (Fext / n0[:, None])
    mu = np.linalg.solve(A, b0 - E0 @ np.array([0.7, -0.3]))
    assert np.allclose(np.asarray(q), mu)
    assert t.diagnostics()["origin_extsignals"] == ["cw"]

    with pytest.raises(ValueError, match="origin_extsignals requires origin"):
        tr.Transport([_const_block(F, [1.0, 1.0, 1.0])], reference_noise=ref,
                     origin="zero", origin_extsignals=[es])


def _timing_transports(psrs, extsignals, *, slots=(0, 1), k=1):
    """One k-column block per pulsar; `extsignals[i]` is the ExtSignal list
    of pulsar i."""
    out = []
    for i, slot in enumerate(slots):
        r0 = np.asarray(psrs[i].residuals, dtype=float)
        F = r0[:, None] * np.array([[1.0, 0.5, -0.3][:k]])
        out.append(tr.Transport(
            [_const_block(F, np.ones(k), name="timing")],
            reference_noise=_diag_ref(psrs[i]), reference_residual=r0,
            origin_extsignals=extsignals[i], psr_slot=slot))
    return out


def _fake_extsignal(psrs, kext, name="cw", seed=4):
    rng = np.random.default_rng(seed)
    return _FakeExtSignal(
        [rng.standard_normal((len(p.residuals), kext)) for p in psrs[:2]],
        kext, name=name)


def test_array_transport_batches_extsignal_centering(psrs, metamath_backend):
    """ArrayTransport.apply equals stacking per-pulsar Transport.apply, with
    the ExtSignals summed into the translation and absent from ldJ."""
    esa = _fake_extsignal(psrs, 2, name="cwa", seed=4)
    esb = _fake_extsignal(psrs, 2, name="cwb", seed=5)
    transports = _timing_transports(psrs, [[esa, esb]] * 2, k=3)
    at = tr.ArrayTransport(transports)

    assert set(esa.coeffs.params + esb.coeffs.params) <= set(at.params)
    assert at.diagnostics()["origin_extsignals"] == ["cwa", "cwb"]

    params = {"cwa_c0": 0.7, "cwa_c1": -0.3, "cwb_c0": 0.2, "cwb_c1": 0.3}
    xi = kh.jnp.zeros((2, 3))
    q_batch, ldJ_batch = at.apply(params, xi)
    q_loop, ldJ_loop = zip(*[t.apply(params, xi[i])
                             for i, t in enumerate(transports)])
    np.testing.assert_allclose(q_batch, np.stack(q_loop), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ldJ_batch, sum(ldJ_loop), rtol=1e-12)

    q0, ldJ0 = at.apply(dict.fromkeys(params, 0.0), xi)
    assert np.linalg.norm(np.asarray(q_batch) - np.asarray(q0)) > 1e-6
    np.testing.assert_allclose(ldJ_batch, ldJ0, rtol=1e-12)


def test_array_transport_extsignal_consistency_errors(psrs, metamath_backend):
    es = _fake_extsignal(psrs, 1)
    other = _fake_extsignal(psrs, 1, name="other")

    def build(extsignals, **kwargs):
        return tr.ArrayTransport(_timing_transports(psrs, extsignals, **kwargs))

    with pytest.raises(ValueError, match="all-or-none ExtSignal origins"):
        build([[es], None])
    with pytest.raises(ValueError, match="number of ExtSignals"):
        build([[es, other], [es]])
    with pytest.raises(ValueError, match="same coeffs callable"):
        build([[es], [_fake_extsignal(psrs, 1)]])
    other.coeffs = es.coeffs
    with pytest.raises(ValueError, match="names disagree"):
        build([[es], [other]])
    # both pulsars claim slot 0, so the basis of slot 0 must fit either
    r1 = np.asarray(psrs[1].residuals)[:, None]
    swapped = _FakeExtSignal([r1], 1)
    swapped.coeffs = es.coeffs
    with pytest.raises(ValueError, match="psr_slot=i"):
        build([[es], [swapped]], slots=(0, 0))


def test_array_transport_validate_rejects_bad_coeff_shape(psrs, metamath_backend):
    es = _fake_extsignal(psrs, 2)

    def bad(params):
        return kh.jnp.asarray([params["cw_c0"], params["cw_c1"]])  # (2,) not (2, 2)
    bad.params = es.coeffs.params
    es.coeffs = bad
    at = tr.ArrayTransport(_timing_transports(psrs, [[es]] * 2))
    with pytest.raises(ValueError, match=r"coeffs\(params\) has shape"):
        at.validate({"cw_c0": 0.1, "cw_c1": -0.2})


def test_transport_rejects_1d_extsignal_basis(psr, metamath_backend):
    es = _FakeExtSignal([np.asarray(psr.residuals)], 1)
    with pytest.raises(ValueError, match="must be 2-D"):
        _timing_transports([psr], [[es]], slots=(0,))


def test_decenter_sugar_centers_extsignals(psrs, metamath_backend):
    model = R.decenter_extsignal_cw(psrs)
    at = _decenter_transport(model)
    cw_names = set(model.extsignals[0].params)  # includes {psr}_cw_phi_psr
    assert cw_names
    assert cw_names <= set(at.params)
    assert cw_names <= set(at.as_reparam().params)
    assert at.diagnostics()["origin_extsignals"] == ["cw"]


def test_decenter_sugar_without_extsignals_unchanged_params(psrs, metamath_backend):
    """No ExtSignal names appear on a GP-only decenter transport."""
    model = R.decenter_intrinsic_rn(psrs)
    at = _decenter_transport(model)
    assert "origin_extsignals" not in at.diagnostics()
    cw_names = set(R.decenter_extsignal_cw(psrs).extsignals[0].params)
    assert cw_names.isdisjoint(at.params)


def test_explicit_transport_does_not_absorb_likelihood_extsignals(psrs, metamath_backend):
    """Caller-owned transport= is not rewritten from al.extsignals."""
    T = ds.getspan(psrs)
    commongp = ds.makecommongp_fourier(psrs, ds.powerlaw, components=10, T=T, name="rednoise")
    # Same frozen-WN skeleton as recipes._psl_skeleton (required so
    # reference_noise_frozen(..., params0={}) succeeds).
    psls = [
        ds.PulsarLikelihood(
            [
                p.residuals,
                ds.makenoise_measurement(p, p.noisedict),
                ds.makegp_ecorr(p, p.noisedict),
                ds.makegp_timing(p, svd=True),
            ]
        )
        for p in psrs
    ]
    cw = ds.makecw_extsignal(psrs, components=8, T=T, pulsarterm=True, name="cw")
    per = []
    for i, psl in enumerate(psls):
        per.append(
            tr.Transport(
                [tr.gp_block(commongp, psr_slot=i)],
                reference_noise=tr.reference_noise_frozen(psl.N, params0={}, description=f"n{i}"),
                reference_residual=np.asarray(psl.y),
                origin="conditional_mode",
            )
        )
    at = tr.ArrayTransport(per)
    al = ds.ArrayLikelihood(psls, commongp=commongp, transport=at, extsignals=[cw])
    assert "origin_extsignals" not in al.transport.diagnostics()
    assert set(cw.params).isdisjoint(al.transport.params)


def test_apply_grad_log10_h0_is_the_centering_path(psrs, metamath_backend):
    """d(apply)/d(cw_log10_h0) is finite, matches FD, and is absent without centering."""
    model = R.decenter_extsignal_cw(psrs)
    at = _decenter_transport(model)
    name = "cw_log10_h0"
    assert name in at.params
    np.random.seed(0)
    p0 = ds.sample_uniform(list(at.params))
    p0[name] = -6.0  # loud enough that dμ/d log10_h0 is not ~0
    xi = kh.jnp.zeros((at.npsr, at.dimension))

    def mean_norm(x):
        q = dict(p0)
        q[name] = x
        a, _ = at.apply(q, xi)
        return kh.jnp.sum(a * a)

    x0 = float(p0[name])
    g = float(jax.grad(mean_norm)(x0))
    assert np.isfinite(g)
    assert abs(g) > 1e-8
    eps = 1e-5
    fd = float((mean_norm(x0 + eps) - mean_norm(x0 - eps)) / (2 * eps))
    np.testing.assert_allclose(g, fd, rtol=2e-3, atol=1e-3)

    # Same model, caller-owned transport without origin_extsignals: zero.
    psls, commongp = model.psls, model.commongp
    per = []
    for i, psl in enumerate(psls):
        blocks = [tr.gp_block(commongp, psr_slot=i)]
        per.append(
            tr.Transport(
                blocks,
                reference_noise=tr.reference_noise_frozen(psl.N, params0={}, description=f"n{i}"),
                reference_residual=np.asarray(psl.y),
                origin="conditional_mode",
            )
        )
    at_bare = tr.ArrayTransport(per)
    assert name not in at_bare.params

    def mean_norm_bare(x):
        q = dict(p0)
        q[name] = x
        a, _ = at_bare.apply(q, xi)
        return kh.jnp.sum(a * a)

    assert abs(float(jax.grad(mean_norm_bare)(x0))) < 1e-12


# ==========================================================================
# Batched conditioner
# ==========================================================================

@pytest.mark.parametrize("recipe", DECENTER_RECIPES)
def test_array_conditioner_equals_the_per_pulsar_rows(psrs, metamath_backend, recipe):
    transport = _decenter_transport(getattr(R, recipe)(psrs))
    for _ in range(5):
        params = ds.sample_uniform(transport.params)
        np.testing.assert_array_equal(
            transport._conditioner_precision(params),
            np.stack([t._precision(params) for t in transport.transports]))
    transport.validate(params)


def test_array_conditioner_evaluates_a_shared_prior_once(psrs, metamath_backend):
    """Rows of one array-GP prior are evaluated as a batch; independently
    built per-pulsar blocks are stacked."""
    gp, calls = _commongp(psrs), []

    def getN(params):
        calls.append(1)
        return gp.Phi.getN(params)
    getN.params = gp.Phi.getN.params
    counted = types.SimpleNamespace(F=gp.F, index=gp.index, gpname=gp.gpname,
                                    Phi=types.SimpleNamespace(getN=getN))

    def transports(make_gp):
        return [tr.Transport([tr.gp_block(make_gp(), psr_slot=i)],
                             reference_noise=tr.reference_noise(p), origin="zero")
                for i, p in enumerate(psrs)]

    params = ds.sample_uniform(getN.params)
    shared = tr.ArrayTransport(transports(lambda: counted))
    batched = shared._conditioner_precision(params)
    assert len(calls) == 1

    separate = tr.ArrayTransport(transports(lambda: _commongp(psrs)))
    np.testing.assert_array_equal(separate._conditioner_precision(params), batched)

    # a transport over the first pulsars only takes the leading rows
    subset = tr.ArrayTransport(shared.transports[:2])
    np.testing.assert_array_equal(subset._conditioner_precision(params), batched[:2])


# ==========================================================================
# Bake precision is independent of the sampling (working) dtype
# ==========================================================================

def _with_float32_working(build):
    ds.utils.config(backend="jax", factor="cholesky", working=jax.numpy.float32)
    try:
        return build()
    finally:
        ds.utils.config(backend="jax", factor="cholesky")


def test_func_working_override_beats_the_float32_config(psrs, cholesky_backend):
    """`metamatrix.func(..., working=float64)` materializes in float64 even
    under `config(working=float32)`; without the override the config wins."""
    model = R.decenter_intrinsic_rn(psrs)
    N = model.psls[0].N
    rhs = np.asarray(model.psls[0].y, dtype=np.float64)

    def build():
        return (metamatrix.func(N.make_solve)(rhs, params={})[0],
                metamatrix.func(N.make_solve,
                                working=jax.numpy.float64)(rhs, params={})[0])
    default, forced = _with_float32_working(build)
    assert default.dtype == jax.numpy.float32
    assert forced.dtype == jax.numpy.float64


def test_bake_is_float64_under_float32_working(psrs, cholesky_backend):
    """G0/b0 and the conditioner precision are baked in float64 regardless of
    the working dtype, and the float32-config bake matches the float64 one.

    Before this guarantee a float32 solve through the timing-model Woodbury
    left G0 indefinite (lambda_min ~ -1e-5 lambda_max), so G0 + diag(p) went
    indefinite for legal hyperparameters and NUTS saw NaN log-densities."""
    m64 = R.decenter_intrinsic_rn_global_hd(psrs)
    t64 = _decenter_transport(m64)

    def build():
        return _decenter_transport(R.decenter_intrinsic_rn_global_hd(psrs))
    t32 = _with_float32_working(build)

    assert t32._G0.dtype == jax.numpy.float64
    assert t32._b0.dtype == jax.numpy.float64
    G64, G32 = np.asarray(t64._G0), np.asarray(t32._G0)
    scale = np.max(np.abs(G64))
    assert np.max(np.abs(G32 - G64)) <= 1e-10 * scale
    for G in G32:
        lam = np.linalg.eigvalsh(G)
        assert lam[0] >= -tr._G0_PSD_RTOL * lam[-1]

    # conditioner precision: float64 and twice differentiable at the clipped
    # low-amplitude edge (phi = 1e-18 s^2, where a float32 phi**-3 overflows)
    hyper = ds.sample_uniform(t32.params)
    name = next(p for p in t32.params if p.endswith("log10_A"))

    def precision_sum(x):
        return jax.numpy.sum(t32._conditioner_precision({**hyper, name: x}))
    pinv = t32._conditioner_precision(hyper)
    assert pinv.dtype == jax.numpy.float64
    for x in (-20.0, -14.0):
        h = jax.hessian(precision_sum)(jax.numpy.asarray(x))
        assert np.isfinite(float(h))


def test_indefinite_reference_gram_raises_at_construction(psrs, metamath_backend):
    """A reference-noise solve too inaccurate to bake from is diagnosed at
    construction instead of surfacing as NaN factorizations at runtime."""
    model = R.decenter_intrinsic_rn(psrs)
    block = tr.gp_block(model.commongp, psr_slot=0)

    class Flipped:
        description = "sign-flipped solve"

        def solve(self, rhs):
            return -np.asarray(rhs), 0.0

    with pytest.raises(ValueError, match="indefinite"):
        tr.Transport([block], reference_noise=Flipped(), origin="zero")


# ==========================================================================
# Delay signals in the reference residual
# ==========================================================================

def _sin_delay(toas, log10_amp):
    # JAX, not NumPy: apply is differentiated, and clogL traces this residual.
    return 10.0 ** log10_amp * kh.jnp.sin(2.0 * kh.jnp.pi * toas / 3.0e7)


def _live_residual(psr):
    """residuals - sinusoidal delay, with a shared `log10_amp` parameter."""
    delay = ds.makedelay(psr, _sin_delay, name="toy", common=["log10_amp"])

    def residual(params):
        return kh.jnp.asarray(psr.residuals) - delay(params)
    residual.params = list(delay.params)
    return residual


def _delay_block(psr):
    """Two columns, one of them the delay's own sinusoid, so d(mu)/d(amp)
    cannot vanish by being orthogonal to the basis."""
    toas = np.asarray(psr.toas, dtype=np.float64)
    F = np.column_stack([
        np.sin(2.0 * np.pi * toas / 3.0e7),
        np.ones_like(toas),
    ])
    return _const_block(F, np.ones(F.shape[1]), name="rednoise")


def _delay_transport(psr, residual, extsignals=None, slot=0):
    return tr.Transport(
        [_delay_block(psr)],
        reference_noise=_diag_ref(psr),
        reference_residual=residual,
        origin_extsignals=extsignals,
        psr_slot=slot)


def test_live_residual_matches_the_frozen_array(psr, metamath_backend):
    """A transport with a live residual, applied at theta, matches one baked
    from the constant array r(theta)."""
    residual = _live_residual(psr)
    live = _delay_transport(psr, residual)
    assert live._residual_fn is not None
    assert live._N0mW.dtype == kh.bake_dtype()
    assert "log10_amp" in live.params
    assert "log10_amp" in live.as_reparam().params

    theta = -7.0
    frozen = _delay_transport(psr, np.asarray(residual({"log10_amp": theta})))
    assert frozen._residual_fn is None
    assert "log10_amp" not in frozen.params

    params = {"log10_amp": theta}
    xi = kh.jnp.asarray(np.array([0.3, -0.1]))
    q_live, ld_live = live.apply(params, xi)
    q_frozen, ld_frozen = frozen.apply(params, xi)
    np.testing.assert_allclose(q_live, q_frozen, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(ld_live), float(ld_frozen), rtol=1e-12)
    # validate / diagnostics do not read the baked b0, so a live residual
    # must still pass them.
    diag = live.validate(params)
    assert diag["origin"] == "conditional_mode"
    assert np.isfinite(diag["chol_diag_min"])


def test_softclip_bounds_a_live_origin(psr, metamath_backend):
    """With a live residual the origin is evaluated at theta and then
    soft-clipped: q(xi=0) = zmax * tanh(mu(theta) / zmax)."""
    residual = _live_residual(psr)
    plain = _delay_transport(psr, residual)
    xi = kh.jnp.zeros(plain.dimension)
    mus = [np.asarray(plain.apply({"log10_amp": a}, xi)[0]) for a in (-7.0, -6.0)]
    assert not np.allclose(mus[0], mus[1])
    zmax = 0.5 * float(np.abs(mus[0]).max())      # the clip bites

    clipped = tr.Transport(
        [_delay_block(psr)], reference_noise=_diag_ref(psr),
        reference_residual=residual, softclip={"rednoise": zmax})
    for a, mu in zip((-7.0, -6.0), mus):
        q, ldJ = clipped.apply({"log10_amp": a}, xi)
        np.testing.assert_allclose(q, zmax * np.tanh(mu / zmax), rtol=1e-12)
        np.testing.assert_allclose(
            float(ldJ), float(plain.apply({"log10_amp": a}, xi)[1]), rtol=1e-12)
    assert np.abs(np.asarray(q)).max() < zmax


def test_apply_grad_delay_amplitude_is_the_centering_path(psr, metamath_backend):
    """d(apply)/d(log10_amp) is finite, nonzero, and matches a finite difference."""
    t = _delay_transport(psr, _live_residual(psr))
    name = "log10_amp"
    assert name in t.params
    x0 = -6.0
    xi = kh.jnp.zeros(t.dimension)

    def first_coeff(x):
        q, _ = t.apply({name: x}, xi)
        return q[0]

    g = float(jax.grad(first_coeff)(x0))
    assert np.isfinite(g)
    assert abs(g) > 1e-8
    eps = 1e-5
    fd = float((first_coeff(x0 + eps) - first_coeff(x0 - eps)) / (2 * eps))
    np.testing.assert_allclose(g, fd, rtol=2e-3, atol=1e-8)


def test_parameter_free_delay_matches_hand_subtraction(psr, metamath_backend):
    """A parameter-free delay is folded at construction. `recipes.delay` uses
    this same delay; subtracting it by hand gives the same baked transport."""
    delay = ds.makedelay(psr, R._toy_delay, name="toydelay")
    y = metamath.CompoundDelay(np.asarray(psr.residuals), [delay])
    assert list(getattr(y, "params", [])) == []
    hand = np.asarray(psr.residuals) - np.asarray(delay({}))
    baked = _delay_transport(psr, y)
    manual = _delay_transport(psr, hand)
    assert baked._residual_fn is None
    assert baked.params == manual.params
    np.testing.assert_allclose(np.asarray(baked._b0), np.asarray(manual._b0),
                               rtol=1e-12, atol=0.0)
    xi = kh.jnp.zeros(baked.dimension)
    q_baked, ld_baked = baked.apply({}, xi)
    q_manual, ld_manual = manual.apply({}, xi)
    np.testing.assert_allclose(q_baked, q_manual, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(ld_baked), float(ld_manual), rtol=1e-12)


def test_array_transport_mixes_live_and_constant_residuals(psrs, metamath_backend):
    """Only some pulsars carry a delay. Live rows are filled per pulsar;
    constant rows stay on the baked b0 and do not move with the delay."""
    residual = _live_residual(psrs[0])
    transports = [
        _delay_transport(psrs[0], residual, slot=0),
        _delay_transport(psrs[1], np.asarray(psrs[1].residuals), slot=1),
    ]
    at = tr.ArrayTransport(transports)
    assert at._live == [0]
    assert "log10_amp" in at.params

    params = {"log10_amp": -7.5}
    xi = kh.jnp.asarray(np.array([[0.2, -0.1], [-0.4, 0.3]]))
    q, ldJ = at.apply(params, xi)
    q_rows, ld_rows = zip(*(t.apply(params, xi[i]) for i, t in enumerate(transports)))
    np.testing.assert_allclose(q, np.stack(q_rows), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ldJ, sum(ld_rows), rtol=1e-12)

    q2, ld2 = at.apply({"log10_amp": -5.0}, xi)
    np.testing.assert_allclose(q[1], q2[1], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ldJ, ld2, rtol=1e-12)
    assert np.max(np.abs(np.asarray(q[0]) - np.asarray(q2[0]))) > 1e-8
    at.validate(params)


def test_live_residual_and_extsignal_together(psrs, metamath_backend):
    """A delay and an ExtSignal both move the centering mean, and a live
    residual at theta matches the same transport baked at r(theta)."""
    residual = _live_residual(psrs[0])
    es = _fake_extsignal(psrs, 2)
    theta = -6.5
    live = [
        _delay_transport(psrs[0], residual, extsignals=[es], slot=0),
        _delay_transport(psrs[1], np.asarray(psrs[1].residuals), extsignals=[es], slot=1),
    ]
    frozen = [
        _delay_transport(psrs[0], np.asarray(residual({"log10_amp": theta})),
                         extsignals=[es], slot=0),
        live[1],
    ]
    params = {"log10_amp": theta, "cw_c0": 0.4, "cw_c1": -0.2}
    xi = kh.jnparray(np.array([[0.2, -0.1], [0.0, 0.3]]))
    q_live, ld_live = tr.ArrayTransport(live).apply(params, xi)
    q_frozen, ld_frozen = tr.ArrayTransport(frozen).apply(params, xi)
    np.testing.assert_allclose(q_live, q_frozen, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ld_live, ld_frozen, rtol=1e-12)

    at = tr.ArrayTransport(live)
    assert "log10_amp" in at.params
    assert set(es.coeffs.params) <= set(at.params)
    q0, ld0 = at.apply({**params, "cw_c0": 0.0, "cw_c1": 0.0}, xi)
    assert np.linalg.norm(np.asarray(q_live) - np.asarray(q0)) > 1e-6
    np.testing.assert_allclose(ld_live, ld0, rtol=1e-12)


def _psl_with_optional_delay(psr, delay):
    args = [
        psr.residuals,
        ds.makenoise_measurement(psr, psr.noisedict),
        ds.makegp_ecorr(psr, psr.noisedict),
        ds.makegp_timing(psr, svd=True),
    ]
    if delay is not None:
        args.append(delay)
    return ds.PulsarLikelihood(args)


def test_decenter_clogl_with_delay_matches_plain_plus_jacobian(psrs, metamath_backend):
    """clogL(decenter=True) at xi equals plain clogL at the transported
    coefficients plus the Jacobian term. The delay amplitude moves q."""
    subset = psrs[:2]
    delays = [ds.makedelay(p, _sin_delay, name="toy", common=["log10_amp"]) for p in subset]
    psls = [_psl_with_optional_delay(p, d) for p, d in zip(subset, delays)]
    T = ds.getspan(subset)

    def commongp():
        return ds.makecommongp_fourier(subset, ds.powerlaw, components=8, T=T, name="rednoise")

    plain = ds.ArrayLikelihood(psls, commongp=commongp())
    decent = ds.ArrayLikelihood(psls, commongp=commongp(), decenter=True)
    transport = _decenter_transport(decent)
    assert "log10_amp" in transport.params
    assert all(t._residual_fn is not None for t in transport.transports)

    keys = [next(iter(t.index)) for t in transport.transports]
    hyper = [p for p in decent.clogL.params
             if "_coefficients(" not in p and p != "log10_amp"]
    np.random.seed(20261210)
    for amp in (-9.0, -7.0, -6.0):
        params = ds.sample_uniform(hyper)
        params["log10_amp"] = amp
        xi_rows = [np.random.randn(transport.dimension) for _ in keys]
        params_xi = dict(params)
        for key, row in zip(keys, xi_rows):
            params_xi[key] = row
        xi = kh.jnparray(np.stack(xi_rows))
        q, ldJ = transport.apply(params_xi, xi)
        params_q = dict(params)
        for key, row in zip(keys, np.asarray(q)):
            params_q[key] = row

        decent_val = float(decent.clogL(params_xi)[0])
        plain_val = float(plain.clogL(params_q))
        np.testing.assert_allclose(decent_val, plain_val + float(ldJ), rtol=1e-9, atol=1e-6)

    # xi = 0 isolates the centering mean. This toy sinusoid barely overlaps
    # the Fourier basis, so the shift is small, but it is the delay.
    base = dict(params)
    base["log10_amp"] = -8.0
    loud = dict(base)
    loud["log10_amp"] = -4.0
    xi0 = kh.jnp.zeros((transport.npsr, transport.dimension))
    q_loud, _ = transport.apply(loud, xi0)
    q_quiet, _ = transport.apply(base, xi0)
    assert np.max(np.abs(np.asarray(q_loud) - np.asarray(q_quiet))) > 1e-12
