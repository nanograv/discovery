"""`ArrayLikelihood.clogL` in residual form equals the cross form, and never
pushes a GP basis through a noise solve."""

import numpy as np
import pytest

import jax

import discovery as ds
from discovery import metamatrix as mm


CW = dict(log10_h0=-13.0, log10_f0=-8.0, ra=1.0, sindec=0.3, cosinc=0.2,
          psi=0.5, phi_earth=1.0)


@pytest.fixture(autouse=True)
def metamath_backend():
    ds.config(kernels="metamath")
    yield
    ds.config(kernels="matrix")


def _means(f, df, mean_amp):
    return mean_amp * jax.numpy.ones_like(f)


def _scale(params, c):
    return 2.0 * c, c.size * np.log(2.0)
_scale.params = []


def _model(psrs, form, *, fixed_wn=True, ecorr=True, timing=True, components=10,
           globalgp=False, means=None, n_ext=0, **kwargs):
    T = ds.getspan(psrs)
    psls = [ds.PulsarLikelihood(
                [psr.residuals,
                 ds.makenoise_measurement(psr, psr.noisedict if fixed_wn else {}, ecorr=ecorr)]
                + ([ds.makegp_timing(psr, svd=True)] if timing else []))
            for psr in psrs]
    if globalgp:
        kwargs["globalgp"] = ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf,
                                                     components=5, T=T, name="gw")
    if n_ext:
        kwargs["extsignals"] = [
            ds.makecw_extsignal(psrs, components=20, T=T, pulsarterm=False, name=name)
            for name in ("cwa", "cwb")[:n_ext]]
    return ds.ArrayLikelihood(
        psls, commongp=ds.makecommongp_fourier(psrs, ds.powerlaw, components=components,
                                               T=T, name="rednoise", means=means),
        clogl_form=form, **kwargs)


def _draw(params, seed):
    rng = np.random.default_rng(seed)
    p0 = {par: 1e-7 for par in params if par.endswith("mean_amp")}
    for par in params:
        if "_coefficients(" in par:
            p0[par] = 1e-7 * rng.normal(size=int(par[par.index("(") + 1:-1]))
        elif par.startswith("cw"):
            p0[par] = CW[par[4:]] + 0.1 * rng.normal()
    np.random.seed(seed)
    p0.update(ds.sample_uniform([par for par in params if par not in p0]))
    return p0


@pytest.mark.parametrize("kwargs", [
    pytest.param({}, id="commongp"),
    pytest.param(dict(globalgp=True), id="globalgp"),
    pytest.param(dict(means=_means), id="means"),
    pytest.param(dict(n_ext=1), id="one_extsignal"),
    pytest.param(dict(n_ext=2), id="two_extsignals"),
    pytest.param(dict(transform=_scale), id="transform"),
    pytest.param(dict(decenter=True), id="decenter"),
    pytest.param(dict(decenter=True, globalgp=True, n_ext=1), id="decenter+globalgp+extsignal"),
    pytest.param(dict(fixed_wn=False), id="varying_wn"),
    pytest.param(dict(fixed_wn=False, globalgp=True, n_ext=2), id="varying_wn+globalgp+extsignals"),
])
def test_residual_equals_cross(psrs, kwargs):
    cross = _model(psrs, "cross", **kwargs).clogL
    resid = _model(psrs, "residual", **kwargs).clogL
    assert resid.params == cross.params

    for seed in range(3):
        p0 = _draw(cross.params, seed)
        expected, got = cross(p0), resid(p0)
        if isinstance(expected, tuple):          # reparam: (logp, c)
            np.testing.assert_allclose(got[1], expected[1], rtol=1e-12)
            expected, got = expected[0], got[0]
        assert np.isfinite(expected)
        np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_varying_noise_against_diagonal_oracle(psrs):
    """Free EFAC/EQUAD against an explicit diagonal N(theta)."""
    model = _model(psrs, "auto", fixed_wn=False, ecorr=False, timing=False)
    assert model.clogl_form_resolved == "residual"
    clogL = model.clogL
    p0 = _draw(clogL.params, 0)

    phi = np.asarray(model.commongp.Phi.getN(p0))
    expected = 0.0
    for i, psr in enumerate(psrs):
        flags = ds.selection_backend_flags(psr)
        N = np.zeros(len(psr.toas))
        for backend in sorted(set(flags) - {""}):
            efac = p0[f"{psr.name}_{backend}_efac"]
            equad = 10.0 ** p0[f"{psr.name}_{backend}_log10_t2equad"]
            N += (flags == backend) * efac**2 * (psr.toaerrs**2 + equad**2)

        c = p0[next(par for par in clogL.params if par.startswith(f"{psr.name}_rednoise"))]
        r = psr.residuals - np.asarray(model.vsm.Fs[i]) @ c
        expected += -0.5 * np.sum(r**2 / N) - 0.5 * np.sum(np.log(2 * np.pi * N))
        expected += -0.5 * np.sum(c**2 / phi[i]) - 0.5 * np.sum(np.log(2 * np.pi * phi[i]))

    np.testing.assert_allclose(clogL(p0), expected, rtol=1e-9)


@pytest.mark.parametrize("fixed_wn, form", [(True, "cross"), (False, "residual")])
def test_auto_resolves_on_free_noise_parameters(psrs, fixed_wn, form):
    assert _model(psrs, "auto", fixed_wn=fixed_wn).clogl_form_resolved == form


def test_unknown_clogl_form_raises(psrs):
    with pytest.raises(ValueError, match="unknown clogl_form"):
        _model(psrs, "residaul")


def _noise_solve_args(graph):
    return [arg for node in graph.values()
            if isinstance(node, mm.Node) and node.op is mm.Apply
            and node.inputs[0].startswith("Nsolves_")
            for arg in node.inputs[1:]]


def test_residual_graph_never_solves_a_gp_basis(psrs):
    """Inspected before folding: each noise solve consumes only the residual."""
    model = _model(psrs, "auto", fixed_wn=False)
    model.clogL
    make = {"residual": model.vsm.make_residualproduct,
            "cross": model.vsm.make_kernelproduct_gpcomponent}
    args = {form: _noise_solve_args(make[form](model.ys)) for form in make}

    assert len(args["residual"]) == len(psrs)
    assert all(isinstance(make["residual"](model.ys)[arg], mm.Node) for arg in args["residual"])
    assert any(arg.startswith("Fs_") for arg in args["cross"])    # the check discriminates
