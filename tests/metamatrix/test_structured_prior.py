"""Separable Fourier prior: `Gamma kron diag(phi)` without the dense matrix."""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import discovery as ds
from discovery import metamath
from discovery.structured import SeparableFourierPrior, separable_contrib


@pytest.fixture
def metamath_backend():
    ds.config(kernels="metamath")
    yield
    ds.config(kernels="matrix")


def _spd_orf(npsr, seed=0):
    a = np.random.default_rng(seed).normal(size=(npsr, npsr))
    return a @ a.T + npsr * np.eye(npsr)


def _dense_logprior(c, Phi):
    """Reference: solve + slogdet on a dense covariance."""
    flat = c.reshape(-1)
    return -0.5 * flat @ jnp.linalg.solve(Phi, flat) - 0.5 * jnp.linalg.slogdet(Phi)[1]


def _kron_logprior(c, orf, phi):
    """The dense reference on the pulsar-major covariance `orf kron diag(phi)`."""
    return _dense_logprior(c, jnp.kron(jnp.asarray(orf), jnp.diag(phi)))


def _untagged(f, df, log10_A, gamma):
    return ds.powerlaw(f, df, log10_A, gamma)


def _hd_gp(psrs, prior, orfs=ds.hd_orf):
    return ds.makeglobalgp_fourier(psrs, prior, orfs, components=5, T=ds.getspan(psrs), name="gw")


def _hd_model(psrs, prior):
    return ds.ArrayLikelihood(
        [ds.PulsarLikelihood([psr.residuals,
                              ds.makenoise_measurement(psr, psr.noisedict),
                              ds.makegp_timing(psr, svd=True)])
         for psr in psrs],
        commongp=ds.makecommongp_fourier(psrs, ds.powerlaw, components=8, T=ds.getspan(psrs),
                                         name="rednoise"),
        globalgp=_hd_gp(psrs, prior))


def _prior_nodes(model):
    prior = metamath.CompoundGP([model.commongp, model.globalgp]).prior
    return [getattr(node, "description", None) or "" for node in prior.values()]


@pytest.mark.parametrize("npsr,width", [(2, 4), (3, 8), (8, 12)])
def test_separable_matches_dense(npsr, width):
    rng = np.random.default_rng(1)
    orf = _spd_orf(npsr, seed=2)
    prior = SeparableFourierPrior.build(orf, None)
    c = jnp.asarray(rng.normal(size=(npsr, width)))
    logphi = jnp.asarray(rng.normal(size=width))

    def separable(c, logphi):
        return separable_contrib(c, jnp.exp(logphi), prior.orf_cholesky, prior.orf_logdet)

    def dense(c, logphi):
        return _kron_logprior(c, orf, jnp.exp(logphi))

    np.testing.assert_allclose(separable(c, logphi), dense(c, logphi), rtol=2e-12)
    for got, ref in zip(jax.grad(separable, argnums=(0, 1))(c, logphi),
                        jax.grad(dense, argnums=(0, 1))(c, logphi)):
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)


def test_marginal_precision_matches_dense_diagonal():
    orf, phi = _spd_orf(3, seed=4), jnp.exp(jnp.linspace(-2.0, 1.0, 5))
    spectrum = lambda params: params["phi"]
    spectrum.params = ["phi"]
    prior = SeparableFourierPrior.build(orf, spectrum)
    assert prior.params == ["phi"]
    np.testing.assert_allclose(prior.marginal_precision({"phi": phi}),
                               (1.0 / np.diag(np.kron(orf, np.diag(phi)))).reshape(3, 5),
                               rtol=1e-14)


@pytest.mark.parametrize("orf", [
    np.array([[1.0, 2.0], [2.0, 1.0]]),     # symmetric, indefinite
    np.array([[2.0, 0.4], [0.1, 1.5]]),     # asymmetric
])
def test_build_rejects_non_spd_orf(orf):
    with pytest.raises(np.linalg.LinAlgError):
        SeparableFourierPrior.build(orf, None)


def test_factory_attaches_separable_prior(psrs):
    def indefinite_orf(pos1, pos2):
        return 1.0 if np.all(pos1 == pos2) else 2.0

    assert _hd_gp(psrs, ds.powerlaw).separable_prior.spectrum.params == ["gw_log10_A", "gw_gamma"]
    assert not hasattr(_hd_gp(psrs, _untagged), "separable_prior")
    assert not hasattr(_hd_gp(psrs, ds.powerlaw_cutoff), "separable_prior")
    assert not hasattr(_hd_gp(psrs, ds.powerlaw, indefinite_orf), "separable_prior")
    assert not hasattr(_hd_gp(psrs, [ds.powerlaw, ds.powerlaw], [ds.hd_orf, ds.monopole_orf]),
                       "separable_prior")


def test_mixed_logprior_node_selection(psrs, metamath_backend):
    nodes = _prior_nodes(_hd_model(psrs, ds.powerlaw))
    assert any("separable logprior" in text for text in nodes)
    assert not any("dense logprior" in text for text in nodes)

    nodes = _prior_nodes(_hd_model(psrs, _untagged))
    assert any("analytic-inverse logprior" in text for text in nodes)
    assert not any("separable logprior" in text for text in nodes)


def test_one_factor_lu_matches_dense():
    rng = np.random.default_rng(8)
    a = rng.normal(size=(12, 12))
    phi = a @ a.T + 0.1 * np.eye(12)
    phi[0, 1] += 0.2    # nonsingular, not symmetric
    c = jnp.asarray(rng.normal(size=(3, 4)))
    np.testing.assert_allclose(metamath.dense_coefficient_logprior(c, jnp.asarray(phi)),
                               _dense_logprior(c, jnp.asarray(phi)),
                               rtol=2e-12)


def test_analytic_inverse_matches_dense():
    orf, phi = _spd_orf(3, seed=9), jnp.exp(jnp.linspace(-1.0, 0.5, 6))
    cov = np.kron(orf, np.diag(phi))
    c = jnp.asarray(np.random.default_rng(10).normal(size=(3, 6)))
    np.testing.assert_allclose(
        metamath.inverse_coefficient_logprior(c, jnp.asarray(np.linalg.inv(cov)),
                                              np.linalg.slogdet(cov)[1]),
        _kron_logprior(c, orf, phi), rtol=2e-12)


def test_clogL_separable_matches_dense(psrs, metamath_backend):
    separable = _hd_model(psrs, ds.powerlaw).clogL
    dense = _hd_model(psrs, _untagged).clogL
    assert separable.params == dense.params

    rng = np.random.default_rng(0)
    p0 = ds.sample_uniform([par for par in dense.params if not par.endswith(")")])
    for par in dense.params:
        if par.endswith(")"):
            p0[par] = 1e-6 * rng.normal(size=int(par[par.index("(") + 1:-1]))

    np.testing.assert_allclose(separable(p0), dense(p0), rtol=1e-12)
    got, ref = jax.grad(separable)(p0), jax.grad(dense)(p0)
    for par in dense.params:
        np.testing.assert_allclose(got[par], ref[par], rtol=1e-7, err_msg=par)
