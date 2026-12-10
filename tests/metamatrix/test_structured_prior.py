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


def _dense_logprior(c, orf, phi):
    """Reference: solve + slogdet on the dense pulsar-major covariance."""
    Phi, flat = jnp.kron(jnp.asarray(orf), jnp.diag(phi)), c.reshape(-1)
    return -0.5 * flat @ jnp.linalg.solve(Phi, flat) - 0.5 * jnp.linalg.slogdet(Phi)[1]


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
        return _dense_logprior(c, orf, jnp.exp(logphi))

    np.testing.assert_allclose(separable(c, logphi), dense(c, logphi), rtol=2e-12)
    for got, ref in zip(jax.grad(separable, argnums=(0, 1))(c, logphi),
                        jax.grad(dense, argnums=(0, 1))(c, logphi)):
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)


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
    assert any("dense logprior" in text for text in nodes)
    assert not any("separable logprior" in text for text in nodes)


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
