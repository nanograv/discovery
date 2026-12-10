"""clogL must centre each compounded GP on its own prior mean.

A globalgp, or a list of commongps, is wrapped in a CompoundGP. That wrapper
dropped ``means``, so the coefficient prior fell back to zero and the mean
parameters disappeared from ``clogL.params``. The reference is the mean-aware
residual formula: white-noise residual plus a Gaussian prior on ``c - a0``.
"""

import numpy as np
import pytest
import jax.numpy as jnp

import discovery as ds


class MockPulsar:
    """Minimal pulsar: TOAs, residuals, errors, and a sky position. No feather file."""

    def __init__(self, name, ntoas, pos, rng):
        self.name = name
        self.toas = np.linspace(53000.0, 53000.0 + 2.0 * 365.25, ntoas)
        self.toaerrs = np.full(ntoas, 5e-7)
        self.residuals = rng.normal(scale=1e-7, size=ntoas)
        self.pos = np.asarray(pos, dtype=float)
        self.freqs = np.full(ntoas, 1400.0)


def _means(f, df, mean_amp):
    return mean_amp * 1e-7 * jnp.ones_like(f) / (1.0 + jnp.arange(f.shape[0]))


def _pulsars():
    rng = np.random.default_rng(10)
    return [
        MockPulsar("A", 16, [1.0, 0.0, 0.0], rng),
        MockPulsar("B", 16, [0.0, 1.0, 0.0], rng),
    ]


def _white_psl(psr):
    noise = ds.makenoise_measurement_simple(
        psr, {f"{psr.name}_efac": 1.0}, add_equad=False
    )
    return ds.PulsarLikelihood([psr.residuals, noise])


def _model(psrs, kind):
    """The configurations that used to drop means, plus the GPs in basis order."""
    T = ds.getspan(psrs)
    psls = [_white_psl(psr) for psr in psrs]
    if kind == "with_globalgp":
        common = ds.makecommongp_fourier(
            psrs, ds.powerlaw, components=3, T=T, name="rednoise",
            means=_means, meansname="mm",
        )
        glob = ds.makeglobalgp_fourier(
            psrs, ds.powerlaw, ds.hd_orf, components=2, T=T, name="gw",
        )
        gps = [common, glob]
        like = ds.ArrayLikelihood(psls, commongp=common, globalgp=glob)
    elif kind == "commongp_list":
        red = ds.makecommongp_fourier(
            psrs, ds.powerlaw, components=3, T=T, name="rednoise",
            means=_means, meansname="mm",
        )
        dm = ds.makecommongp_fourier(
            psrs, ds.powerlaw, components=2, T=T, name="dm",
        )
        gps = [red, dm]
        like = ds.ArrayLikelihood(psls, commongp=[red, dm])
    elif kind == "globalgp_means":
        common = ds.makecommongp_fourier(
            psrs, ds.powerlaw, components=3, T=T, name="rednoise",
        )
        glob = ds.makeglobalgp_fourier(
            psrs, ds.powerlaw, ds.hd_orf, components=2, T=T, name="gw",
            means=_means, meansname="gwm",
        )
        gps = [common, glob]
        like = ds.ArrayLikelihood(psls, commongp=common, globalgp=glob)
    else:
        raise ValueError(kind)
    return like, gps


def _basis(gp):
    F = getattr(gp, "F", None)
    if isinstance(F, (tuple, list)):
        return F
    return gp.Fs


def _coeff_and_mean(gp, params):
    basis = _basis(gp)
    npsr, k = len(basis), basis[0].shape[1]
    c = np.stack([np.asarray(params[name], dtype=np.float64) for name in gp.index])
    mean = getattr(gp, "means", None)
    if mean is None:
        a0 = np.zeros((npsr, k))
    else:
        a0 = np.asarray(mean(params), dtype=np.float64)
        if a0.ndim == 1:
            a0 = a0.reshape(npsr, k)
    assert c.shape == (npsr, k)
    assert a0.shape == (npsr, k)
    return c, a0, basis


def _logprior(gp, c, a0, params):
    """Gaussian log-density of ``c`` centred on ``a0``."""
    delta = c - a0
    phi = np.asarray(gp.Phi.getN(params), dtype=np.float64)
    if phi.shape == c.shape:
        return -0.5 * np.sum(delta**2 / phi) - 0.5 * np.sum(np.log(2 * np.pi * np.abs(phi)))
    flat = delta.reshape(-1)
    assert phi.shape == (flat.size, flat.size)
    sign, logdet = np.linalg.slogdet(phi)
    assert sign > 0
    return -0.5 * (flat @ np.linalg.solve(phi, flat) + logdet + flat.size * np.log(2 * np.pi))


def mean_aware_clogL(psrs, gps, params):
    """``sum_i[-0.5 r_i^T N_i^{-1} r_i - 0.5 logdet 2 pi N_i] + sum_g log N(c_g; a0_g, Phi_g)``."""
    packed = [_coeff_and_mean(gp, params) for gp in gps]
    logp = 0.0
    for i, psr in enumerate(psrs):
        y = np.asarray(psr.residuals, dtype=np.float64)
        variance = np.asarray(psr.toaerrs, dtype=np.float64) ** 2
        design = np.hstack([np.asarray(basis[i], dtype=np.float64) for _, _, basis in packed])
        coeff = np.concatenate([c[i] for c, _, _ in packed])
        residual = y - design @ coeff
        logp += -0.5 * np.sum(residual**2 / variance) - 0.5 * np.sum(np.log(2 * np.pi * variance))
    for gp, (c, a0, _) in zip(gps, packed):
        logp += _logprior(gp, c, a0, params)
    return logp


def _params(like, gps, rng):
    mean_names = sorted(set().union(
        *(set(gp.means.params) for gp in gps if getattr(gp, "means", None) is not None)
    ))
    assert mean_names, "the model under test must carry a nonzero GP mean"
    params = {}
    for name in sorted(set(like.clogL.params) | set(mean_names)):
        if name.endswith(")"):
            width = int(name[name.rindex("(") + 1:-1])
            params[name] = rng.normal(scale=1e-8, size=width)
        elif name.endswith("log10_A"):
            params[name] = -13.5
        elif name.endswith("gamma"):
            params[name] = 3.2
        elif name.endswith("mean_amp"):
            params[name] = 4.0
        else:
            raise AssertionError(f"unexpected parameter {name}")
    return params, mean_names


@pytest.mark.parametrize("backend", ["matrix", "metamath"])
@pytest.mark.parametrize("kind", ["with_globalgp", "commongp_list", "globalgp_means"])
def test_clogL_keeps_compound_gp_means(backend, kind):
    ds.config(kernels=backend)
    psrs = _pulsars()
    like, gps = _model(psrs, kind)
    params, mean_names = _params(like, gps, np.random.default_rng(1))

    missing = [name for name in mean_names if name not in like.clogL.params]
    assert not missing, f"{backend}/{kind} dropped mean parameters {missing}"

    got = float(np.asarray(like.clogL(params)))
    ref = mean_aware_clogL(psrs, gps, params)
    assert np.isfinite(got)
    assert np.allclose(got, ref, rtol=1e-6, atol=1e-6), (backend, kind, got, ref, got - ref)
