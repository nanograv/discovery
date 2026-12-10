"""Metamath marginal logL must include a GP prior mean.

One tiny model for each likelihood class. The oracle is the dense Gaussian
log N(y; F a0, C), including the -n/2 log(2π) normalization.
"""

import importlib.util
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.linalg import slogdet, solve
from scipy.linalg import block_diag

_mock = importlib.util.spec_from_file_location(
    "_measurement_noise_mockpulsar",
    Path(__file__).with_name("test_measurement_noise.py"),
)
_mock_mod = importlib.util.module_from_spec(_mock)
_mock.loader.exec_module(_mock_mod)
MockPulsar = _mock_mod.MockPulsar

import discovery as ds

NTOAS = 16
COMPONENTS = 2


def _pulsar(name, pos, offset):
    psr = MockPulsar(name, ntoas=NTOAS, nbackends=1)
    psr.toas = np.linspace(50000.0, 51000.0, NTOAS) + offset
    psr.toaerrs = np.full(NTOAS, 0.5)
    psr.pos = np.asarray(pos, dtype=float)
    return psr


def _residuals(phase):
    t = np.linspace(0.0, 1.0, NTOAS)
    return 0.05 * np.sin(2.0 * np.pi * t + phase)


def _mean(f, df, mean_amp):
    return mean_amp * jnp.ones_like(f)


def _value(obj, params):
    return np.asarray(obj(params) if callable(obj) else obj, dtype=np.float64)


def _fill(names, mean_amp):
    """Hyperparameters plus a shifted mean amplitude."""
    params = {}
    mean_names = sorted(n for n in names if "mean" in n)
    amplitudes = {}
    for i, name in enumerate(mean_names):
        amplitudes[name] = mean_amp if len(mean_names) == 1 else (0.2 if i == 0 else -0.35)
    for name in names:
        if name in amplitudes:
            params[name] = amplitudes[name]
        elif "log10_A" in name:
            params[name] = -13.5
        elif "gamma" in name:
            params[name] = 3.2
        else:
            params[name] = 1.0
    return params


def _dense(y, ndiag, F, phi, a0):
    """log N(y; F a0, diag(N) + F Phi F^T). phi is diagonal or full."""
    y = np.asarray(y, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    a0 = np.asarray(a0, dtype=np.float64)
    if phi.ndim == 1:
        cov = np.diag(np.asarray(ndiag, dtype=np.float64)) + (F * phi) @ F.T
    else:
        cov = np.diag(np.asarray(ndiag, dtype=np.float64)) + F @ phi @ F.T
    resid = y - F @ a0
    _sign, logdet = slogdet(cov)
    return float(-0.5 * resid @ solve(cov, resid) - 0.5 * logdet - 0.5 * len(y) * np.log(2 * np.pi))


def _assert_mean_logl(loglike, mean_params, with_mean, at_zero):
    missing = sorted(set(mean_params) - set(loglike.params))
    assert not missing, f"mean parameters missing from logL.params: {missing}"
    got = float(loglike(_fill(set(loglike.params) | set(mean_params), 0.25)))
    gap = abs(with_mean - at_zero)
    assert gap > 1e-3, f"shifted mean does not move the dense logL ({gap})"
    assert abs(got - with_mean) < 1e-6, (
        f"logL {got} != dense with mean {with_mean} (zero-mean dense is {at_zero})"
    )


def _noise(psr):
    return ds.makenoise_measurement_simple(
        psr, noisedict={f"{psr.name}_efac": 1.0}, add_equad=False
    )


@pytest.mark.unit
def test_metamath_marginal_logl_includes_gp_prior_mean():
    ds.config(kernels="metamath")
    psr_a = _pulsar("psrA", [1.0, 0.0, 0.0], 0.0)
    psr_b = _pulsar("psrB", [0.0, 1.0, 0.0], 10.0)
    ya, yb = _residuals(0.3), _residuals(1.1)
    T = ds.getspan([psr_a, psr_b])

    # PulsarLikelihood: one Fourier GP with a prior mean.
    noise_a = _noise(psr_a)
    gp = ds.makegp_fourier(psr_a, ds.powerlaw, COMPONENTS, T=T, mean=_mean, name="rn")
    psl = ds.PulsarLikelihood([ya, noise_a, gp])
    pars = _fill(set(psl.logL.params) | set(gp.mean.params), 0.25)
    phi = _value(gp.Phi.N, pars)
    a0 = _value(gp.mean, pars)
    ndiag = _value(noise_a.N, pars)
    with_mean = _dense(ya, ndiag, gp.F, phi, a0)
    at_zero = _dense(ya, ndiag, gp.F, phi, np.zeros_like(a0))
    _assert_mean_logl(psl.logL, gp.mean.params, with_mean, at_zero)

    # GlobalLikelihood: Hellings-Downs global GP with one shared mean amplitude.
    noise_b = _noise(psr_b)
    psl_a = ds.PulsarLikelihood([ya, noise_a])
    psl_b = ds.PulsarLikelihood([yb, noise_b])
    hd = ds.makeglobalgp_fourier(
        [psr_a, psr_b], ds.powerlaw, ds.hd_orf, COMPONENTS, T,
        means=_mean, common=["mean_amp"],
    )
    gl = ds.GlobalLikelihood([psl_a, psl_b], globalgp=hd)
    pars = _fill(set(gl.logL.params) | set(hd.means.params), 0.25)
    Phi = _value(hd.Phi.N, pars)
    a0 = _value(hd.means, pars)
    Fs = [np.asarray(F, dtype=np.float64) for F in hd.Fs]
    nd = [_value(noise_a.N, pars), _value(noise_b.N, pars)]
    F = block_diag(*Fs)
    y = np.concatenate([ya, yb])
    ndiag = np.concatenate(nd)
    with_mean = _dense(y, ndiag, F, Phi, a0)
    at_zero = _dense(y, ndiag, F, Phi, np.zeros_like(a0))
    _assert_mean_logl(gl.logL, hd.means.params, with_mean, at_zero)

    # ArrayLikelihood: per-pulsar common red noise with its own mean.
    cg = ds.makecommongp_fourier(
        [psr_a, psr_b], ds.powerlaw, COMPONENTS, T, means=_mean, name="rn"
    )
    al = ds.ArrayLikelihood(
        [ds.PulsarLikelihood([ya, noise_a]), ds.PulsarLikelihood([yb, noise_b])],
        commongp=cg,
    )
    pars = _fill(set(al.logL.params) | set(cg.means.params), 0.25)
    phi = _value(cg.Phi.N, pars)
    a0 = _value(cg.means, pars)
    Fs = [np.asarray(F, dtype=np.float64) for F in cg.F]
    with_mean = 0.0
    at_zero = 0.0
    for i, (y_i, noise_i) in enumerate([(ya, noise_a), (yb, noise_b)]):
        with_mean += _dense(y_i, _value(noise_i.N, pars), Fs[i], phi[i], a0[i])
        at_zero += _dense(y_i, _value(noise_i.N, pars), Fs[i], phi[i], np.zeros_like(a0[i]))
    _assert_mean_logl(al.logL, cg.means.params, with_mean, at_zero)
