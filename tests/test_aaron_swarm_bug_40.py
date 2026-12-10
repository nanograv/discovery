"""A metamath decenter model must survive a later kernels='matrix' switch.

The decenter transport is built lazily inside clogL. It must use the kernels
the model was given, so the first clogL (and a rebuild after a residual swap)
still works once the process-global mode has been set back to matrix.
"""
from __future__ import annotations

import numpy as np

import discovery as ds


_NTOA = 8
_WORKTREE = "/workspaces/metapulsar/ref-packages/discovery-wt/aaron-bug-40/"


def _pulsar(name: str, seed: int) -> ds.Pulsar:
    rng = np.random.default_rng(seed)
    psr = ds.Pulsar()
    psr.name = name
    psr.toas = np.linspace(0.0, 1.0, _NTOA)
    psr.toaerrs = np.full(_NTOA, 1e-6)
    psr.residuals = rng.normal(scale=1e-7, size=_NTOA)
    psr.noisedict = {f"{name}_efac": 1.0}
    return psr


def _model() -> tuple[ds.ArrayLikelihood, list]:
    assert ds.__file__.startswith(_WORKTREE)
    assert ds.config() == "metamath"
    psrs = [_pulsar("A", 1), _pulsar("B", 2)]
    psls = [
        ds.PulsarLikelihood([
            psr.residuals,
            ds.makenoise_measurement_simple(psr, psr.noisedict, add_equad=False),
        ])
        for psr in psrs
    ]
    # Two Fourier components so the prior is (npsr, k) with k != npsr.
    # A square batch is inverted as one dense matrix and clogL's einsum breaks.
    rednoise = ds.makecommongp_fourier(
        psrs, ds.powerlaw, components=2, T=ds.getspan(psrs), name="rednoise")
    model = ds.ArrayLikelihood(psls, commongp=rednoise, decenter=True)
    return model, psrs


def _finite(model: ds.ArrayLikelihood) -> None:
    clogl = model.clogL
    params = {}
    for name in clogl.params:
        if "(" in name:
            width = int(name[name.index("(") + 1:name.index(")")])
            params[name] = np.zeros(width)
        elif name.endswith("log10_A"):
            params[name] = -14.0
        elif name.endswith("gamma"):
            params[name] = 4.0
        else:
            raise AssertionError(f"unexpected clogL parameter {name}")
    logp = np.asarray(clogl(params)[0], dtype=np.float64)
    assert logp.shape == ()
    assert np.isfinite(logp)


def test_first_clogl_after_switch_to_matrix() -> None:
    ds.config(kernels="metamath")
    model, _psrs = _model()
    ds.config(kernels="matrix")
    assert ds.config() == "matrix"
    _finite(model)


def test_rebuilt_clogl_after_residual_swap() -> None:
    ds.config(kernels="metamath")
    model, psrs = _model()
    _finite(model)
    ds.config(kernels="matrix")
    model.residuals = [psr.residuals.copy() for psr in psrs]
    assert ds.config() == "matrix"
    _finite(model)
