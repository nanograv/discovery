"""First access of logL inside jax.jit must not cache tracers."""

from __future__ import annotations

import discovery as ds
import jax
import numpy as np
import pytest


def _white_pulsar(ntoas=8):
    psr = ds.Pulsar()
    psr.name = "J0000+0000"
    psr.toas = np.linspace(50000.0, 51000.0, ntoas)
    psr.toaerrs = np.full(ntoas, 0.5)
    psr.residuals = np.linspace(-1.0, 1.0, ntoas)
    psr.backend_flags = np.array(["A"] * ntoas)
    return psr


def _params(psr, scale):
    return {
        f"{psr.name}_A_efac": scale,
        f"{psr.name}_A_log10_t2equad": -7.0,
    }


@pytest.mark.unit
@pytest.mark.parametrize("kernels", ["matrix", "metamath"])
def test_jit_first_logl_later_call_is_concrete(kernels):
    """A jitted first touch of logL must stay usable on a later call.

    Variable white noise hits the legacy ``jnparray`` precompute. Fixed white
    noise is a constant metamath graph, so ``fold_constants`` is what runs
    under the trace. Either way the second call has to be a concrete value.
    """
    ds.config(kernels=kernels)
    psr = _white_pulsar()
    # matrix leaks when the variable closure bakes y^2; metamath leaks when a
    # fully constant graph is folded under the trace.
    fixed = kernels == "metamath"
    noisedict = _params(psr, 1.0) if fixed else {}
    noise = ds.makenoise_measurement(psr, noisedict=noisedict, ecorr=False)
    model = ds.PulsarLikelihood([psr.residuals, noise])

    p0 = _params(psr, 1.0)
    p_new = _params(psr, 1.4)
    compiled = jax.jit(lambda p: model.logL(p))

    first = float(np.asarray(compiled(p0)))
    later = float(np.asarray(model.logL(p_new)))
    again = float(np.asarray(compiled(p_new)))

    assert np.isfinite(first)
    assert np.isfinite(later)
    assert later == pytest.approx(again)
    if fixed:
        assert later == pytest.approx(first)
    else:
        assert later != pytest.approx(first)
