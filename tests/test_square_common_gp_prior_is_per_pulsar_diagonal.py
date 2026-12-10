"""ArrayLikelihood logL when npsr equals the common-GP column count.

A vector common-GP prior is a per-pulsar variance table of shape (npsr, k)
with k = 2 * components. That table is not a dense matrix, including when
the two dimensions match.
"""

import numpy as np
import pytest

import discovery as ds
from discovery import _kernels as kernels
from test_measurement_noise import MockPulsar


@pytest.mark.unit
def test_array_logl_matches_per_pulsar_sum_when_npsr_equals_columns():
    """2 pulsars and 1 Fourier component: k = 2 = npsr, the smallest collision."""
    rng = np.random.default_rng(1)
    np.random.seed(1)
    ntoas = 32
    components = 1
    psrs = [MockPulsar(f"J{i:04d}+0000", ntoas=ntoas, nbackends=1) for i in range(2)]
    # MockPulsar.residuals redraws on every access; freeze one residual vector.
    residuals = [np.asarray(psr.residuals, dtype=float).copy() for psr in psrs]
    T = ds.getspan(psrs)

    ds.config(kernels="metamath")

    def skeleton(psr, y, with_rednoise):
        parts = [y, kernels.NoiseMatrix1D(np.asarray(psr.toaerrs, dtype=float) ** 2)]
        if with_rednoise:
            parts.append(
                ds.makegp_fourier(
                    psr, ds.powerlaw, components=components, T=T, name="rednoise"
                )
            )
        return ds.PulsarLikelihood(parts)

    array = ds.ArrayLikelihood(
        [skeleton(psr, y, False) for psr, y in zip(psrs, residuals)],
        commongp=ds.makecommongp_fourier(
            psrs, ds.powerlaw, components=components, T=T, name="rednoise"
        ),
    )
    per_pulsar = ds.GlobalLikelihood(
        [skeleton(psr, y, True) for psr, y in zip(psrs, residuals)]
    )

    pars = {
        name: float(rng.uniform(-14.5, -13.5) if "log10_A" in name else rng.uniform(2.5, 4.5))
        for name in per_pulsar.logL.params
    }
    array_logl = float(array.logL(pars))
    summed_logl = float(per_pulsar.logL(pars))

    assert np.isfinite(array_logl)
    assert np.isfinite(summed_logl)
    np.testing.assert_allclose(array_logl, summed_logl, rtol=1e-6, atol=1e-5)
