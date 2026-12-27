"""Builders accept functions whose keyword-only arguments all lack a default."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

import discovery as ds


class MockPsr:
    """The attributes of `Pulsar` that the Fourier GPs and `makedelay` use."""

    def __init__(self, name, pos):
        self.name = name
        self.pos = np.array(pos)
        self.toas = np.linspace(0.0, 1e8, 20)
        self.freqs = np.full(20, 1400.0)
        self.residuals = np.zeros(20)


T = 1e8
PSRS = [MockPsr("J0000+0000", [1.0, 0.0, 0.0]), MockPsr("J0001+0001", [0.0, 1.0, 0.0])]


def delay_positional(toas, log10_h):
    return 10.0**log10_h * jnp.sin(2.0 * jnp.pi * toas / 3.15e7)


def delay_keyword(toas, *, log10_h):
    return delay_positional(toas, log10_h)


def mean_positional(f, df, log10_h):
    return 10.0**log10_h * jnp.ones(len(f))


def mean_keyword(f, df, *, log10_h):
    return mean_positional(f, df, log10_h)


def test_makedelay():
    reference = ds.makedelay(PSRS[0], delay_positional, name="sine")
    delay = ds.makedelay(PSRS[0], delay_keyword, name="sine")

    assert delay.params == reference.params == ["J0000+0000_sine_log10_h"]
    params = {"J0000+0000_sine_log10_h": -7.0}
    np.testing.assert_allclose(delay(params), reference(params))


@pytest.mark.parametrize(
    "build",
    [
        lambda mean: ds.makegp_fourier(PSRS[0], ds.powerlaw, 3, T, mean=mean).mean,
        lambda mean: ds.makecommongp_fourier(PSRS, ds.powerlaw, 3, T, means=mean).means,
        lambda mean: ds.makeglobalgp_fourier(PSRS, ds.powerlaw, ds.hd_orf, 3, T, means=mean).means,
    ],
    ids=["makegp_fourier", "makecommongp_fourier", "makeglobalgp_fourier"],
)
def test_fourier_gp_means(build):
    reference = build(mean_positional)
    means = build(mean_keyword)

    assert means.params == reference.params
    params = {par: -7.0 for par in means.params}
    np.testing.assert_allclose(means(params), reference(params))
