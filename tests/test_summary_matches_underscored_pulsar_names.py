"""Common-GP summaries must keep a pulsar name that contains an underscore."""

from __future__ import annotations

import numpy as np

import discovery as ds


class MockPulsar:
    """One tiny pulsar; the name is the whole point of the test."""

    def __init__(self, name, ntoas=8):
        self.name = name
        self.toas = np.linspace(53000.0, 54000.0, ntoas)
        self.toaerrs = np.full(ntoas, 1e-6)
        self.backend_flags = np.array(["A"] * ntoas)
        self.pos = np.array([1.0, 0.0, 0.0])

    @property
    def residuals(self):
        return np.zeros(self.toas.shape[0])


def test_summary_parses_coefficient_key_with_underscore_in_pulsar_name():
    psr = MockPulsar("psr_0", ntoas=8)
    noise = {
        f"{psr.name}_A_efac": 1.0,
        f"{psr.name}_A_log10_t2equad": -8.0,
    }
    psl = ds.PulsarLikelihood(
        [psr.residuals, ds.makenoise_measurement(psr, noise)]
    )
    common = ds.makecommongp_fourier(
        [psr], ds.powerlaw, 1, T=ds.getspan([psr]), name="rn"
    )
    model = ds.ArrayLikelihood([psl], commongp=common)

    text = model.summary(include_params=False)
    rows = [line for line in text.splitlines() if "common GP" in line]
    assert rows == [
        f"{'rn':<22}{'common GP':<34}{'1psr x 2':<14}{2:>6}  {'sampled':<12}"
    ]
    assert "0_rn" not in text

    slices = [line for line in model.tree().splitlines() if "→" in line]
    assert len(slices) == 1 and "psr_0" in slices[0]
