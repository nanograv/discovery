"""Regression tests for fixed vs. variable ``gamma`` in ``nanograv.makemodel_hd``."""

from __future__ import annotations

import numpy as np
import pytest

from discovery.models import nanograv


class _SyntheticPulsar:
    """Minimal synthetic pulsar supplying the attributes ``makemodel_hd`` reads."""

    def __init__(self, name: str, pos: tuple[float, float, float], seed: int, n_epochs: int = 10):
        rng = np.random.default_rng(seed)
        span = 5.0 * 365.25 * 86400.0
        epoch_starts = np.linspace(0.0, span, n_epochs)
        # Two TOAs per epoch (0.1 s apart) so ECORR quantization forms multi-TOA bins.
        toas = np.concatenate([np.array([t, t + 0.1]) for t in epoch_starts])
        ntoas = toas.size

        self.name = name
        self.toas = toas
        self.toaerrs = np.full(ntoas, 1.0e-7, dtype=np.float64)
        self.residuals = rng.normal(0.0, 1.0e-7, size=ntoas)
        self.backend_flags = np.array(["B1"] * ntoas)
        t_norm = (toas - toas.mean()) / span
        self.Mmat = np.column_stack((np.ones(ntoas), t_norm, t_norm**2))
        self.pos = np.asarray(pos, dtype=np.float64)
        self.noisedict = {
            f"{name}_B1_efac": 1.0,
            f"{name}_B1_log10_t2equad": -7.5,
            f"{name}_B1_log10_ecorr": -7.5,
        }


def _synthetic_pulsars() -> list[_SyntheticPulsar]:
    return [
        _SyntheticPulsar("J0000+0000", (1.0, 0.0, 0.0), seed=1),
        _SyntheticPulsar("J0001+0000", (0.0, 1.0, 0.0), seed=2),
    ]


def _base_params() -> dict[str, float]:
    return {
        "J0000+0000_red_noise_log10_A": -13.2,
        "J0000+0000_red_noise_gamma": 3.5,
        "J0001+0000_red_noise_log10_A": -13.4,
        "J0001+0000_red_noise_gamma": 3.2,
        "gw_log10_A": -13.3,
    }


def _expected_rn_params(psrs: list[_SyntheticPulsar]) -> set[str]:
    return {
        f"{psr.name}_red_noise_{suffix}"
        for psr in psrs
        for suffix in ("log10_A", "gamma")
    }


def _clogl_coeff_params(names: list[str], seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    coeffs: dict[str, np.ndarray] = {}
    for name in names:
        if name.endswith(")"):
            width = int(name[name.index("(") + 1 : -1])
            coeffs[name] = rng.normal(0.0, 1.0e-7, size=width)
    return coeffs


def test_makemodel_hd_default_and_variable_keep_gw_gamma():
    psrs = _synthetic_pulsars()
    expected = _expected_rn_params(psrs) | {"gw_log10_A", "gw_gamma"}

    default_model = nanograv.makemodel_hd(psrs, rn_components=4, gw_components=2)
    variable_model = nanograv.makemodel_hd(psrs, rn_components=4, gw_components=2, gamma="variable")
    none_model = nanograv.makemodel_hd(psrs, rn_components=4, gw_components=2, gamma=None)

    for model in (default_model, variable_model, none_model):
        assert set(model.logL.params) == expected
        assert expected <= set(model.clogL.params)

    params = {**_base_params(), "gw_gamma": 13.0 / 3.0}
    default_logl = float(default_model.logL(params))
    variable_logl = float(variable_model.logL(params))
    none_logl = float(none_model.logL(params))
    assert np.isfinite(default_logl)
    np.testing.assert_allclose(variable_logl, default_logl, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(none_logl, default_logl, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("fixed_gamma,other_gamma", [(13.0 / 3.0, 2.0), (0.0, 4.0)])
def test_makemodel_hd_fixed_gamma_applies_only_to_gw(fixed_gamma: float, other_gamma: float):
    psrs = _synthetic_pulsars()
    expected_rn = _expected_rn_params(psrs)

    var_model = nanograv.makemodel_hd(psrs, rn_components=4, gw_components=2)
    fixed_model = nanograv.makemodel_hd(psrs, rn_components=4, gw_components=2, gamma=fixed_gamma)

    assert "gw_gamma" not in fixed_model.logL.params
    assert "gw_gamma" not in fixed_model.clogL.params
    assert set(fixed_model.logL.params) == expected_rn | {"gw_log10_A"}
    assert set(fixed_model.clogL.params) == set(var_model.clogL.params) - {"gw_gamma"}

    params = _base_params()
    fixed_logl = float(fixed_model.logL(params))
    var_same_logl = float(var_model.logL({**params, "gw_gamma": fixed_gamma}))
    var_other_logl = float(var_model.logL({**params, "gw_gamma": other_gamma}))

    assert np.isfinite(fixed_logl)
    assert np.isfinite(var_same_logl)
    assert np.isfinite(var_other_logl)
    np.testing.assert_allclose(fixed_logl, var_same_logl, rtol=1e-10, atol=1e-10)
    assert abs(fixed_logl - var_other_logl) > 1e-2

    # Per-pulsar red-noise gamma remains free and affects the fixed-GW-gamma likelihood.
    shifted_rn = {**params, "J0000+0000_red_noise_gamma": 1.5}
    shifted_fixed_logl = float(fixed_model.logL(shifted_rn))
    shifted_var_logl = float(var_model.logL({**shifted_rn, "gw_gamma": fixed_gamma}))
    assert np.isfinite(shifted_fixed_logl)
    assert abs(shifted_fixed_logl - fixed_logl) > 1e-2
    np.testing.assert_allclose(shifted_fixed_logl, shifted_var_logl, rtol=1e-10, atol=1e-10)

    # Conditional likelihood also drops gw_gamma and matches the variable model at fixed_gamma.
    clogl_params = {**params, **_clogl_coeff_params(fixed_model.clogL.params)}
    fixed_clogl = float(fixed_model.clogL(clogl_params))
    var_same_clogl = float(var_model.clogL({**clogl_params, "gw_gamma": fixed_gamma}))
    var_other_clogl = float(var_model.clogL({**clogl_params, "gw_gamma": other_gamma}))
    assert np.isfinite(fixed_clogl)
    np.testing.assert_allclose(fixed_clogl, var_same_clogl, rtol=1e-10, atol=1e-10)
    assert abs(fixed_clogl - var_other_clogl) > 1e-2
