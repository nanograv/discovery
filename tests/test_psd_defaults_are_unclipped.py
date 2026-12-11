"""Public PSDs follow the unclipped closed form; the Fourier GP constructors
clip the prior on the residuals instead.

Default factories used to clip Phi to [1e-18, 1e-9] s^2 inside the PSD
function. That window is a per-bin variance in seconds, so psd2cov (df=1) and
solar-wind Fourier GPs lost every dependence on amplitude. The constructors
know the basis, so their window follows its units.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import discovery as ds
from discovery import const, solar
from test_measurement_noise import MockPulsar

# Corners named in the report.
_FFTCOV_LOG10_A = (-16.0, -15.0, -14.0, -13.0)
_FFTCOV_GAMMA = 4.33
_SW_LOG10_A = (-10.0, -6.0, -2.0)
_SW_GAMMA = 2.0
_DMGP_LOG10_A = -12.0
_DMGP_GAMMA = 4.0

_TSPAN = 15.0 * 365.25 * 86400.0
_B1855 = (Path(__file__).resolve().parents[1] / "data"
          / "v1p1_de440_pint_bipm2019-B1855+09.feather")
_KAPPA = 0.1


def _pulsar():
    psr = MockPulsar("J0000+0000", ntoas=32, nbackends=1)
    psr.toas = np.linspace(0.0, _TSPAN, 32)
    return psr


def _closed_powerlaw(f, df, log10_A, gamma):
    f = np.asarray(f, dtype=np.float64)
    df = np.asarray(df, dtype=np.float64)
    return (
        10.0 ** (2.0 * log10_A) / 12.0 / np.pi**2
        * float(const.fyr) ** (gamma - 3.0)
        * f ** (-gamma)
        * df
    )


def _broken_factor(f, log10_fb, gamma):
    f = np.asarray(f, dtype=np.float64)
    return (1.0 + (f / 10.0**log10_fb) ** (1.0 / _KAPPA)) ** (_KAPPA * gamma)


def _assert_close(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, dtype=np.float64), expected, rtol=1e-10, atol=0.0)


def test_public_powerlaw_matches_closed_form_at_report_corners():
    psr = _pulsar()
    f, df, _ = ds.fourierbasis(psr, 5)

    for la in _SW_LOG10_A:
        _assert_close(ds.powerlaw(f, df, la, _SW_GAMMA), _closed_powerlaw(f, df, la, _SW_GAMMA))
    _assert_close(
        ds.powerlaw(f, df, _DMGP_LOG10_A, _DMGP_GAMMA),
        _closed_powerlaw(f, df, _DMGP_LOG10_A, _DMGP_GAMMA),
    )

    # psd2cov evaluates the PSD at df=1 (a density, not a per-bin variance).
    ones = np.ones_like(f)
    for la in _FFTCOV_LOG10_A:
        _assert_close(
            ds.powerlaw(f, ones, la, _FFTCOV_GAMMA),
            _closed_powerlaw(f, ones, la, _FFTCOV_GAMMA),
        )
    _assert_close(
        ds.make_powerlaw()(f, ones, _FFTCOV_LOG10_A[0], _FFTCOV_GAMMA),
        _closed_powerlaw(f, ones, _FFTCOV_LOG10_A[0], _FFTCOV_GAMMA),
    )


def test_fftcov_phi_scales_with_amplitude():
    psr = _pulsar()
    gp = ds.makegp_fftcov(psr, ds.powerlaw, components=5, name="rednoise")
    phis = []
    for la in _FFTCOV_LOG10_A:
        phi = gp.Phi.getN(
            {
                f"{psr.name}_rednoise_log10_A": la,
                f"{psr.name}_rednoise_gamma": _FFTCOV_GAMMA,
            }
        )
        phis.append(float(np.asarray(phi)[0, 0]))
    phis = np.asarray(phis)
    assert np.all(np.isfinite(phis)) and phis[0] > 0.0
    # One decade in log10_A is a factor of 100 in A^2.
    np.testing.assert_allclose(phis[1:] / phis[:-1], 100.0, rtol=1e-6)


def test_sw_gp_phi_follows_amplitude_inside_the_residual_window():
    """The reported case: a solar-wind Fourier GP on B1855+09. Its basis is a
    delay per unit electron density, so the constructor's window of 1 ns to
    1 ms on the residuals is a window on (cm^-3)^2 for phi. Inside it phi is
    the closed form; the corners of the standard prior land on the bounds."""
    psr = ds.Pulsar.read_feather(_B1855)
    f, df, F = solar.fourierbasis_solar_dm(psr, 5)
    gp = ds.makegp_fourier(psr, ds.powerlaw, 5, name="sw_gp",
                           fourierbasis=solar.fourierbasis_solar_dm)

    def phi(log10_A):
        return gp.Phi.getN({f"{psr.name}_sw_gp_log10_A": log10_A,
                            f"{psr.name}_sw_gp_gamma": _SW_GAMMA})

    for la in (-8.0, -6.0, -4.0):
        _assert_close(phi(la), _closed_powerlaw(f, df, la, _SW_GAMMA))

    scale = np.max(np.abs(F)) ** 2
    low, high = (10.0 ** edge / scale for edge in ds.signals.FOURIER_CLIP)
    _assert_close(phi(_SW_LOG10_A[0]), np.full(len(f), low))
    _assert_close(phi(_SW_LOG10_A[-1]), np.full(len(f), high))


def test_fourier_gp_clip_is_a_residual_window():
    """On the ordinary basis (max F^2 = 1) the window is in s^2. `clip=None`
    turns it off, and each pulsar of a common GP gets its own bounds."""
    psr = _pulsar()
    f, df, F = ds.fourierbasis(psr, 5)
    assert np.max(np.abs(F)) == pytest.approx(1.0, rel=1e-3)
    params = {f"{psr.name}_red_log10_A": -6.0, f"{psr.name}_red_gamma": 2.0}
    closed = _closed_powerlaw(f, df, -6.0, 2.0)
    assert closed.min() > 1e-6

    clipped = ds.makegp_fourier(psr, ds.powerlaw, 5, name="red")
    np.testing.assert_allclose(clipped.Phi.getN(params), 1e-6, rtol=1e-3)
    free = ds.makegp_fourier(psr, ds.powerlaw, 5, name="red", clip=None)
    _assert_close(free.Phi.getN(params), closed)
    narrow = ds.makegp_fourier(psr, ds.powerlaw, 5, name="red", clip=(-18.0, -9.0))
    np.testing.assert_allclose(narrow.Phi.getN(params), 1e-9, rtol=1e-3)

    def scaled_basis(psr, components, T=None):
        f, df, F = ds.fourierbasis(psr, components, T=T)
        return f, df, 1e-3 * F

    # the second pulsar's basis is a thousand times smaller, so its window on
    # phi is a million times higher
    other = _pulsar()
    other.name = "J1111+1111"

    def basis(p, components, T=None):
        f, df, F = ds.fourierbasis(p, components, T=T)
        return f, df, (1e-3 if p is other else 1.0) * F

    gp = ds.makecommongp_fourier([psr, other], ds.powerlaw, 5, T=_TSPAN,
                                 fourierbasis=basis, name="red")
    phi = np.asarray(gp.Phi.getN({
        **params, "J1111+1111_red_log10_A": -6.0, "J1111+1111_red_gamma": 2.0}))
    np.testing.assert_allclose(phi[0], 1e-6, rtol=1e-3)
    np.testing.assert_allclose(phi[1], 1.0, rtol=1e-3)


def test_other_public_psds_match_closed_form():
    psr = _pulsar()
    f, df, _ = ds.fourierbasis(psr, 5)
    la, gamma, log10_fb = -6.0, 2.0, -6.0
    pl = _closed_powerlaw(f, df, la, gamma)
    factor = _broken_factor(f, log10_fb, gamma)
    _assert_close(ds.brokenpowerlaw(f, df, la, gamma, log10_fb), pl * factor)

    rho = np.full(f.shape[0] // 2, -4.0)
    _assert_close(ds.freespectrum(f, df, rho), np.repeat(10.0 ** (2.0 * rho), 2))
    rho_floor = np.full(f.shape[0] // 2, -10.0)
    _assert_close(ds.freespectrum(f, df, rho_floor), np.repeat(10.0 ** (2.0 * rho_floor), 2))

    irn = _closed_powerlaw(f, df, -14.0, 3.0)
    crn = _closed_powerlaw(f, df, la, gamma)
    combined = irn.copy()
    combined[:4] += crn[:4]
    _assert_close(ds.makepowerlaw_crn(2)(f, df, -14.0, 3.0, la, gamma), combined)
    merged, crn_params = ds.make_combined_crn(2, ds.powerlaw, ds.powerlaw)
    assert crn_params == ["crn_log10_A", "crn_gamma"]
    _assert_close(merged(f, df, -14.0, 3.0, la, gamma), combined)
    _assert_close(
        ds.powerlaw_brokencrn(f, df, -14.0, 3.0, la, gamma, log10_fb),
        irn + crn * factor,
    )
    irn_b = pl * _broken_factor(f, -7.0, gamma)
    _assert_close(
        ds.brokenpowerlaw_brokencrn(f, df, la, gamma, -7.0, la, gamma, log10_fb),
        irn_b + crn * factor,
    )

    rho_irn = np.full(5, -6.0)
    rho_crn = np.full(2, -4.0)
    expected = np.repeat(10.0 ** (2.0 * rho_irn), 2)
    expected[:4] += np.repeat(10.0 ** (2.0 * rho_crn), 2)
    _assert_close(ds.makefreespectrum_crn(2)(f, df, rho_irn, rho_crn), expected)

    # Cutoff above the basis: the gate is 1, so this is the power law plus 1e-30.
    _assert_close(ds.powerlaw_cutoff(f, df, la, gamma, 100.0), pl + 1e-30)


def test_clip_remains_opt_in():
    psr = _pulsar()
    f, df, _ = ds.fourierbasis(psr, 5)
    clipped = ds.make_powerlaw(low_clip=-18.0, high_clip=-9.0)
    out = np.asarray(clipped(f, df, -2.0, 2.0))
    _assert_close(out, np.full_like(out, 1e-9, dtype=np.float64))
