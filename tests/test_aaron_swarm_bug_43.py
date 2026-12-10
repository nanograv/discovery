"""An ExtSignal built for fewer pulsars must not broadcast across the array."""

import numpy as np
import pytest

import discovery as ds


class _Pulsar:
    def __init__(self, name, ntoas, seed):
        rng = np.random.default_rng(seed)
        self.name = name
        self.toas = np.linspace(0.0, 3.0 * 365.25 * 86400.0, ntoas)
        self.toaerrs = np.full(ntoas, 1e-6)
        self.residuals = rng.normal(0.0, 1e-7, ntoas)
        self.pos = np.array([1.0, 0.0, 0.0])
        self.mintoa = float(self.toas.min())
        t = (self.toas - self.toas.mean()) / (365.25 * 86400.0)
        self.Mmat = np.vstack([np.ones_like(t), t, t**2]).T


def _pulsars(n=3, ntoas=8):
    return [_Pulsar(f"J{i}", ntoas, i) for i in range(n)]


def _likelihood(psrs, extsignals):
    psls = []
    for psr in psrs:
        nd = {f"{psr.name}_efac": 1.0}
        psls.append(
            ds.PulsarLikelihood(
                [
                    psr.residuals,
                    ds.makenoise_measurement_simple(psr, nd, add_equad=False),
                    ds.makegp_timing(psr, svd=True),
                ]
            )
        )
    gp = ds.makecommongp_fourier(
        psrs, ds.powerlaw, components=2, T=ds.getspan(psrs), name="red"
    )
    return ds.ArrayLikelihood(psls, commongp=gp, extsignals=extsignals)


def _params(fn):
    params = ds.sample_uniform(list(fn.params), fail=False)
    rng = np.random.default_rng(0)
    for par in fn.params:
        if par in params:
            continue
        if par.endswith(")"):
            size = int(par[par.index("(") + 1 : -1])
            params[par] = 1e-15 * rng.normal(size=size)
        elif par.endswith("log10_A"):
            params[par] = -14.0
        elif par.endswith("gamma"):
            params[par] = 3.0
        else:
            params[par] = 0.1
    return params


def _clogL(al):
    return al.clogL(_params(al.clogL))


@pytest.mark.parametrize("kernels", ["matrix", "metamath"])
def test_extsignal_pulsar_axis_must_match_likelihood(kernels):
    ds.config(kernels=kernels)
    psrs = _pulsars()
    span = ds.getspan(psrs)
    short = ds.makecw_extsignal(psrs[:1], components=2, T=span, pulsarterm=False, name="cw")
    with pytest.raises(ValueError, match=r"ExtSignal has 1 basis, likelihood has 3 pulsars"):
        _clogL(_likelihood(psrs, [short]))

    full = ds.makecw_extsignal(psrs, components=2, T=span, pulsarterm=False, name="cw")
    assert np.isfinite(_clogL(_likelihood(psrs, [full])))

    rows = [np.array(basis, copy=True) for basis in full.Fs]
    rows[0] = rows[0][:4]
    bad_rows = ds.ExtSignal(rows, full.coeffs, name="cw")
    with pytest.raises(ValueError, match=r"basis 0 has 4 rows, pulsar has 8 TOAs"):
        _clogL(_likelihood(psrs, [bad_rows]))

    def coeffs(params):
        return np.zeros((1, full.Fs[0].shape[1]))

    coeffs.params = []
    bad_coeffs = ds.ExtSignal(list(full.Fs), coeffs, name="cw")
    with pytest.raises(ValueError, match=r"ExtSignal has 1 basis, likelihood has 3 pulsars"):
        _clogL(_likelihood(psrs, [bad_coeffs]))
