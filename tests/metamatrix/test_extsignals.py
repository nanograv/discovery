"""Several ExtSignals: `clogL` equals the likelihood of the signal-subtracted data."""

import numpy as np
import pytest

import discovery as ds

from ._comparison import assert_close


CW = dict(log10_h0=-13.0, log10_f0=-8.0, ra=1.0, sindec=0.3, cosinc=0.2,
          psi=0.5, phi_earth=1.0)


def _model(psrs, residuals, extsignals=None):
    T = ds.getspan(psrs)
    return ds.ArrayLikelihood(
        [ds.PulsarLikelihood([r, ds.makenoise_measurement(psr, psr.noisedict),
                              ds.makegp_timing(psr, svd=True)])
         for psr, r in zip(psrs, residuals)],
        commongp=ds.makecommongp_fourier(psrs, ds.powerlaw, components=10, T=T,
                                         name="rednoise"),
        extsignals=extsignals)


@pytest.mark.parametrize("kernels", ["matrix", "metamath"])
def test_two_extsignals(psrs, kernels):
    ds.config(kernels=kernels)
    try:
        T = ds.getspan(psrs)
        exts = [ds.makecw_extsignal(psrs, components=20, T=T, pulsarterm=False, name=name)
                for name in ("cwa", "cwb")]
        clogL = _model(psrs, [psr.residuals for psr in psrs], exts).clogL

        rng = np.random.default_rng(0)
        p0 = {f"{name}_{par}": val + shift
              for name, shift in (("cwa", 0.0), ("cwb", 0.1)) for par, val in CW.items()}
        for par in clogL.params:
            if "_coefficients(" in par:
                p0[par] = 1e-7 * rng.normal(size=int(par[par.index("(") + 1:-1]))
        p0.update(ds.sample_uniform([par for par in clogL.params if par not in p0]))

        subtracted = [psr.residuals - sum(np.asarray(ext.Fs[i]) @ np.asarray(ext.coeffs(p0))[i]
                                          for ext in exts)
                      for i, psr in enumerate(psrs)]
        ref = _model(psrs, subtracted).clogL

        assert_close(clogL(p0), ref(p0), kind="logL", name=kernels)
    finally:
        ds.config(kernels="matrix")
