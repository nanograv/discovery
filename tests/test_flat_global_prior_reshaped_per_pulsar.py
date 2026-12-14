"""clogL and decenter for a commongp plus a flat 1-D global prior.

``makegp_fourier_allpsr`` stores one diagonal prior of length ``npsr * k``.
Combined with a per-pulsar commongp, ``clogL`` must stay finite and ``decenter``
must accept that prior. Two mock pulsars, no feather files.
"""

from __future__ import annotations

import numpy as np

import discovery as ds
from discovery import metamath
from discovery import transport as tr


class MockPulsar:
    def __init__(self, name, ntoas=16, seed=0):
        rng = np.random.default_rng(seed)
        self.name = name
        self.toas = np.sort(rng.uniform(0.0, 3.0 * 365.25 * 86400.0, ntoas))
        self.toaerrs = rng.uniform(1e-7, 3e-7, ntoas)
        self.residuals = rng.normal(scale=1e-7, size=ntoas)
        self.pos = rng.normal(size=3)
        self.pos /= np.linalg.norm(self.pos)


def _psrs():
    return [MockPulsar("J0030+0451", seed=1), MockPulsar("J0613-0200", seed=2)]


def _model(psrs, *, decenter=False):
    ds.config(kernels="metamath")
    T = ds.getspan(psrs)
    psls = []
    for psr in psrs:
        white = metamath.NoiseMatrix(np.asarray(psr.toaerrs, dtype=np.float64) ** 2)
        psls.append(ds.PulsarLikelihood([psr.residuals, white]))
    rn = ds.makecommongp_fourier(psrs, ds.powerlaw, 3, T, name="rn")
    crn = ds.makegp_fourier_allpsr(
        psrs, ds.powerlaw, 2, T, common=["crn_log10_A", "crn_gamma"], name="crn"
    )
    model = ds.ArrayLikelihood(psls, commongp=rn, globalgp=crn, decenter=decenter)
    return model, rn, crn


def _params(loglike, seed=0):
    rng = np.random.default_rng(seed)
    params = {}
    for par in loglike.params:
        if "_coefficients(" in par:
            width = int(par[par.index("(") + 1 : par.index(")")])
            params[par] = rng.normal(scale=1e-8, size=width)
        elif par.endswith("log10_A"):
            params[par] = -14.5
        elif par.endswith("gamma"):
            params[par] = 3.5
        else:
            raise AssertionError(f"unexpected parameter {par}")
    return params


def _diagonal_clogl(psrs, rn, crn, params):
    """Gaussian clogL with the flat global prior reshaped per pulsar."""
    npsr = len(psrs)
    phi_rn = np.asarray(rn.Phi.getN(params))
    phi_crn = np.asarray(crn.Phi.getN(params)).reshape(npsr, -1)
    total = 0.0
    for i, psr in enumerate(psrs):
        basis = np.hstack([np.asarray(rn.F[i]), np.asarray(crn.Fs[i])])
        coeff = np.concatenate(
            [
                params[f"{psr.name}_rn_coefficients({phi_rn.shape[1]})"],
                params[f"{psr.name}_crn_coefficients({phi_crn.shape[1]})"],
            ]
        )
        phi = np.concatenate([phi_rn[i], phi_crn[i]])
        white = psr.toaerrs**2
        residual = psr.residuals - basis @ coeff
        total += -0.5 * np.sum(residual**2 / white) - 0.5 * np.sum(np.log(2 * np.pi * white))
        total += -0.5 * np.sum(coeff**2 / phi) - 0.5 * np.sum(np.log(2 * np.pi * phi))
    return total


def test_clogl_flat_global_prior_is_finite():
    psrs = _psrs()
    model, rn, crn = _model(psrs)
    params = _params(model.clogL)
    hypers = {key: val for key, val in params.items() if "_coefficients(" not in key}
    assert np.isfinite(model.logL(hypers))
    got = model.clogL(params)
    assert np.isfinite(got)
    np.testing.assert_allclose(got, _diagonal_clogl(psrs, rn, crn, params), rtol=1e-9)


def test_decenter_flat_global_prior():
    psrs = _psrs()
    model, _, crn = _model(psrs)
    params = _params(model.clogL)
    hypers = {key: val for key, val in params.items() if "_coefficients(" not in key}

    phi = np.asarray(crn.Phi.getN(hypers)).reshape(len(psrs), -1)
    block = tr.globalgp_curn_block(crn, 0, len(psrs))
    np.testing.assert_allclose(np.asarray(block.conditioner_precision(hypers)), 1.0 / phi[0])

    transport = tr.decenter(model.psls, model.commongp, model.globalgp)
    transport.validate(hypers)
    xi = np.zeros((len(psrs), transport.dimension))
    coefficients, logdet = transport.apply(hypers, xi)
    assert coefficients.shape == xi.shape
    assert np.all(np.isfinite(coefficients))
    assert np.isfinite(logdet)

    centered, _, _ = _model(psrs, decenter=True)
    logp, drawn = centered.clogL(params)
    assert np.isfinite(logp)
    assert np.all(np.isfinite(drawn))
