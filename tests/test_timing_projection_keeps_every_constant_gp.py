"""Projected timing models must keep every constant GP when concat=False.

With project=True, PulsarLikelihood used to put only the first non-projected
constant GP into WoodburyProjKernel whenever concat=False. Extra fixed GPs
never entered the covariance, so logL matched the model without them.
"""

import numpy as np
import pytest

import discovery as ds
from discovery import metamath as mh
from discovery import utils


class MockPulsar:
    """Tiny stand-in: residuals, diagonal TOA noise, and a timing design."""

    def __init__(self, ntoas=32, seed=0):
        rng = np.random.default_rng(seed)
        self.name = "J0000+0000"
        self.toas = np.linspace(0.0, 1000.0, ntoas)
        self.residuals = rng.normal(size=ntoas)
        self.toaerrs = rng.uniform(0.5, 2.0, ntoas)
        t = np.linspace(-1.0, 1.0, ntoas)
        design = np.column_stack((np.ones(ntoas), t, t**2))
        self.Mmat, _ = np.linalg.qr(design, mode="reduced")


def _constant_gp(rng, n, k):
    phi = rng.uniform(0.5, 2.0, k)
    basis = rng.normal(size=(n, k))
    return utils.ConstantGP(mh.NoiseMatrix1D(phi), basis)


def _dense_projected_logl(y, nd, gps, timing):
    """Flat-prior marginal logL: C = N + sum F Phi F^T, timing projected out."""
    c = np.diag(np.asarray(nd, dtype=float))
    for gp in gps:
        f = np.asarray(gp.F, dtype=float)
        phi = np.asarray(gp.Phi.N, dtype=float)
        c = c + f @ np.diag(phi) @ f.T
    m = np.asarray(timing.F, dtype=float)
    ci = np.linalg.inv(c)
    gram = m.T @ ci @ m
    a = ci - ci @ m @ np.linalg.solve(gram, m.T @ ci)
    y = np.asarray(y, dtype=float)
    return -0.5 * y @ a @ y - 0.5 * (np.linalg.slogdet(c)[1] + np.linalg.slogdet(gram)[1]
                                     + len(y) * np.log(2 * np.pi))


@pytest.mark.unit
def test_projected_concat_false_keeps_every_constant_gp():
    ds.config(kernels="metamath")
    psr = MockPulsar(ntoas=32)
    rng = np.random.default_rng(1)
    n = len(psr.toas)
    y = np.asarray(psr.residuals, dtype=float)
    nd = np.asarray(psr.toaerrs, dtype=float) ** 2
    g1, g2 = _constant_gp(rng, n, 2), _constant_gp(rng, n, 3)
    timing = utils.ConstantGP(mh.NoiseMatrix1D(np.full(psr.Mmat.shape[1], 1e40)), psr.Mmat)
    timing.project = True
    noise = mh.NoiseMatrix1D(nd)

    def logl(gps, concat=True):
        like = ds.PulsarLikelihood([y, noise, *gps, timing], concat=concat)
        return float(like.logL({}))

    fused = logl([g1, g2], concat=True)
    chained = logl([g1, g2], concat=False)
    without_g2 = logl([g1], concat=False)
    dense = _dense_projected_logl(y, nd, (g1, g2), timing)

    # The second kept GP has to move logL; dropping it is the bug.
    assert chained == pytest.approx(dense, rel=1e-8, abs=1e-6)
    assert fused == pytest.approx(dense, rel=1e-8, abs=1e-6)
    assert abs(chained - without_g2) > 1.0
