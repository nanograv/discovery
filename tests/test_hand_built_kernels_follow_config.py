"""Kernels built by hand from ds.<name> must match the likelihood that ds.config selects."""
import numpy as np

import discovery as ds


def test_hand_built_noise_and_gp():
    rng = np.random.default_rng(1)
    y, N, F = rng.normal(size=8), rng.uniform(1, 2, size=8), rng.normal(size=(8, 3))
    getphi = lambda params: params["phi"] * np.ones(3)
    getphi.params = ["phi"]
    like = ds.PulsarLikelihood([y, ds.NoiseMatrix1D_novar(N),
                                ds.VariableGP(ds.NoiseMatrix1D_var(getphi), F)])
    C = np.diag(N) + 0.7 * F @ F.T
    expected = -0.5 * (y @ np.linalg.solve(C, y) + np.linalg.slogdet(C)[1])  # logL omits -n/2 log(2 pi)
    np.testing.assert_allclose(like.logL({"phi": 0.7}), expected, rtol=1e-12)
