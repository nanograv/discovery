"""gps2commongp must accept one GP per pulsar and a list of GP lists."""

from __future__ import annotations

import numpy as np

from discovery.models.epta import gps2commongp
from discovery.utils import VariableGP


class _Phi:
    def __init__(self, getN):
        self.getN = getN


def _gp(ntoa, ncoeff, fill, params):
    def getN(_params, ncoeff=ncoeff, fill=fill):
        return np.full(ncoeff, fill)

    getN.params = list(params)
    return VariableGP(_Phi(getN), np.full((ntoa, ncoeff), fill))


def test_flat_gp_list_matches_nested():
    """The historical flat list (one GP per pulsar) matches an explicit list of lists."""
    gp1 = _gp(8, 3, 1.25, ["psr1_log10_A"])
    gp2 = _gp(4, 1, 2.5, ["psr2_gamma"])

    flat = gps2commongp([gp1, gp2])
    nested = gps2commongp([[gp1], [gp2]])

    assert flat.Phi.params == nested.Phi.params == ["psr1_log10_A", "psr2_gamma"]
    phi = np.asarray(flat.Phi.getN({}))
    assert phi.shape == (2, 3)
    np.testing.assert_allclose(phi, [[1.25, 1.25, 1.25], [2.5, 1e-40, 1e-40]])
    np.testing.assert_allclose(phi, np.asarray(nested.Phi.getN({})))
    np.testing.assert_allclose(flat.F[0], gp1.F)
    np.testing.assert_allclose(flat.F[1][:, :1], gp2.F)
    np.testing.assert_allclose(flat.F[1][:, 1:], 0.0)
    np.testing.assert_allclose(flat.F[1], nested.F[1])


def test_gp_lists_still_stack():
    """A list or tuple of GPs per pulsar still stacks along the coefficient axis."""
    red = _gp(8, 2, 1.0, ["red_A"])
    dm = _gp(8, 2, 4.0, ["dm_A"])
    other = _gp(6, 3, 9.0, ["red_A"])

    cgp = gps2commongp([[red, dm], (other,)])
    phi = np.asarray(cgp.Phi.getN({}))
    assert phi.shape == (2, 4)
    np.testing.assert_allclose(phi[0], [1.0, 1.0, 4.0, 4.0])
    np.testing.assert_allclose(phi[1], [9.0, 9.0, 9.0, 1e-40])
    assert cgp.Phi.params == ["dm_A", "red_A"]
    np.testing.assert_allclose(cgp.F[0][:, :2], red.F)
    np.testing.assert_allclose(cgp.F[0][:, 2:], dm.F)
    np.testing.assert_allclose(cgp.F[1][:, :3], other.F)
    np.testing.assert_allclose(cgp.F[1][:, 3:], 0.0)
