"""Read a PTMCMC directory with whitespace-separated samples."""

from __future__ import annotations

import numpy as np

import discovery as ds


def test_read_chain_ptmcmc_mixed_whitespace(tmp_path):
    (tmp_path / "pars.txt").write_text("alpha\nbeta\n")
    (tmp_path / "priors.txt").write_text("alpha:Uniform\nbeta:Uniform\n")
    (tmp_path / "runtime_info.txt").write_text("efac:Constant=1.25\n")
    chain = tmp_path / "chain_1.0.txt"
    chain.write_text("1.5   2\t-3  -4\t0.5 1\n2\t3.5  -1\t-2   0.25\t1\n")

    samples = ds.read_chain(str(tmp_path))

    assert list(samples.columns) == ["alpha", "beta", "logp", "logl", "accept", "pt"]
    np.testing.assert_array_equal(samples.to_numpy(), np.loadtxt(chain, dtype=np.float32), strict=True)
    assert samples.attrs["noisedict"] == {"efac": 1.25}
