"""Single-rank GlobalLikelihood.plogL with a global GP on the metamath path.

One 16-TOA pulsar and a one-component Hellings-Downs GP. No feather files.
mpi4py here has no MPI binding and mpi4jax is absent, so plogL is built against
a single-rank stand-in, the same way the matrix path is checked.
"""

import sys
import types

import numpy as np


def _install_single_rank_mpi():
    class _Comm:
        def Clone(self):
            return self

        def Get_size(self):
            return 1

        def Get_rank(self):
            return 0

        def allgather(self, x):
            return [x]

    saved = {name: sys.modules.get(name) for name in ("mpi4py", "mpi4jax")}

    mpi4py = types.ModuleType("mpi4py")
    mpi4py.MPI = types.SimpleNamespace(COMM_WORLD=_Comm(), SUM="sum")
    sys.modules["mpi4py"] = mpi4py

    mpi4jax = types.ModuleType("mpi4jax")
    mpi4jax.allreduce = lambda x, op, comm=None: (x, None)
    mpi4jax.bcast = lambda x, root=0, comm=None: (x, None)
    sys.modules["mpi4jax"] = mpi4jax
    return saved


def _restore_mpi(saved):
    for name, mod in saved.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod


def _toy_pulsar(ds):
    rng = np.random.default_rng(0)
    ntoas = 16
    psr = ds.Pulsar()
    psr.name = "J0000+0000"
    # Seconds over ~3 yr so the Fourier grid sits near f_yr.
    psr.toas = np.linspace(0.0, 3.0 * 365.25 * 86400.0, ntoas)
    psr.toaerrs = np.full(ntoas, 1.0e-7)
    psr.residuals = 1.0e-7 * rng.standard_normal(ntoas)
    psr.pos = np.array([1.0, 0.0, 0.0])
    return psr


def _build(ds, psr):
    psl = ds.PulsarLikelihood(
        [
            psr.residuals,
            ds.makenoise_measurement_simple(psr),
            ds.makegp_fourier(psr, ds.powerlaw, 1, T=ds.getspan(psr), name="rn"),
        ]
    )
    span = ds.getspan([psr])
    globalgp = ds.makeglobalgp_fourier([psr], ds.powerlaw, ds.hd_orf, 1, span, name="gw")
    return ds.GlobalLikelihood([psl], globalgp=globalgp)


def test_metamath_plogL_matches_logL_and_matrix():
    import discovery as ds

    saved_mpi = _install_single_rank_mpi()
    try:
        psr = _toy_pulsar(ds)
        point = {
            f"{psr.name}_efac": 1.1,
            f"{psr.name}_log10_t2equad": -6.5,
            f"{psr.name}_rn_log10_A": -14.0,
            f"{psr.name}_rn_gamma": 4.0,
            "gw_log10_A": -14.5,
            "gw_gamma": 3.5,
        }

        ds.config(kernels="metamath")
        gl = _build(ds, psr)
        assert sorted(gl.logL.params) == sorted(point)
        logl = float(gl.logL(point))
        assert sorted(gl.plogL.params) == sorted(point)
        plogl = float(gl.plogL(point))

        ds.config(kernels="matrix")
        gl_matrix = _build(ds, psr)
        legacy = float(gl_matrix.plogL(point))

        assert np.isfinite(plogl) and np.isfinite(logl) and np.isfinite(legacy)
        np.testing.assert_allclose(plogl, logl, rtol=1e-9, atol=0.0)
        np.testing.assert_allclose(plogl, legacy, rtol=1e-9, atol=0.0)
    finally:
        _restore_mpi(saved_mpi)
