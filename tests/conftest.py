import copy
import functools
from pathlib import Path

import jax
import numpy as np
import pytest
import scipy.linalg

DATA = Path(__file__).resolve().parent.parent / "data"


def pytest_addoption(parser):
    parser.addoption("--full-pulsars", action="store_true",
                     help="run every test on the full pulsar datasets (slow)")


def pytest_configure(config):
    # Most of the run time is JAX compiling the same functions again and again. Keep
    # them in .pytest_cache, which xdist workers share.
    jax.config.update("jax_compilation_cache_dir", str(config.cache.mkdir("jax")))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def _thin(psr, epochs=20, toas_per_epoch=6):
    """Copy `psr` with a few hundred of its TOAs.

    The full datasets have 5k-35k TOAs and several hundred basis columns, so dense
    algebra on them dominates the run time of any test that only needs a realistic
    pulsar. Each backend keeps `epochs` observing epochs spread evenly over its span,
    with up to `toas_per_epoch` TOAs in each, so every backend, the time span, and
    multi-TOA ECORR epochs survive. Timing-model columns left with no independent
    support (such as DMX bins with no TOAs) are dropped.
    """
    keep = []
    for backend in np.unique(psr.backend_flags):
        idx = np.flatnonzero(psr.backend_flags == backend)
        idx = idx[np.argsort(psr.toas[idx], kind="stable")]
        # the 1 s gap is the epoch definition used by signals.quantize
        groups = np.split(idx, np.flatnonzero(np.diff(psr.toas[idx]) > 1.0) + 1)
        for group in _spread(groups, epochs):
            keep.extend(_spread(group, toas_per_epoch))
    keep = np.sort(keep)

    thin = copy.copy(psr)
    for name in psr.columns + psr.vector_columns + psr.tensor_columns:
        if hasattr(psr, name):
            setattr(thin, name, getattr(psr, name)[keep])
    thin.flags = {flag: values[keep] for flag, values in psr.flags.items()}
    thin.mintoa, thin.maxtoa = thin.toas.min(), thin.toas.max()

    norm = np.sqrt(np.sum(thin.Mmat**2, axis=0))
    cols = np.flatnonzero(norm)
    _, R, pivots = scipy.linalg.qr(thin.Mmat[:, cols] / norm[cols], mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    thin.Mmat = thin.Mmat[:, np.sort(cols[pivots[:np.sum(diag > 1e-8 * diag[0])]])]
    return thin


def _spread(items, n):
    """At most `n` of `items`, evenly spaced and including both ends."""
    n = min(n, len(items))
    return [items[i] for i in np.linspace(0, len(items) - 1, n).round().astype(int)]


@pytest.fixture(scope="session")
def load_pulsar(request):
    """``load_pulsar("B1855+09")`` reads a NANOGrav 15-yr pulsar, thinned for speed.

    ``full=True`` keeps all the TOAs, for tests about behavior at real data scale.
    ``pytest --full-pulsars`` does so for every test. Pulsars are shared by the whole
    session, so tests must not modify them.
    """
    import discovery as ds

    full_pulsars = request.config.getoption("--full-pulsars")

    @functools.cache
    def load(name, full=False):
        psr = ds.Pulsar.read_feather(DATA / f"v1p1_de440_pint_bipm2019-{name}.feather")
        return psr if full or full_pulsars else _thin(psr)

    return load


@pytest.fixture(autouse=True)
def _restore_kernel_mode():
    """Snapshot the discovery kernel mode before each test and restore it after.

    Tests that switch modes (`ds.config(kernels=...)`) must not leak the last
    mode into later tests. This autouse net snapshots the module default and
    restores it after every test,
    so the suite is mode-independent regardless of any per-test reset
    convention. Import is lazy so tests that never touch discovery pay nothing
    at collection time.
    """
    try:
        import discovery as ds
    except Exception:
        yield
        return
    saved = ds.config()
    try:
        yield
    finally:
        ds.config(kernels=saved)


@pytest.fixture(scope="module", autouse=True, params=["metamath", "matrix"])
def default_kernels(request):
    """Run every test twice, with each kernel as the default."""
    import discovery as ds

    saved = ds.config()
    ds.config(kernels=request.param)
    yield
    ds.config(kernels=saved)
