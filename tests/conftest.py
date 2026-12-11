import pytest


@pytest.fixture(autouse=True)
def _restore_kernel_mode():
    """Snapshot the discovery kernel mode before each test and restore it after.

    Tests that switch modes (`ds.config(kernels=...)`) must not leak the last
    mode into later tests. This autouse net snapshots the module default
    (currently 'matrix'; metamath is opt-in) and restores it after every test,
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
