"""Matrix.py → metamath patch mappings, shared by the test harness.

Until `signals.py` is migrated to construct metamath kernel objects
directly, the metamath path needs `signals.py`'s `matrix.X(...)` calls to
resolve to the corresponding `metamath` classes. That's what this module
provides:

- ``_PATCHES`` — the matrix.* → metamath swap table.
- ``apply_patches()`` / ``restore_patches()`` — install / undo the swaps
  persistently. ``ds.config(kernels=...)`` does not call these; it uses
  ``_kernels.set_mode``.
- ``patched_kernels()`` — a context manager that installs the patches
  for the duration of a block (used by the test harness).

``apply_patches`` records the matrix classes captured at import.
``restore_patches`` writes those back, including when ``apply_patches``
ran inside ``patched_kernels()`` and that context had installed the
metamath classes.

Once ``signals.py`` is migrated, every patch entry becomes a no-op (the
target name already produces a metamath kernel) and this module can be
deleted.
"""
from contextlib import contextmanager

from . import matrix
# Single source of truth for the matrix-name -> metamath-class map lives in
# `_kernels`; the test harness's `mh_patched` route reuses it here so the
# monkeypatch and the production factory can never drift apart.
from ._kernels import _METAMATH as _PATCHES


# `_originals` is None when no patches are installed; otherwise it is the
# saved dict of original attribute values to restore on `restore_patches()`.
# Those values are the classes `matrix` held at import. Snapshotting
# `matrix.*` at call time is wrong: `patched_kernels()` may already have
# installed the metamath classes, and `restore_patches()` would write them
# back for the rest of the process.
_originals = None
_import_originals = {name: getattr(matrix, name) for name in _PATCHES}


def apply_patches():
    """Install the matrix→metamath patches on `discovery.matrix`. Idempotent.

    Subsequent calls while patches are already active are no-ops (the
    saved originals are not overwritten). Originals are the import-time
    matrix classes, not whatever `matrix.*` points at when this is called.
    """
    global _originals
    if _originals is not None:
        return
    _originals = dict(_import_originals)
    for name, replacement in _PATCHES.items():
        setattr(matrix, name, replacement)


def restore_patches():
    """Reverse `apply_patches()`. No-op if patches aren't installed."""
    global _originals
    if _originals is None:
        return
    for name, original in _originals.items():
        setattr(matrix, name, original)
    _originals = None


@contextmanager
def patched_kernels():
    """Context-manager form: install the patches for the duration of a block.

    Used by the parity test harness's `mh_patched` route. On enter it
    captures whatever ``matrix.*`` currently points at and restores that
    on exit. ``apply_patches`` inside the block records the import-time
    classes, so a later ``restore_patches`` writes those back rather than
    the metamath classes this context installed. This context's own exit
    still restores the values captured on enter.
    """
    saved = {}
    for name, replacement in _PATCHES.items():
        saved[name] = getattr(matrix, name)
        setattr(matrix, name, replacement)
    try:
        yield
    finally:
        for name, original in saved.items():
            setattr(matrix, name, original)
