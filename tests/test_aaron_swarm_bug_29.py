"""apply_patches inside patched_kernels must restore discovery.matrix."""

from __future__ import annotations

from pathlib import Path

from discovery import _kernel_switch as ks
from discovery import matrix

_SRC = Path(__file__).resolve().parents[1] / "src"


def test_apply_patches_inside_patched_kernels_restores_matrix():
    """Enter and exit the patch context; matrix.* must be its own classes."""
    assert Path(matrix.__file__).resolve().is_relative_to(_SRC), matrix.__file__
    names = tuple(ks._PATCHES)
    originals = {name: getattr(matrix, name) for name in names}
    try:
        with ks.patched_kernels():
            ks.apply_patches()
        ks.restore_patches()
        for name in names:
            assert getattr(matrix, name) is originals[name], name
    finally:
        for name, original in originals.items():
            setattr(matrix, name, original)
        ks._originals = None
