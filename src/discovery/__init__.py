"""Discovery"""
from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)

from .const import *
from .matrix import *
from .params import *
from .prior import *
from .signals import *
from .likelihood import *
from .params import *
from .optimal import *
from .solar import *
from .pulsar import *
from .deterministic import *

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _metadata_version

# The version lives in pyproject.toml; read it from the installed distribution.
try:
    __version__ = _metadata_version("discovery-pulsar")
except _PackageNotFoundError:  # imported from a source tree that was never installed
    __version__ = "0+unknown"

_KERNELS = "metamath"
_LIKELIHOOD_CLASSES = ("PulsarLikelihood", "GlobalLikelihood", "ArrayLikelihood")


_BACKEND_KEYS = ("backend", "factor", "working", "regularize_FtNmF")


def config(kernels=None, **kwargs):
    """Select the kernel-implementation subsystem the top-level likelihoods use.

    Parameters
    ----------
    kernels : {'matrix', 'metamath'}, optional
        - 'matrix'  : the legacy closure-based path in `likelihood.py`,
                      built on `matrix.py` classes.
        - 'metamath': the graph-based path in `likelihood_metamath.py`,
                      built on `metamath.py` classes.

        Distinct from `utils.config(backend=...)`, which switches the
        underlying numerical backend (numpy vs jax). This switch picks
        which kernel implementation backs the likelihoods: it sets the
        `_kernels` factory mode (so `signals.py` builds the right kernels)
        and rebinds the top-level likelihood classes.

        `backend`, `factor`, `working`, and `regularize_FtNmF` are forwarded
        to `utils.config`. This name used to be `matrix.config`, which
        accepted those arguments directly.

        When called, rebinds `discovery.PulsarLikelihood`,
        `discovery.GlobalLikelihood`, and `discovery.ArrayLikelihood` to the
        corresponding classes from the chosen module, and the kernel classes
        (`discovery.NoiseMatrix1D_novar`, etc.) likewise. Existing class
        references already imported into user code are NOT updated — call
        `config()` before constructing models.

    Returns the current kernels setting if called with no arguments.
    """
    global _KERNELS

    backend_kwargs = {}
    for key in _BACKEND_KEYS:
        if key in kwargs:
            backend_kwargs[key] = kwargs.pop(key)
    if kwargs:
        unexpected = next(iter(kwargs))
        raise TypeError(f"config() got an unexpected keyword argument {unexpected!r}")
    if backend_kwargs:
        from .utils import config as config_backend

        config_backend(**backend_kwargs)

    if kernels is None:
        if backend_kwargs:
            return None
        return _KERNELS

    if kernels not in ("matrix", "metamath"):
        raise ValueError(
            f"unknown kernels {kernels!r}; expected 'matrix' or 'metamath'"
        )

    from . import _kernels

    _kernels.set_mode(kernels)

    if kernels == "metamath":
        from . import likelihood_metamath as _src
    else:
        from . import likelihood as _src

    import sys
    pkg = sys.modules[__name__]
    for name in _LIKELIHOOD_CLASSES:
        setattr(pkg, name, getattr(_src, name))
    for name in _kernels._METAMATH:
        setattr(pkg, name, getattr(_kernels, name))

    _KERNELS = kernels


# Bind the top-level names to the default kernels.
config(kernels=_KERNELS)
