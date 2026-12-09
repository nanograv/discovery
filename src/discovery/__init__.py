"""Discovery"""
from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)

from .const import *
from .matrix import *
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
