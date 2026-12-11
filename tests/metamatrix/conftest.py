"""Fixtures for matrix.py-vs-metamath parity tests."""

import jax
import pytest

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="session")
def psr(load_pulsar):
    """Single pulsar fixture — B1855+09."""
    return load_pulsar("B1855+09")


@pytest.fixture(scope="session")
def psrs(load_pulsar):
    """Multi-pulsar fixture — 3 pulsars for Global/Array tests."""
    return [load_pulsar(name) for name in ("B1855+09", "J0023+0923", "J0030+0451")]
