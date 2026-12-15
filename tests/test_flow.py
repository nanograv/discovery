"""Histogram distances shown by the flow training plot."""

import numpy as np
import pytest

pytest.importorskip("flowjax")
pytest.importorskip("matplotlib")
pytest.importorskip("IPython")

from discovery.flow import hellinger


def test_hellinger_uses_both_sample_ranges():
    narrow = np.array([0.0, 1.0])
    wide = np.array([0.0, 1.0, 2.0, 3.0])
    expected = np.sqrt(1.0 - 1.0 / np.sqrt(2.0))

    assert hellinger(narrow, wide, bins=4) == pytest.approx(expected)
    assert hellinger(wide, narrow, bins=4) == pytest.approx(expected)


def test_hellinger_identical_and_disjoint_samples():
    first = np.arange(6.0)
    assert hellinger(first, first, bins=6) == 0.0
    assert hellinger(first, first + 10.0, bins=6) == pytest.approx(1.0)


def test_hellinger_preserves_mass_outside_a_fixed_range():
    distance = hellinger([0.0, 1.0], [0.0, 1.0, 2.0, 3.0], bins=2, range=(0, 1))
    assert distance == pytest.approx(np.sqrt(1.0 - 1.0 / np.sqrt(2.0)))


def test_hellinger_uses_bin_masses_not_densities():
    distance = hellinger([0.5, 0.5], [0.5, 1.5], bins=[0.0, 1.0, 3.0])
    assert distance == pytest.approx(np.sqrt(1.0 - 1.0 / np.sqrt(2.0)))


def test_hellinger_requires_nonempty_samples():
    with pytest.raises(ValueError, match="non-empty"):
        hellinger([0.5], [])
