"""ArrayLikelihood must reject signals it cannot apply without a commongp."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from discovery.likelihood import ArrayLikelihood as MatrixArrayLikelihood
from discovery.likelihood_metamath import ArrayLikelihood as MetamathArrayLikelihood


def test_matrix_rejects_extsignals_and_transform_without_commongp():
    with pytest.raises(ValueError, match="commongp"):
        MatrixArrayLikelihood([], extsignals=[object()])
    with pytest.raises(ValueError, match="commongp"):
        MatrixArrayLikelihood([], transform=object())
    with pytest.raises(ValueError, match="commongp"):
        MatrixArrayLikelihood([], extsignals=[object()], transform=object())


def test_metamath_rejects_extsignals_transform_reference_without_commongp():
    with pytest.raises(ValueError, match="commongp"):
        MetamathArrayLikelihood([], extsignals=[object()])
    with pytest.raises(ValueError, match="commongp"):
        MetamathArrayLikelihood([], transform=object())
    with pytest.raises(ValueError, match="commongp"):
        MetamathArrayLikelihood([], reference={"a": 1.0})
    with pytest.raises(ValueError, match="commongp"):
        MetamathArrayLikelihood(
            [], extsignals=[object()], transform=object(), reference={"a": 1.0}
        )


def test_defaults_still_construct_without_commongp():
    MatrixArrayLikelihood([])
    MetamathArrayLikelihood([])
    MatrixArrayLikelihood([], transform=None, extsignals=None)
    MetamathArrayLikelihood([], transform=None, extsignals=None, reference=None)


def test_commongp_keeps_extsignals_transform_and_reference():
    gp, transform, reference = object(), object(), {"a": 1.0}
    ext = SimpleNamespace(Fs=[], name="ext")  # no pulsars, so no bases
    matrix = MatrixArrayLikelihood([], commongp=gp, extsignals=[ext], transform=transform)
    assert matrix.commongp is gp
    assert matrix.extsignals == [ext]
    assert matrix.transform is transform

    metamath = MetamathArrayLikelihood(
        [], commongp=gp, extsignals=[ext], transform=transform, reference=reference
    )
    assert metamath.commongp is gp
    assert metamath.extsignals == [ext]
    assert metamath.transform is transform
    assert metamath.reference == reference
