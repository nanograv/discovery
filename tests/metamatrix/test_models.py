"""`discovery.models` builders follow `ds.config(kernels=...)`."""

import numpy as np
import pytest

import discovery as ds
from discovery import likelihood_metamath
from discovery.models import nanograv

from ._comparison import assert_close


@pytest.mark.parametrize("build", [nanograv.makemodel_curn, nanograv.makemodel_hd])
def test_nanograv(psrs, build):
    ds.config(kernels="matrix")
    ref = build(psrs)
    np.random.seed(0)
    p0 = ds.sample_uniform(ref.logL.params)

    ds.config(kernels="metamath")
    try:
        model = build(psrs)
    finally:
        ds.config(kernels="matrix")

    assert isinstance(model, likelihood_metamath.ArrayLikelihood)
    assert_close(model.logL(p0), ref.logL(p0), kind="logL", name=build.__name__)
