"""Small guards on the metamath likelihood classes."""

import pytest

import discovery as ds
import discovery.recipes as R


@pytest.fixture
def metamath():
    ds.config(kernels="metamath")
    yield
    ds.config(kernels="matrix")


@pytest.mark.parametrize("recipe", [R.intrinsic_rn, R.intrinsic_rn_plus_global_hd])
def test_cglogL_is_not_implemented(psrs, metamath, recipe):
    with pytest.raises(NotImplementedError, match="make_kernelterms"):
        recipe(psrs).cglogL()
