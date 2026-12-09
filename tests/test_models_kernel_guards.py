"""Guards on discovery.models builders that construct matrix.* kernels directly."""
import pytest

import discovery as ds


def test_outlier_builder_requires_matrix():
    pytest.importorskip("numpyro")
    from discovery.models.nanograv_single_pulsar_outlier import (
        make_outlier_likelihood,
    )

    saved = ds.config()
    ds.config(kernels="metamath")
    try:
        with pytest.raises(NotImplementedError, match=r"ds\.config"):
            make_outlier_likelihood(None)
    finally:
        ds.config(kernels=saved)
