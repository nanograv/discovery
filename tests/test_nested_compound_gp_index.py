"""Nesting single-pulsar GPs must preserve the coefficient order used by clogL."""

from __future__ import annotations

import pytest

import discovery as ds


def _coefficient_blocks(gp):
    # sample_conditional uses the slices, while clogL concatenates in key order.
    return list(gp.index.items())


@pytest.mark.parametrize("two_pairs", [False, True], ids=["pair-and-single", "two-pairs"])
def test_nested_compound_gp_index_matches_flat(load_pulsar, two_pairs):
    psr = load_pulsar("J0557+1551")
    span = ds.getspan([psr])
    red = ds.makegp_fourier(psr, ds.powerlaw, 3, T=span, name="rednoise")
    dm = ds.makegp_fourier(psr, ds.powerlaw, 2, T=span, fourierbasis=ds.fourierbasis_dm, name="dmgp")
    ecorr = ds.makegp_ecorr(psr, variable=True)

    left = ds.CompoundGP([red, dm])
    if two_pairs:
        chrom = ds.makegp_fourier(psr, ds.powerlaw, 1, T=span, fourierbasis=ds.fourierbasis_dm, name="chrom")
        nested = ds.CompoundGP([left, ds.CompoundGP([chrom, ecorr])])
        flat = ds.CompoundGP([red, dm, chrom, ecorr])
    else:
        nested = ds.CompoundGP([left, ecorr])
        flat = ds.CompoundGP([red, dm, ecorr])

    assert _coefficient_blocks(nested) == _coefficient_blocks(flat)
