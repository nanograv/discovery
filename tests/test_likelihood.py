#!/usr/bin/env python3
"""Tests for discovery likelihood"""

from pathlib import Path
import pytest

import numpy as np

import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

import discovery as ds


class TestLikelihood:
    def _singlepsr_likelihoods(self, psr):
        yield ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement_simple(psr)])

        yield ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr)])

        yield ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr, psr.noisedict)])

        yield ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr),
                                   ds.makegp_ecorr(psr)])

        yield ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr, psr.noisedict),
                                   ds.makegp_ecorr(psr, psr.noisedict)])

        mdl = ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr, psr.noisedict),
                                   ds.makegp_ecorr(psr, psr.noisedict),
                                   ds.makegp_timing(psr, svd=True)])
        p0 = ds.sample_uniform(mdl.logL.params)
        yield mdl, p0

        yield ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr, psr.noisedict, ecorr=True),
                                   ds.makegp_timing(psr, svd=True)]), p0

        mdl = ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr),
                                   ds.makegp_ecorr(psr),
                                   ds.makegp_timing(psr, svd=True),
                                   ds.makegp_fourier(psr, ds.powerlaw, components=30, name='rednoise')])
        p0 = ds.sample_uniform(mdl.logL.params)
        yield mdl, p0

        yield ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr, ecorr=True),
                                   ds.makegp_timing(psr, svd=True, variable=True),
                                   ds.makegp_fourier(psr, ds.powerlaw, components=30, name='rednoise')]), p0

        yield ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr, psr.noisedict),
                                   ds.makegp_ecorr(psr, psr.noisedict),
                                   ds.makegp_timing(psr, svd=True),
                                   ds.makegp_fourier(psr, ds.powerlaw, components=30, name='rednoise')])

        yield ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr, psr.noisedict),
                                   ds.makegp_ecorr(psr, psr.noisedict),
                                   ds.makegp_timing(psr, svd=True),
                                   ds.makegp_fourier(psr, ds.partial(ds.powerlaw, gamma=4.33), components=30, name='rednoise')])

        p0 = {f'{psr.name}_rednoise_log10_rho(30)': 1e-6 * np.random.randn(30)}
        yield ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr, psr.noisedict),
                                   ds.makegp_ecorr(psr, psr.noisedict),
                                   ds.makegp_timing(psr, svd=True),
                                   ds.makegp_fourier(psr, ds.freespectrum, components=30, name='rednoise')]), p0

    def _multipsr_likelihoods(self, psrs):
        yield ds.ArrayLikelihood([ds.PulsarLikelihood([psr.residuals,
                                                       ds.makenoise_measurement(psr, psr.noisedict),
                                                       ds.makegp_ecorr(psr, psr.noisedict),
                                                       ds.makegp_timing(psr, svd=True),
                                                       ds.makegp_fourier(psr, ds.powerlaw, components=30, name='rednoise')])
                                  for psr in psrs])

        T = ds.getspan(psrs)
        mdl = ds.ArrayLikelihood([ds.PulsarLikelihood([psr.residuals,
                                                       ds.makenoise_measurement(psr, psr.noisedict),
                                                       ds.makegp_ecorr(psr, psr.noisedict),
                                                       ds.makegp_timing(psr, svd=True),
                                                       ds.makegp_fourier(psr, ds.powerlaw, components=30, T=T, name='rednoise'),
                                                       ds.makegp_fourier(psr, ds.powerlaw, components=14, T=T, name='crn',
                                                                         common=['crn_log10_A', 'crn_gamma'])])
                                  for psr in psrs])
        p0 = ds.sample_uniform(mdl.logL.params)
        yield mdl, p0

        yield ds.ArrayLikelihood([ds.PulsarLikelihood([psr.residuals,
                                                       ds.makenoise_measurement(psr, psr.noisedict),
                                                       ds.makegp_ecorr(psr, psr.noisedict),
                                                       ds.makegp_timing(psr, svd=True)]) for psr in psrs],
                                 commongp = [ds.makecommongp_fourier(psrs, ds.powerlaw, components=30, T=T, name='rednoise'),
                                             ds.makecommongp_fourier(psrs, ds.powerlaw, components=14, T=T, name='crn',
                                                                     common=['crn_log10_A', 'crn_gamma'])]), p0

        yield ds.ArrayLikelihood([ds.PulsarLikelihood([psr.residuals,
                                                       ds.makenoise_measurement(psr, psr.noisedict),
                                                       ds.makegp_ecorr(psr, psr.noisedict),
                                                       ds.makegp_timing(psr, svd=True)]) for psr in psrs],
                                 commongp = ds.makecommongp_fourier(psrs, ds.makepowerlaw_crn(components=14), components=30, T=T, name='rednoise',
                                                                    common=['crn_log10_A', 'crn_gamma'])), p0

        mdl = ds.ArrayLikelihood([ds.PulsarLikelihood([psr.residuals,
                                                       ds.makenoise_measurement(psr, psr.noisedict),
                                                       ds.makegp_ecorr(psr, psr.noisedict),
                                                       ds.makegp_timing(psr, svd=True)]) for psr in psrs],
                                 commongp = ds.makecommongp_fourier(psrs, ds.powerlaw, components=30, T=T, name='rednoise'),
                                 globalgp = ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf, components=14, T=T, name='gw'))
        p0 = ds.sample_uniform(mdl.logL.params)
        yield mdl, p0

        yield ds.GlobalLikelihood([ds.PulsarLikelihood([psr.residuals,
                                                        ds.makenoise_measurement(psr, psr.noisedict),
                                                        ds.makegp_ecorr(psr, psr.noisedict),
                                                        ds.makegp_timing(psr, svd=True),
                                                        ds.makegp_fourier(psr, ds.powerlaw, components=30, T=T, name='rednoise')]) for psr in psrs],
                                  globalgp = ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf, components=14, T=T, name='gw')), p0

    def _multipsr_fftcov_likelihoods(self, psrs):
        """Test likelihoods using FFT-based covariance GPs"""
        T = ds.getspan(psrs)
        t0 = ds.getstart(psrs)

        # Test with makecommongp_fftcov for red noise
        mdl = ds.ArrayLikelihood([ds.PulsarLikelihood([psr.residuals,
                                                       ds.makenoise_measurement(psr, psr.noisedict),
                                                       ds.makegp_ecorr(psr, psr.noisedict),
                                                       ds.makegp_timing(psr, svd=True)]) for psr in psrs],
                                 commongp = ds.makecommongp_fftcov(psrs, ds.powerlaw, components=51, T=T, t0=t0,
                                                                   order=1, name='rednoise'))
        # Access params to initialize and calculate matrices
        params = mdl.logL.params
        p0 = ds.sample_uniform(params)
        yield mdl, p0

        # Test with GlobalLikelihood using makeglobalgp_fftcov
        mdl = ds.GlobalLikelihood([ds.PulsarLikelihood([psr.residuals,
                                                        ds.makenoise_measurement(psr, psr.noisedict),
                                                        ds.makegp_ecorr(psr, psr.noisedict),
                                                        ds.makegp_timing(psr, svd=True),
                                                        ds.makegp_fftcov(psr, ds.powerlaw, components=51, T=T,
                                                                         t0=t0, order=1, name='rednoise')]) for psr in psrs],
                                  globalgp = ds.makeglobalgp_fftcov(psrs, ds.powerlaw, ds.hd_orf,
                                                                    components=21, T=T, t0=t0, order=1, name='gw'))
        params = mdl.logL.params
        p0 = ds.sample_uniform(params)
        yield mdl, p0

        # Test with different oversample and fmax_factor parameters
        mdl = ds.ArrayLikelihood([ds.PulsarLikelihood([psr.residuals,
                                                       ds.makenoise_measurement(psr, psr.noisedict),
                                                       ds.makegp_ecorr(psr, psr.noisedict),
                                                       ds.makegp_timing(psr, svd=True)]) for psr in psrs],
                                 commongp = ds.makecommongp_fftcov(psrs, ds.powerlaw, components=51, T=T, t0=t0,
                                                                   order=1, name='rednoise'),
                                 globalgp = ds.makeglobalgp_fftcov(psrs, ds.powerlaw, ds.hd_orf,
                                                                   components=21, T=T, t0=t0, order=1,
                                                                   oversample=5, fmax_factor=2, name='gw'))
        params = mdl.logL.params
        p0 = ds.sample_uniform(params)
        yield mdl, p0

        # Test with monopole ORF
        mdl = ds.GlobalLikelihood([ds.PulsarLikelihood([psr.residuals,
                                                        ds.makenoise_measurement(psr, psr.noisedict),
                                                        ds.makegp_ecorr(psr, psr.noisedict),
                                                        ds.makegp_timing(psr, svd=True)]) for psr in psrs],
                                  globalgp = ds.makeglobalgp_fftcov(psrs, ds.powerlaw, ds.monopole_orf,
                                                                    components=21, T=T, t0=t0, order=1, name='gw'))
        params = mdl.logL.params
        p0 = ds.sample_uniform(params)
        yield mdl, p0

    @pytest.mark.integration
    def test_multipsr_fftcov_likelihood(self):
        """Test multi-pulsar likelihoods with FFT-based covariance GPs"""
        data_dir = Path(__file__).resolve().parent.parent / "data"

        psrfile1 = data_dir / "v1p1_de440_pint_bipm2019-B1855+09.feather"
        psrfile2 = data_dir / "v1p1_de440_pint_bipm2019-J0023+0923.feather"
        psrs = [ds.Pulsar.read_feather(psrfile1),
                ds.Pulsar.read_feather(psrfile2)]

        for model in self._multipsr_fftcov_likelihoods(psrs):
            # All models return a suggested parameter set
            if isinstance(model, tuple):
                model, p0 = model
                logl = model.logL
            else:
                logl = model.logL
                p0 = ds.sample_uniform(logl.params)

            # Verify params are accessible (this initializes matrices)
            assert logl.params is not None
            assert len(logl.params) > 0

    @pytest.mark.integration
    def test_multipsr_likelihood(self):
        data_dir = Path(__file__).resolve().parent.parent / "data"

        psrfile1 = data_dir / "v1p1_de440_pint_bipm2019-B1855+09.feather"
        psrfile2 = data_dir / "v1p1_de440_pint_bipm2019-J0023+0923.feather"
        psrs = [ds.Pulsar.read_feather(psrfile1),
                ds.Pulsar.read_feather(psrfile2)]

        p0_old = None
        for model in self._multipsr_likelihoods(psrs):
            # some models return also a suggested parameter set
            if isinstance(model, tuple):
                model, p0 = model
                logl = model.logL
            else:
                logl = model.logL
                p0 = ds.sample_uniform(logl.params)

            l1 = logl(p0)
            l2 = jax.jit(logl)(p0)

            assert np.allclose(l1, l2)

            if p0 == p0_old:
                assert np.allclose(l1, l1_old, atol=0.1)

            p0_old, l1_old = p0, l1

    @pytest.mark.integration
    def test_singlepsr_likelihood(self):
        data_dir = Path(__file__).resolve().parent.parent / "data"

        psrfile = data_dir / "v1p1_de440_pint_bipm2019-B1855+09.feather"
        psr = ds.Pulsar.read_feather(psrfile)

        p0_old = None
        for model in self._singlepsr_likelihoods(psr):
            if isinstance(model, tuple):
                model, p0 = model
                logl = model.logL
            else:
                logl = model.logL
                p0 = ds.sample_uniform(logl.params)

            l1 = logl(p0)
            l2 = jax.jit(logl)(p0)

            assert np.allclose(l1, l2)

            if p0 and p0 == p0_old:
                assert np.allclose(l1, l1_old, atol=0.1)

            p0_old, l1_old = p0, l1

    @pytest.mark.integration
    def test_compare_enterprise(self):
        # The directory containing the pulsar feather files should be parallel to the tests directory
        data_dir = Path(__file__).resolve().parent.parent / "data"

        # Choose two pulsars for reproducibility
        psr_files = [
            data_dir / "v1p1_de440_pint_bipm2019-B1855+09.feather",
            data_dir / "v1p1_de440_pint_bipm2019-B1953+29.feather",
        ]

        # Construct a list of Pulsar objects
        psrs = [ds.Pulsar.read_feather(psr) for psr in psr_files]

        # Get the timespan
        tspan = ds.getspan(psrs)

        # Construct the discovery global likelihood for CURN
        gl = ds.GlobalLikelihood(
            (
                ds.PulsarLikelihood(
                    [
                        psrs[ii].residuals,
                        ds.makenoise_measurement(psrs[ii], psrs[ii].noisedict),
                        ds.makegp_ecorr(psrs[ii], psrs[ii].noisedict, enterprise=True),
                        ds.makegp_timing(psrs[ii], svd=True),
                        ds.makegp_fourier(psrs[ii], ds.powerlaw, 30, T=tspan, name="red_noise"),
                        ds.makegp_fourier(
                            psrs[ii], ds.powerlaw, 14, T=tspan, common=["gw_log10_A", "gw_gamma"], name="gw"
                        ),
                    ]
                )
                for ii in range(len(psrs))
            )
        )

        # Get the jitted discovery log-likelihood
        jlogl = jax.jit(gl.logL)

        # Set parameters to feed likelihood
        initial_position = {
            "B1855+09_red_noise_gamma": 6.041543719234379,
            "B1855+09_red_noise_log10_A": -14.311870465932676,
            "B1953+29_red_noise_gamma": 2.037363188329115,
            "B1953+29_red_noise_log10_A": -16.748409409147907,
            "gw_gamma": 1.6470255693110927,
            "gw_log10_A": -14.236953140132435,
        }

        # Enterprise log-likelihood for this choice of parameters (omits -n/2 log(2 pi))
        enterprise_ll = 145392.54369264

        # Discovery includes the Gaussian normalization -n/2 log(2 pi), whereas
        # enterprise omits it.
        ntot = sum(len(p.toas) for p in psrs)
        ll_difference = enterprise_ll - (jlogl(initial_position) + 0.5 * ntot * np.log(2 * np.pi))

        assert float(jax.numpy.abs(ll_difference)) <= 1e-6

    @pytest.mark.integration
    def test_singlepsr_conditional_constant_wn(self):
        """Test sample_conditional with constant white noise (WoodburyKernel_varP)."""
        data_dir = Path(__file__).resolve().parent.parent / "data"
        psrfile = data_dir / "v1p1_de440_pint_bipm2019-B1855+09.feather"
        psr = ds.Pulsar.read_feather(psrfile)

        # constant WN (noisedict provided) + ecorr + red noise
        mdl = ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr, psr.noisedict),
                                   ds.makegp_ecorr(psr, psr.noisedict),
                                   ds.makegp_fourier(psr, ds.powerlaw, components=30, name='rednoise')])
        p0 = ds.sample_uniform(mdl.logL.params)

        # logL should work and be JIT-consistent
        l1 = mdl.logL(p0)
        l2 = jax.jit(mdl.logL)(p0)
        assert np.allclose(l1, l2)

        # sample_conditional should produce dict of GP coefficients
        key = jax.random.PRNGKey(42)
        key, cond_draw = mdl.sample_conditional(key, p0)
        assert isinstance(cond_draw, dict)
        assert len(cond_draw) > 0
        for name, coeffs in cond_draw.items():
            assert coeffs.shape[0] > 0

    @pytest.mark.integration
    def test_singlepsr_conditional_varying_wn(self):
        """Test sample_conditional with varying white noise (WoodburyKernel_varNP).

        This is the case that was broken when WoodburyKernel_varNP
        changed its inner noise attribute from .N to .N_var.
        """
        data_dir = Path(__file__).resolve().parent.parent / "data"
        psrfile = data_dir / "v1p1_de440_pint_bipm2019-B1855+09.feather"
        psr = ds.Pulsar.read_feather(psrfile)

        # varying WN (no noisedict) + ecorr + red noise
        mdl = ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr),
                                   ds.makegp_ecorr(psr),
                                   ds.makegp_fourier(psr, ds.powerlaw, components=30, name='rednoise')])
        p0 = ds.sample_uniform(mdl.logL.params)

        # logL should work and be JIT-consistent
        l1 = mdl.logL(p0)
        l2 = jax.jit(mdl.logL)(p0)
        assert np.allclose(l1, l2)

        # sample_conditional should produce dict of GP coefficients
        key = jax.random.PRNGKey(42)
        key, cond_draw = mdl.sample_conditional(key, p0)
        assert isinstance(cond_draw, dict)
        assert len(cond_draw) > 0
        for name, coeffs in cond_draw.items():
            assert coeffs.shape[0] > 0
    
    @pytest.mark.integration
    def test_singlepsr_conditional_varying_wn_free_chromatic(self):
        """Test sample_conditional with varying white noise (WoodburyKernel_varNP).

        This is the case that was broken when WoodburyKernel_varNP
        changed its inner noise attribute from .N to .N_var.
        """
        data_dir = Path(__file__).resolve().parent.parent / "data"
        psrfile = data_dir / "v1p1_de440_pint_bipm2019-B1855+09.feather"
        psr = ds.Pulsar.read_feather(psrfile)

        # varying WN (no noisedict) + ecorr + red noise + dm noise + free chromatic noise
        mdl = ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr),
                                   ds.makegp_ecorr(psr),
                                   ds.makegp_fourier(psr, ds.powerlaw, components=30, name='rednoise'),
                                   ds.makegp_fourier(psr, ds.powerlaw, fourierbasis=ds.fourierbasis_dm, components=30, name='dm_gp'),
                                   ds.makegp_fourier(psr, ds.powerlaw, fourierbasis=ds.fourierbasis_chrom, components=30, name='chrom_gp')])
        p0 = ds.sample_uniform(mdl.logL.params)

        # logL should work and be JIT-consistent
        l1 = mdl.logL(p0)
        l2 = jax.jit(mdl.logL)(p0)
        assert np.allclose(l1, l2)

        # sample_conditional should produce dict of GP coefficients
        key = jax.random.PRNGKey(42)
        key, cond_draw = mdl.sample_conditional(key, p0)
        assert isinstance(cond_draw, dict)
        assert len(cond_draw) > 0
        for name, coeffs in cond_draw.items():
            assert coeffs.shape[0] > 0

    @pytest.mark.integration
    def test_singlepsr_conditional_varying_wn_simple(self):
        """Test sample_conditional with varying WN and *no* constant GPs.

        When there is no ecorr/timing wrapping the noise into a
        WoodburyKernel_novar, the inner N of the outermost kernel is
        a bare NoiseMatrix, exercising make_kernelsolve_simple.
        """
        data_dir = Path(__file__).resolve().parent.parent / "data"
        psrfile = data_dir / "v1p1_de440_pint_bipm2019-B1855+09.feather"
        psr = ds.Pulsar.read_feather(psrfile)

        # varying WN (no noisedict), no ecorr, just red noise
        mdl = ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr),
                                   ds.makegp_fourier(psr, ds.powerlaw, components=30, name='rednoise')])
        p0 = ds.sample_uniform(mdl.logL.params)

        # logL should work
        l1 = mdl.logL(p0)
        l2 = jax.jit(mdl.logL)(p0)
        assert np.allclose(l1, l2)

        # sample_conditional
        key = jax.random.PRNGKey(42)
        key, cond_draw = mdl.sample_conditional(key, p0)
        assert isinstance(cond_draw, dict)
        assert len(cond_draw) > 0

    @pytest.mark.integration
    def test_chromatic_quad_gp_variable_index_shared(self):
        """Smoke test: chromatic quadratic GP with a *variable* (free) chromatic index.

        Intended use case: pair the chromatic quadratic GP (``makegp_improper_varF``
        with the callable ``chromatic_quad_basis``) with a free chromatic Fourier GP,
        giving both ``name='chrom_gp'`` so they share the single chromatic-index
        parameter ``idx``. Exercises the callable (VariableGP) branch.
        """
        data_dir = Path(__file__).resolve().parent.parent / "data"
        psrfile = data_dir / "v1p1_de440_pint_bipm2019-B1855+09.feather"
        psr = ds.Pulsar.read_feather(psrfile)

        quad = ds.makegp_improper_varF(psr, ds.chromatic_quad_basis(psr),
                                       name='chrom_gp', param_names=['alpha'])
        chrom = ds.makegp_fourier(psr, ds.powerlaw, fourierbasis=ds.fourierbasis_chrom,
                                  components=30, name='chrom_gp')

        # the quadratic GP contributes a variable design matrix keyed by the shared index
        assert quad.F.params == ['B1855+09_chrom_gp_alpha']
        assert np.asarray(quad.F({'B1855+09_chrom_gp_alpha': 4.0})).shape == (len(psr.toas), 3)

        mdl = ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr),
                                   ds.makegp_timing(psr, svd=True),
                                   quad,
                                   chrom])

        # both signals reference the same chromatic index -> a single unique parameter
        alpha_params = {p for p in mdl.logL.params if p.endswith('chrom_gp_alpha')}
        assert alpha_params == {'B1855+09_chrom_gp_alpha'}
        # the shared parameter must not be duplicated in the aggregated parameter list
        assert len(mdl.logL.params) == len(set(mdl.logL.params))

        p0 = ds.sample_uniform(mdl.logL.params)
        l1 = mdl.logL(p0)
        l2 = jax.jit(mdl.logL)(p0)
        assert np.isfinite(l1)
        assert np.allclose(l1, l2)

    @pytest.mark.integration
    def test_chromatic_quad_gp_fixed_index(self):
        """Smoke test: chromatic quadratic GP with a *fixed* chromatic index.

        When the index is supplied via ``noisedict``, ``makegp_improper_varF`` takes
        the non-callable (ConstantGP) branch with a fixed design matrix. Paired with a
        free chromatic Fourier GP as in the intended use case.
        """
        data_dir = Path(__file__).resolve().parent.parent / "data"
        psrfile = data_dir / "v1p1_de440_pint_bipm2019-B1855+09.feather"
        psr = ds.Pulsar.read_feather(psrfile)

        quad = ds.makegp_improper_varF(psr, ds.chromatic_quad_basis(psr),
                                       name='chrom_gp', param_names=['alpha'],
                                       noisedict={f'{psr.name}_chrom_gp_alpha': 4.0})
        chrom = ds.makegp_fourier(psr, ds.powerlaw, fourierbasis=ds.fourierbasis_chrom,
                                  components=30, name='chrom_gp')

        # fixed index -> constant design matrix, no free parameter from the quad GP
        assert not callable(quad.F)
        assert np.asarray(quad.F).shape == (len(psr.toas), 3)
        assert not any('chrom_gp_alpha' in p for p in getattr(quad.Phi, 'params', []))

        mdl = ds.PulsarLikelihood([psr.residuals,
                                   ds.makenoise_measurement(psr),
                                   ds.makegp_timing(psr, svd=True),
                                   quad,
                                   chrom])

        p0 = ds.sample_uniform(mdl.logL.params)
        l1 = mdl.logL(p0)
        l2 = jax.jit(mdl.logL)(p0)
        assert np.isfinite(l1)
        assert np.allclose(l1, l2)

    @staticmethod
    def _varF_only_model(psr, T):
        # the chromatic index appears only in the varF basis, never in phi, and the
        # white noise is free, so the noise kernel is a WoodburyKernel_varNP
        quad = ds.makegp_improper_varF(psr, ds.chromatic_quad_basis(psr),
                                       name='chrom_gp', param_names=['alpha'])
        rn = ds.makegp_fourier(psr, ds.powerlaw, components=10, T=T, name='rednoise')
        return ds.PulsarLikelihood([psr.residuals, ds.makenoise_measurement(psr),
                                    ds.makegp_timing(psr, svd=True), quad, rn])

    def test_varNP_callable_F_params(self, load_pulsar):
        """Regression: WoodburyKernel_varNP methods must list the callable F's params."""
        psrs = [load_pulsar(name) for name in ['B1855+09', 'B1937+21']]
        T = ds.getspan(psrs)

        N = self._varF_only_model(psrs[0], T).N
        T0 = np.ones((len(psrs[0].toas), 1))
        alpha = 'B1855+09_chrom_gp_alpha'
        kterms = N.make_kernelterms(psrs[0].residuals, T0)
        if ds.config() == 'matrix':
            assert type(N).__name__ == 'WoodburyKernel_varNP'
            fns = [N.make_solve_1d(), N.make_solve_2d(), kterms]
        else:
            fns = [ds.metamatrix.func(graph) for graph in (N.make_solve, kterms)]
        for fn in [*fns, N.make_kernelsolve(psrs[0].residuals, T0)]:
            assert alpha in fn.params

        gl = ds.GlobalLikelihood([self._varF_only_model(psr, T) for psr in psrs],
                                 ds.makeglobalgp_fourier(psrs, ds.powerlaw, ds.hd_orf,
                                                         5, T, name='gw'))
        assert {p for p in gl.logL.params if p.endswith('chrom_gp_alpha')} == \
               {'B1855+09_chrom_gp_alpha', 'B1937+21_chrom_gp_alpha'}
        assert np.isfinite(gl.logL(ds.sample_uniform(gl.logL.params)))

class TestConditionalAllVariable:
    """Regression: all-variable GPs must support conditional / sample_conditional."""

    @pytest.fixture
    def psr(self, load_pulsar):
        return load_pulsar("B1855+09")

    def test_conditional_variable_timing_plus_red(self, psr):
        N = ds.NoiseMatrix1D_novar(psr.toaerrs ** 2)
        tm = ds.makegp_timing(psr, svd=True, variable=True)
        # name="rednoise" so params match priordict_standard (not bare "red")
        red = ds.makegp_fourier(psr, ds.powerlaw, components=10, name="rednoise")
        like = ds.PulsarLikelihood([psr.residuals, N, tm, red])

        assert type(like.N).__name__ == ("WoodburyKernel_varP" if ds.config() == "matrix" else "WoodburyKernel")
        assert like.N.N is N

        p0 = ds.sample_uniform(like.logL.params)
        mu, cf = like.conditional(p0)
        mu = np.asarray(mu)

        n_tm, n_red = tm.F.shape[1], red.F.shape[1]
        assert mu.shape[0] == n_tm + n_red
        names = list(like.N.index)
        assert any("timingmodel_coefficients" in n for n in names)
        assert any("rednoise_coefficients" in n for n in names)

        # Lower-factor contract on the joint precision
        assert cf[1] is True
        L = np.tril(np.asarray(cf[0]))
        assert L.shape == (mu.shape[0], mu.shape[0])

        key = jax.random.PRNGKey(0)
        _, draws = like.sample_conditional(key, p0)
        assert set(draws) == set(like.N.index)
        for name, sli in like.N.index.items():
            assert np.asarray(draws[name]).shape == (sli.stop - sli.start,)

    def test_conditional_red_only_does_not_crash(self, psr):
        """Minimal simple-branch smoke: measurement + one variable Fourier GP."""
        N = ds.NoiseMatrix1D_novar(psr.toaerrs ** 2)
        red = ds.makegp_fourier(psr, ds.powerlaw, components=10, name="rednoise")
        like = ds.PulsarLikelihood([psr.residuals, N, red])
        assert type(like.N).__name__ == ("WoodburyKernel_varP" if ds.config() == "matrix" else "WoodburyKernel")

        p0 = ds.sample_uniform(like.logL.params)
        mu, cf = like.conditional(p0)
        assert np.asarray(mu).shape[0] == red.F.shape[1]
        assert cf[1] is True


class TestLikelihoodMatchesGaussian:
    """Every Gaussian log-likelihood matches a dense scipy.stats.multivariate_normal
    reference (including the -n/2 log(2 pi) normalization, and -(n + m)/2 log(2 pi)
    for clogL)."""

    @staticmethod
    def _synth(seed=0, n=25, m_const=3, m_var=4):
        rng = np.random.default_rng(seed)
        y = rng.normal(0.0, 1.0, n)
        N0 = rng.uniform(0.5, 2.0, n)
        Fc = rng.normal(0.0, 0.5, (n, m_const))
        Pc = rng.uniform(0.3, 1.5, m_const)
        Fv = rng.normal(0.0, 0.5, (n, m_var))
        Pv0 = rng.uniform(0.3, 1.5, m_var)
        d0 = rng.normal(0.0, 0.4, n)
        return y, N0, Fc, Pc, Fv, Pv0, d0

    @staticmethod
    def _make_N_var(N0, name='efac'):
        def getN(params):
            return jnp.asarray(N0) * params[name] ** 2
        getN.params = [name]
        return ds.NoiseMatrix1D_var(getN)

    @staticmethod
    def _make_P_var(Pv0, name='amp'):
        def getP(params):
            return jnp.asarray(Pv0) * (10.0 ** params[name])
        getP.params = [name]
        return ds.NoiseMatrix1D_var(getP)

    @staticmethod
    def _make_delay(d0, name='d'):
        def delay(params):
            return params[name] * jnp.asarray(d0)
        delay.params = [name]
        return delay

    @staticmethod
    def _make_F_var(Fv, name='fscale'):
        def getF(params):
            return jnp.asarray(Fv) * params[name]
        getF.params = [name]
        return getF

    @staticmethod
    def _mvn_logpdf(y, C):
        import scipy.stats as ss
        return float(ss.multivariate_normal(mean=np.zeros(len(y)), cov=C).logpdf(y))

    @pytest.mark.parametrize('case,with_delay', [
        (case, with_delay)
        for case in [
            'NoiseMatrix1D_novar',
            'NoiseMatrix1D_var',
            'WoodburyKernel_novar',
            'WoodburyKernel_varP',
            'WoodburyKernel_varP_nested',
            'WoodburyKernel_varFP',
            'WoodburyKernel_varN',
            'WoodburyKernel_varNP',
            'WoodburyKernel_varNP_nested',
        ]
        for with_delay in ([False] if case == 'NoiseMatrix1D_var' else [False, True])
    ])
    def test_single_pulsar_matches_dense(self, case, with_delay):
        y, N0, Fc, Pc, Fv, Pv0, d0 = self._synth(seed=11)
        params = {'efac': 1.3, 'amp': -0.2, 'fscale': 1.2, 'd': 0.7}
        y_eff = y - params['d'] * d0 if with_delay else y
        delay_args = [self._make_delay(d0)] if with_delay else []

        N_novar = ds.NoiseMatrix1D_novar(N0)
        N_var = self._make_N_var(N0)
        cgp = ds.ConstantGP(ds.NoiseMatrix1D_novar(Pc), Fc)
        vgp = ds.VariableGP(self._make_P_var(Pv0), Fv)
        vgp_varF = ds.VariableGP(self._make_P_var(Pv0), self._make_F_var(Fv))

        N_eff = N0 * (params['efac'] ** 2 if 'varN' in case or case == 'NoiseMatrix1D_var' else 1.0)
        Pv_eff = Pv0 * (10.0 ** params['amp'])

        if case == 'NoiseMatrix1D_novar':
            psl = ds.PulsarLikelihood([y, N_novar] + delay_args)
            C = np.diag(N_eff)
        elif case == 'NoiseMatrix1D_var':
            psl = ds.PulsarLikelihood([y, N_var])
            C = np.diag(N_eff)
        elif case == 'WoodburyKernel_novar':
            psl = ds.PulsarLikelihood([y, N_novar, cgp] + delay_args)
            C = np.diag(N_eff) + Fc @ np.diag(Pc) @ Fc.T
        elif case == 'WoodburyKernel_varP':
            psl = ds.PulsarLikelihood([y, N_novar, vgp] + delay_args)
            C = np.diag(N_eff) + Fv @ np.diag(Pv_eff) @ Fv.T
        elif case == 'WoodburyKernel_varP_nested':
            psl = ds.PulsarLikelihood([y, N_novar, cgp, vgp] + delay_args)
            C = np.diag(N_eff) + Fc @ np.diag(Pc) @ Fc.T + Fv @ np.diag(Pv_eff) @ Fv.T
        elif case == 'WoodburyKernel_varFP':
            psl = ds.PulsarLikelihood([y, N_novar, vgp_varF] + delay_args)
            F_eff = Fv * params['fscale']
            C = np.diag(N_eff) + F_eff @ np.diag(Pv_eff) @ F_eff.T
        elif case == 'WoodburyKernel_varN':
            psl = ds.PulsarLikelihood([y, N_var, cgp] + delay_args)
            C = np.diag(N_eff) + Fc @ np.diag(Pc) @ Fc.T
        elif case == 'WoodburyKernel_varNP':
            psl = ds.PulsarLikelihood([y, N_var, vgp] + delay_args)
            C = np.diag(N_eff) + Fv @ np.diag(Pv_eff) @ Fv.T
        elif case == 'WoodburyKernel_varNP_nested':
            psl = ds.PulsarLikelihood([y, N_var, cgp, vgp] + delay_args)
            C = np.diag(N_eff) + Fc @ np.diag(Pc) @ Fc.T + Fv @ np.diag(Pv_eff) @ Fv.T

        # matrix dispatches each case to its own class (WoodburyKernel_varP, ...);
        # metamath has one class per family (NoiseMatrix1D, WoodburyKernel).
        expected_type = case.replace('_nested', '')
        assert type(psl.N).__name__ == (expected_type if ds.config() == "matrix"
                                        else expected_type.split('_')[0])

        sub = {k: params[k] for k in psl.logL.params}
        got = float(psl.logL(sub))
        expected = self._mvn_logpdf(y_eff, C)
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    @pytest.mark.parametrize('kernel_kind,with_delay,with_global', [
        ('WoodburyKernel_novar', False, False),
        ('WoodburyKernel_novar', False, True),
        ('WoodburyKernel_varP', False, True),
        ('WoodburyKernel_varP', True, True),
        ('WoodburyKernel_varN', False, True),
        ('WoodburyKernel_varN', True, True),
        ('WoodburyKernel_varNP', False, True),
    ])
    def test_global_likelihood_matches_dense(self, kernel_kind, with_delay, with_global):
        import scipy.linalg as sl

        rng = np.random.default_rng(23)
        ns = [14, 18]
        m_g = 3
        orf = np.array([[1.0, 0.25], [0.25, 1.0]])
        gw_diag = np.array([0.8, 0.5, 0.3])

        psls, Cs, ys_eff, Fgs = [], [], [], []
        params = {'gw_scale': 0.1}

        for i, n in enumerate(ns):
            y, N0, Fc, Pc, Fv, Pv0, d0 = self._synth(seed=30 + i, n=n, m_const=2, m_var=3)
            efac_k, amp_k, d_k = f'p{i}_efac', f'p{i}_amp', f'p{i}_d'
            params[efac_k] = 1.1 + 0.1 * i
            params[amp_k] = -0.3 + 0.1 * i
            params[d_k] = 0.5 + 0.2 * i

            y_eff = y - params[d_k] * d0 if with_delay else y
            delay_args = [self._make_delay(d0, d_k)] if with_delay else []

            N_novar = ds.NoiseMatrix1D_novar(N0)
            N_var = self._make_N_var(N0, efac_k)
            cgp = ds.ConstantGP(ds.NoiseMatrix1D_novar(Pc), Fc)
            vgp = ds.VariableGP(self._make_P_var(Pv0, amp_k), Fv)

            if kernel_kind == 'WoodburyKernel_novar':
                psl = ds.PulsarLikelihood([y, N_novar, cgp] + delay_args)
                Ci = np.diag(N0) + Fc @ np.diag(Pc) @ Fc.T
            elif kernel_kind == 'WoodburyKernel_varP':
                psl = ds.PulsarLikelihood([y, N_novar, vgp] + delay_args)
                Ci = np.diag(N0) + Fv @ np.diag(Pv0 * 10.0 ** params[amp_k]) @ Fv.T
            elif kernel_kind == 'WoodburyKernel_varN':
                psl = ds.PulsarLikelihood([y, N_var, cgp] + delay_args)
                Ci = np.diag(N0 * params[efac_k] ** 2) + Fc @ np.diag(Pc) @ Fc.T
            elif kernel_kind == 'WoodburyKernel_varNP':
                psl = ds.PulsarLikelihood([y, N_var, vgp] + delay_args)
                Ci = np.diag(N0 * params[efac_k] ** 2) + Fv @ np.diag(Pv0 * 10.0 ** params[amp_k]) @ Fv.T

            assert type(psl.N).__name__ == (kernel_kind if ds.config() == "matrix" else "WoodburyKernel")
            psls.append(psl)
            Cs.append(Ci)
            ys_eff.append(y_eff)
            Fgs.append(rng.normal(0.0, 0.4, (n, m_g)))

        C = sl.block_diag(*Cs)
        globalgp = None
        if with_global:
            def getPhi(params):
                return jnp.kron(jnp.asarray(orf), jnp.diag(jnp.asarray(gw_diag) * 10.0 ** params['gw_scale']))
            getPhi.params = ['gw_scale']
            globalgp = ds.GlobalVariableGP(ds.NoiseMatrix2D_var(getPhi), Fgs)
            globalgp.Phi_inv = None
            Phi_eff = np.kron(orf, np.diag(gw_diag * 10.0 ** params['gw_scale']))
            Fg_blk = sl.block_diag(*Fgs)
            C = C + Fg_blk @ Phi_eff @ Fg_blk.T

        gl = ds.GlobalLikelihood(psls, globalgp=globalgp)
        sub = {k: params[k] for k in gl.logL.params}
        got = float(gl.logL(sub))
        expected = self._mvn_logpdf(np.concatenate(ys_eff), C)
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    @pytest.mark.parametrize('mode', [
        'no_gp',
        'commongp',
        'commongp_delay',
        'commongp_varN',
        'commongp_globalgp',
        'commongp_globalgp_delay',
    ])
    def test_array_likelihood_matches_dense(self, mode):
        import scipy.linalg as sl

        rng = np.random.default_rng(41)
        ns = [15, 19]
        m_c, m_g = 4, 3
        orf = np.array([[1.0, 0.3], [0.3, 1.0]])
        gw_diag = np.array([0.7, 0.4, 0.2])

        with_delay = 'delay' in mode
        with_varN = 'varN' in mode
        with_common = mode != 'no_gp'
        with_global = 'globalgp' in mode

        psls, Cs, ys_eff, Fcs, Pvs, Fgs = [], [], [], [], [], []
        params = {'c_amp': -0.25, 'gw_scale': 0.15}

        for i, n in enumerate(ns):
            y, N0, Fc, Pc, Fv, Pv0, d0 = self._synth(seed=50 + i, n=n, m_const=2, m_var=m_c)
            efac_k, d_k = f'p{i}_efac', f'p{i}_d'
            params[efac_k] = 1.2 + 0.15 * i
            params[d_k] = 0.6 - 0.2 * i

            y_eff = y - params[d_k] * d0 if with_delay else y
            delay_args = [self._make_delay(d0, d_k)] if with_delay else []
            N = self._make_N_var(N0, efac_k) if with_varN else ds.NoiseMatrix1D_novar(N0)
            cgp = ds.ConstantGP(ds.NoiseMatrix1D_novar(Pc), Fc)

            psls.append(ds.PulsarLikelihood([y, N, cgp] + delay_args))
            N_eff = N0 * (params[efac_k] ** 2 if with_varN else 1.0)
            Cs.append(np.diag(N_eff) + Fc @ np.diag(Pc) @ Fc.T)
            ys_eff.append(y_eff)
            Fcs.append(Fv)
            Pvs.append(Pv0)
            Fgs.append(rng.normal(0.0, 0.4, (n, m_g)))

        C = sl.block_diag(*Cs)
        commongp = None
        if with_common:
            Pvs_arr = np.array(Pvs)
            def getPc(params):
                return jnp.asarray(Pvs_arr) * (10.0 ** params['c_amp'])
            getPc.params = ['c_amp']
            commongp = ds.VariableGP(ds.VectorNoiseMatrix1D_var(getPc), Fcs)
            commongp.index = {f'p{i}_c': slice(i * m_c, (i + 1) * m_c) for i in range(len(ns))}
            Fc_blk = sl.block_diag(*Fcs)
            Pc_eff = np.concatenate([Pv * 10.0 ** params['c_amp'] for Pv in Pvs])
            C = C + Fc_blk @ np.diag(Pc_eff) @ Fc_blk.T

        globalgp = None
        if with_global:
            def getPhi(params):
                return jnp.kron(jnp.asarray(orf), jnp.diag(jnp.asarray(gw_diag) * 10.0 ** params['gw_scale']))
            getPhi.params = ['gw_scale']
            globalgp = ds.GlobalVariableGP(ds.NoiseMatrix2D_var(getPhi), Fgs)
            globalgp.Phi_inv = None
            Phi_eff = np.kron(orf, np.diag(gw_diag * 10.0 ** params['gw_scale']))
            Fg_blk = sl.block_diag(*Fgs)
            C = C + Fg_blk @ Phi_eff @ Fg_blk.T

        al = ds.ArrayLikelihood(psls, commongp=commongp, globalgp=globalgp)
        sub = {k: params[k] for k in al.logL.params}
        got = float(al.logL(sub))
        expected = self._mvn_logpdf(np.concatenate(ys_eff), C)
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    @pytest.mark.parametrize('kind', ['varP', 'varNP', 'array_commongp'])
    def test_clogL_matches_joint_and_bayes(self, kind):
        import scipy.stats as ss

        rng = np.random.default_rng(77)

        if kind in ('varP', 'varNP'):
            y, N0, Fc, Pc, Fv, Pv0, _ = self._synth(seed=80, n=20, m_const=2, m_var=4)
            params = {'efac': 1.25, 'amp': -0.3}
            c_draw = rng.normal(0.0, 0.5, Fv.shape[1])

            N = self._make_N_var(N0) if kind == 'varNP' else ds.NoiseMatrix1D_novar(N0)
            cgp = ds.ConstantGP(ds.NoiseMatrix1D_novar(Pc), Fc)
            vgp = ds.VariableGP(self._make_P_var(Pv0), Fv)
            vgp.index = {'gp_c': slice(0, Fv.shape[1])}

            psl = ds.PulsarLikelihood([y, N, cgp, vgp])
            N_eff = N0 * (params['efac'] ** 2 if kind == 'varNP' else 1.0)
            Sigma_N = np.diag(N_eff) + Fc @ np.diag(Pc) @ Fc.T
            Pv_eff = Pv0 * (10.0 ** params['amp'])

            # Reference 1: direct joint log p(y, c) = log N(y | Fc, Sigma_N) + log N(c | 0, Pv)
            joint_ref = (
                self._mvn_logpdf(y - Fv @ c_draw, Sigma_N)
                + self._mvn_logpdf(c_draw, np.diag(Pv_eff))
            )

            sub_marg = {k: params[k] for k in psl.logL.params}
            sub_joint = {**sub_marg, 'gp_c': jnp.asarray(c_draw)}
            got = float(psl.clogL(sub_joint))
            np.testing.assert_allclose(got, joint_ref, rtol=1e-10)

            # Reference 2: Bayes identity clogL(y, c) == logL(y) + log N(c | mu, Sigma^-1)
            mu, cf = psl.conditional(sub_marg)
            L = np.tril(np.asarray(cf[0]))
            Prec = L @ L.T
            Cov_cond = np.linalg.inv(Prec)
            log_p_c_given_y = float(ss.multivariate_normal(mean=np.asarray(mu), cov=Cov_cond).logpdf(c_draw))
            np.testing.assert_allclose(got, float(psl.logL(sub_marg)) + log_p_c_given_y, rtol=1e-10)
        else:
            ns = [14, 17]
            m_c = 4
            psls, Sigma_Ns, ys, Fcs, Pvs, c_draws = [], [], [], [], [], []
            params = {'c_amp': -0.2}
            for i, n in enumerate(ns):
                y, N0, Fc, Pc, Fv, Pv0, _ = self._synth(seed=90 + i, n=n, m_const=2, m_var=m_c)
                cgp = ds.ConstantGP(ds.NoiseMatrix1D_novar(Pc), Fc)
                psls.append(ds.PulsarLikelihood([y, ds.NoiseMatrix1D_novar(N0), cgp]))
                Sigma_Ns.append(np.diag(N0) + Fc @ np.diag(Pc) @ Fc.T)
                ys.append(y)
                Fcs.append(Fv)
                Pvs.append(Pv0)
                c_draws.append(rng.normal(0.0, 0.5, m_c))

            Pvs_arr = np.array(Pvs)
            def getPc(params):
                return jnp.asarray(Pvs_arr) * (10.0 ** params['c_amp'])
            getPc.params = ['c_amp']
            commongp = ds.VariableGP(ds.VectorNoiseMatrix1D_var(getPc), Fcs)
            commongp.index = {f'p{i}_c': slice(0, m_c) for i in range(len(ns))}

            al = ds.ArrayLikelihood(psls, commongp=commongp)
            sub_joint = {**params, **{f'p{i}_c': jnp.asarray(c_draws[i]) for i in range(len(ns))}}
            got = float(al.clogL(sub_joint))

            joint_ref = sum(
                self._mvn_logpdf(ys[i] - Fcs[i] @ c_draws[i], Sigma_Ns[i])
                + self._mvn_logpdf(c_draws[i], np.diag(Pvs[i] * 10.0 ** params['c_amp']))
                for i in range(len(ns))
            )
            np.testing.assert_allclose(got, joint_ref, rtol=1e-10)
