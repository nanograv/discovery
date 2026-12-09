#!/usr/bin/env python3
"""Tests for discovery matrix operations"""

import glob
from pathlib import Path

import pytest
import numpy as np

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

import discovery as ds
from discovery import matrix

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(autouse=True)
def _matrix_mode():
    """This file tests `matrix.py` kernels directly (concrete Woodbury classes,
    solve_1d/solve_2d). The factory only returns them under matrix mode, which
    is the module default; pin it anyway so the file stays correct if the
    default flips. The root conftest autouse fixture restores the module
    default afterward."""
    ds.config(kernels="matrix")
    yield


class TestWoodburyKernel:
    def test_WoodburyKernel_varNP_vs_varP(self):
        """
        Test that WoodburyKernel_varNP with fixed white noise parameters
        produces the same results as WoodburyKernel_varP.

        This verifies that the varNP implementation correctly reduces to varP
        when the white noise parameters are held constant.
        """
        # Set random seed for reproducibility
        np.random.seed(42)

        # Create test data
        n_data = 100
        n_basis = 10

        y = np.random.randn(n_data)
        F = np.random.randn(n_data, n_basis)

        # Create base white noise diagonal matrix
        N_base = np.random.uniform(0.1, 2.0, n_data)

        # Fixed efac value for the test (non-trivial to avoid masking issues)
        fixed_efac = 1.3

        # Create a function that returns N (for varNP)
        # This simulates a white noise parameter that could vary
        wn_param_name = 'test_efac'
        def getN(params):
            # When called with the fixed value, should return N_base * efac**2
            # For this test, we'll use a simple scaling factor
            efac = params.get(wn_param_name, fixed_efac)
            return N_base * efac**2
        getN.params = [wn_param_name]

        # Create P_var for varying red noise parameters
        # Using a simple diagonal covariance for testing
        # P is typically the prior covariance matrix for GP coefficients
        rn_param_name = 'test_log10_A'

        # Create a simple variable diagonal P matrix
        def getP_diag(params):
            log10_A = params[rn_param_name]
            A = 10**log10_A
            return jnp.ones(n_basis) * A
        getP_diag.params = [rn_param_name]

        P_var = matrix.NoiseMatrix1D_var(getP_diag)

        # Create N_var object for varNP
        N_var = matrix.NoiseMatrix1D_var(getN)

        # Create N object for varP (fixed white noise at the scaled value)
        N_fixed = matrix.NoiseMatrix1D_novar(N_base * fixed_efac**2)

        # Construct both kernel models
        kernel_varNP = matrix.WoodburyKernel_varNP(N_var, F, P_var)
        kernel_varP = matrix.WoodburyKernel_varP(N_fixed, F, P_var)

        # Make kernelproduct functions
        kp_varNP = kernel_varNP.make_kernelproduct(y)
        kp_varP = kernel_varP.make_kernelproduct(y)

        # Test with a fixed white noise value (efac = 1.3, a non-trivial value)
        # This should make varNP behave identically to varP
        # Use red noise amplitude comparable to white noise for meaningful signal
        # Use non-trivial values to avoid masking issues (no 0.0 or 1.0)
        test_params_varNP = {
            wn_param_name: fixed_efac,  # Fixed white noise (1.3)
            rn_param_name: 0.3  # log10(A) = 0.3 => A ~ 2.0, comparable to white noise
        }

        # For varP, we only need the red noise parameter
        test_params_varP = {
            rn_param_name: 0.3
        }

        # Compute log-likelihood from both models
        logL_varNP = kp_varNP(test_params_varNP)
        logL_varP = kp_varP(test_params_varP)

        # They should be identical (within numerical precision)
        assert np.isclose(logL_varNP, logL_varP, rtol=1e-10, atol=1e-10), \
            f"varNP and varP should produce identical results when white noise is fixed. " \
            f"Got varNP={logL_varNP}, varP={logL_varP}, diff={abs(logL_varNP - logL_varP)}"

        # Test with a different red noise parameter value
        test_params_varNP_2 = {
            wn_param_name: fixed_efac,  # Keep white noise fixed at 1.3
            rn_param_name: 0.8  # log10(A) = 0.8 => A ~ 6.3
        }
        test_params_varP_2 = {
            rn_param_name: 0.8
        }

        logL_varNP_2 = kp_varNP(test_params_varNP_2)
        logL_varP_2 = kp_varP(test_params_varP_2)

        assert np.isclose(logL_varNP_2, logL_varP_2, rtol=1e-10, atol=1e-10), \
            f"varNP and varP should produce identical results for different parameters. " \
            f"Got varNP={logL_varNP_2}, varP={logL_varP_2}, diff={abs(logL_varNP_2 - logL_varP_2)}"

        # Verify that the two likelihood values are different for different parameters
        assert not np.isclose(logL_varNP, logL_varNP_2, rtol=1e-3, atol=0.01), \
            f"Likelihood should change with different red noise parameters. " \
            f"Got logL_1={logL_varNP}, logL_2={logL_varNP_2}, diff={abs(logL_varNP - logL_varNP_2)}"

        # Test with JIT compilation
        jit_kp_varNP = jax.jit(kp_varNP)
        jit_kp_varP = jax.jit(kp_varP)

        logL_varNP_jit = jit_kp_varNP(test_params_varNP)
        logL_varP_jit = jit_kp_varP(test_params_varP)

        assert np.isclose(logL_varNP_jit, logL_varP_jit, rtol=1e-10, atol=1e-10), \
            f"JIT-compiled varNP and varP should produce identical results. " \
            f"Got varNP={logL_varNP_jit}, varP={logL_varP_jit}, diff={abs(logL_varNP_jit - logL_varP_jit)}"

        # Verify JIT gives same results as non-JIT
        assert np.isclose(logL_varNP, logL_varNP_jit, rtol=1e-10, atol=1e-10), \
            "JIT and non-JIT varNP should give identical results"
        assert np.isclose(logL_varP, logL_varP_jit, rtol=1e-10, atol=1e-10), \
            "JIT and non-JIT varP should give identical results"

    @staticmethod
    def _oracle_b_mean_and_Sigma(y, N_diag, F, P_diag):
        NmF = F / N_diag[:, None]
        FtNmF = F.T @ NmF
        FtNmy = NmF.T @ y
        Sigma = np.diag(1.0 / P_diag) + FtNmF
        return np.linalg.solve(Sigma, FtNmy), Sigma

    def test_WoodburyKernel_varP_make_kernelsolve_simple(self):
        """Mean matches dense oracle; cf is lower Cholesky of Sigma."""
        np.random.seed(7)
        n_data, n_basis = 80, 6
        y = np.random.randn(n_data)
        F = np.random.randn(n_data, n_basis)
        N_diag = np.random.uniform(0.2, 1.5, n_data)
        rn_name = "test_log10_A"

        def getP_diag(params):
            return jnp.ones(n_basis) * (10 ** params[rn_name])

        getP_diag.params = [rn_name]
        P_var = matrix.NoiseMatrix1D_var(getP_diag)
        N_fixed = matrix.NoiseMatrix1D_novar(N_diag)
        kernel = matrix.WoodburyKernel_varP(N_fixed, F, P_var)

        ksolve = kernel.make_kernelsolve_simple(y)
        assert list(ksolve.params) == [rn_name]

        params = {rn_name: -0.4}
        b_mean, cf = ksolve(params)
        b_mean = np.asarray(b_mean)

        P_diag = np.ones(n_basis) * (10 ** params[rn_name])
        b_oracle, Sigma = self._oracle_b_mean_and_Sigma(y, N_diag, F, P_diag)
        np.testing.assert_allclose(b_mean, b_oracle, rtol=1e-10, atol=1e-12)

        # Lower-factor contract (sample_conditional depends on this)
        assert cf[1] is True
        L = np.tril(np.asarray(cf[0]))
        np.testing.assert_allclose(L @ L.T, Sigma, rtol=1e-10, atol=1e-12)

        FtNmy = F.T @ (y / N_diag)
        b_from_cf = np.asarray(matrix.jsp.linalg.cho_solve(cf, matrix.jnparray(FtNmy)))
        np.testing.assert_allclose(b_from_cf, b_oracle, rtol=1e-10, atol=1e-12)


class TestPulsarLikelihoodWithDelay:
    """Tests for PulsarLikelihood with deterministic delay signals (solar DM)
    and varying/fixed white noise configurations.

    While the name is `TestPulsarLikelihoodWithDelay` we are really testing different
    routes through matrix.py here, hence why it is in `test_matrix.py`.
    """

    @pytest.fixture(scope="class")
    def pulsar(self):
        psrf = sorted(glob.glob(str(DATA_DIR / "*-B1855+09.feather")))[0]
        return ds.Pulsar.read_feather(psrf)

    def test_vary_wn_with_delay_no_rn(self, pulsar):
        """Test PulsarLikelihood with varying white noise, deterministic delay,
        and no red noise evaluates to a finite log-likelihood."""
        psr = pulsar
        signals = [
            psr.residuals,
            ds.makenoise_measurement_simple(psr),
            ds.makegp_timing(psr),
            ds.makedelay(psr, ds.make_solardm(psr), name="solar"),
        ]
        psl = ds.PulsarLikelihood(signals)

        assert len(psl.logL.params) > 0

        newdict = ds.priordict_standard.copy()
        newdict['(.*)?_solar_n_earth'] = [0.0, 10.0]
        p0 = ds.sample_uniform(psl.logL.params, priordict=newdict)
        logL_val = psl.logL(p0)

        assert np.isfinite(logL_val), f"Log-likelihood should be finite, got {logL_val}"

    def test_vary_wn_with_delay_and_rednoise(self, pulsar):
        """Test PulsarLikelihood with varying white noise, deterministic delay,
        and red noise Fourier GP evaluates to a finite log-likelihood."""
        psr = pulsar
        signals = [
            psr.residuals,
            ds.makenoise_measurement_simple(psr),
            ds.makegp_timing(psr),
            ds.makegp_fourier(psr, ds.powerlaw, 30, name="rednoise"),
            ds.makedelay(psr, ds.make_solardm(psr), name="solar"),
        ]
        psl = ds.PulsarLikelihood(signals)

        assert len(psl.logL.params) > 0

        newdict = ds.priordict_standard.copy()
        newdict['(.*)?_solar_n_earth'] = [0.0, 10.0]
        p0 = ds.sample_uniform(psl.logL.params, priordict=newdict)
        p0['B1855+09_rednoise_log10_A'] = -30.0
        logL_val = psl.logL(p0)

        assert np.isfinite(logL_val), f"Log-likelihood should be finite, got {logL_val}"

    def test_delay_likelihoods_agree_when_rednoise_suppressed(self, pulsar):
        """Test that likelihoods with and without red noise agree when red noise
        amplitude is negligible, both using deterministic delay and varying white noise."""
        psr = pulsar

        signals_no_rn = [
            psr.residuals,
            ds.makenoise_measurement_simple(psr),
            ds.makegp_timing(psr),
            ds.makedelay(psr, ds.make_solardm(psr), name="solar"),
        ]
        psl_no_rn = ds.PulsarLikelihood(signals_no_rn)

        signals_rn = [
            psr.residuals,
            ds.makenoise_measurement_simple(psr),
            ds.makegp_timing(psr),
            ds.makegp_fourier(psr, ds.powerlaw, 30, name="rednoise"),
            ds.makedelay(psr, ds.make_solardm(psr), name="solar"),
        ]
        psl_rn = ds.PulsarLikelihood(signals_rn)

        newdict = ds.priordict_standard.copy()
        newdict['(.*)?_solar_n_earth'] = [0.0, 10.0]
        p0 = ds.sample_uniform(psl_rn.logL.params, priordict=newdict)
        p0['B1855+09_rednoise_log10_A'] = -30.0

        logL_no_rn = psl_no_rn.logL(p0)
        logL_rn = psl_rn.logL(p0)

        assert np.isfinite(logL_no_rn)
        assert np.isfinite(logL_rn)
        assert np.isclose(logL_no_rn, logL_rn, rtol=1e-4), \
            f"Likelihoods should agree when red noise is suppressed. " \
            f"Got no_rn={logL_no_rn}, rn={logL_rn}, diff={abs(logL_no_rn - logL_rn)}"

    def test_varN_kernelterms_agree_when_rednoise_suppressed(self, pulsar):
        """Test that WoodburyKernel_varN.make_kernelterms returns matching (a, b, c)
        for models with and without red noise, when red noise is suppressed."""
        psr = pulsar

        signals_no_rn = [
            psr.residuals,
            ds.makenoise_measurement_simple(psr),
            ds.makegp_timing(psr),
            ds.makedelay(psr, ds.make_solardm(psr), name="solar"),
        ]
        psl_no_rn = ds.PulsarLikelihood(signals_no_rn)

        signals_rn = [
            psr.residuals,
            ds.makenoise_measurement_simple(psr),
            ds.makegp_timing(psr),
            ds.makegp_fourier(psr, ds.powerlaw, 30, name="rednoise"),
            ds.makedelay(psr, ds.make_solardm(psr), name="solar"),
        ]
        psl_rn = ds.PulsarLikelihood(signals_rn)

        newdict = ds.priordict_standard.copy()
        newdict['(.*)?_solar_n_earth'] = [0.0, 10.0]
        p0 = ds.sample_uniform(psl_rn.logL.params, priordict=newdict)
        p0['B1855+09_rednoise_log10_A'] = -30.0

        # no-rn: psl.N is WoodburyKernel_varN directly
        kernel_no_rn = psl_no_rn.N
        assert isinstance(kernel_no_rn, matrix.WoodburyKernel_varN)

        # with-rn: psl.N is WoodburyKernel_varNP, inner N_var is WoodburyKernel_varN
        kernel_rn = psl_rn.N # .N_var
        assert isinstance(kernel_rn, matrix.WoodburyKernel_varNP)

        T = kernel_no_rn.F # doesn't really matter what this is...

        kterms_no_rn = kernel_no_rn.make_kernelterms(psl_no_rn.y, T)
        kterms_rn = kernel_rn.N_var.make_kernelterms(psl_rn.y, T)

        a_no_rn, b_no_rn, c_no_rn = kterms_no_rn(p0)
        a_rn, b_rn, c_rn = kterms_rn(p0)
        assert np.isclose(a_no_rn, a_rn, rtol=1e-12), \
            f"kernelterms 'a' should agree. Got no_rn={a_no_rn}, rn={a_rn}, diff={abs(a_no_rn - a_rn)}"
        assert np.allclose(b_no_rn, b_rn, rtol=1e-12), \
            f"kernelterms 'b' should agree. Max diff={np.max(np.abs(b_no_rn - b_rn))}"
        assert np.allclose(c_no_rn, c_rn, rtol=1e-12), \
            f"kernelterms 'c' should agree. Max diff={np.max(np.abs(c_no_rn - c_rn))}"

    def test_varN_kernelsolve_agree_when_rednoise_suppressed(self, pulsar):
        """Test that WoodburyKernel_varN.make_kernelsolve returns matching (TtSy, TtST)
        for models with and without red noise, when red noise is suppressed."""
        psr = pulsar

        signals_no_rn = [
            psr.residuals,
            ds.makenoise_measurement_simple(psr),
            ds.makegp_timing(psr),
            ds.makedelay(psr, ds.make_solardm(psr), name="solar"),
        ]
        psl_no_rn = ds.PulsarLikelihood(signals_no_rn)

        signals_rn = [
            psr.residuals,
            ds.makenoise_measurement_simple(psr),
            ds.makegp_timing(psr),
            ds.makegp_fourier(psr, ds.powerlaw, 30, name="rednoise"),
            ds.makedelay(psr, ds.make_solardm(psr), name="solar"),
        ]
        psl_rn = ds.PulsarLikelihood(signals_rn)

        newdict = ds.priordict_standard.copy()
        newdict['(.*)?_solar_n_earth'] = [0.0, 10.0]
        p0 = ds.sample_uniform(psl_rn.logL.params, priordict=newdict)
        p0['B1855+09_rednoise_log10_A'] = -30.0

        # no-rn: psl.N is WoodburyKernel_varN directly
        kernel_no_rn = psl_no_rn.N
        assert isinstance(kernel_no_rn, matrix.WoodburyKernel_varN)

        # with-rn: psl.N is WoodburyKernel_varNP, inner N_var is WoodburyKernel_varN
        kernel_rn = psl_rn.N.N_var
        assert isinstance(kernel_rn, matrix.WoodburyKernel_varN)

        T = kernel_no_rn.F

        ksolve_no_rn = kernel_no_rn.make_kernelsolve(psl_no_rn.y, T)
        ksolve_rn = kernel_rn.make_kernelsolve(psl_rn.y, T)

        TtSy_no_rn, TtST_no_rn = ksolve_no_rn(p0)
        TtSy_rn, TtST_rn = ksolve_rn(p0)

        assert np.allclose(TtSy_no_rn, TtSy_rn, rtol=1e-12), \
            f"kernelsolve TtSy should agree. Max diff={np.max(np.abs(TtSy_no_rn - TtSy_rn))}"
        assert np.allclose(TtST_no_rn, TtST_rn, rtol=1e-12), \
            f"kernelsolve TtST should agree. Max diff={np.max(np.abs(TtST_no_rn - TtST_rn))}"


class TestWoodburyKernelNovarChoLower:
    """JAX cho_solve requires a hashable Python bool for the SciPy `lower` flag."""

    def _novar_kernel(self):
        np.random.seed(0)
        n_data, n_basis = 32, 4
        y0 = np.random.randn(n_data)
        F = np.random.randn(n_data, n_basis)
        N = matrix.NoiseMatrix1D_novar(np.full(n_data, 0.25))
        P = matrix.NoiseMatrix1D_novar(np.full(n_basis, 1.0))
        return matrix.WoodburyKernel_novar(N, F, P), y0

    def test_cf_lower_is_python_bool(self):
        kernel, _ = self._novar_kernel()
        assert type(kernel.cf[1]) is bool

    def test_callable_y_kernelproduct_tolerates_ndarray_lower(self):
        """Regression for CI: SciPy can hand back array(False) as `lower`."""
        kernel, y0 = self._novar_kernel()
        kernel.cf = (kernel.cf[0], np.array(False))

        def y_var(params):
            return y0

        y_var.params = []
        kp = kernel.make_kernelproduct(y_var)
        val = float(kp({}))
        assert np.isfinite(val)


class TestMakeUind:
    def test_variable_epoch_sizes_pad_with_zero(self):
        U = np.array(
            [
                [1, 0],
                [1, 0],
                [1, 1],
                [0, 1],
                [1, 0],
            ],
            dtype=float,
        )
        Uind = matrix.make_uind(U)
        assert Uind.shape == (2, 5)
        # 1-based TOA indices, zero-padded rows.
        assert list(Uind[0]) == [1, 2, 3, 5, 0]
        assert list(Uind[1]) == [3, 4, 0, 0, 0]

    def test_empty_basis_returns_empty_index_table(self):
        U = np.zeros((5, 0), dtype=float)
        Uind = matrix.make_uind(U)
        assert Uind.shape == (0, 1)
        assert Uind.dtype.kind == 'i'


class TestNoiseMatrix12DNovar:
    """NoiseMatrix12D_novar is the constant analog of NoiseMatrix12D_var and
    dispatches on the ndim of the evaluated prior (1D diagonal vs 2D full)."""

    def test_1d_returns_1d_novar(self):
        N = jnp.array([1.0, 2.0, 3.0])
        out = matrix.NoiseMatrix12D_novar(N)
        assert isinstance(out, matrix.NoiseMatrix1D_novar)
        np.testing.assert_allclose(np.asarray(out.N), np.asarray(N))

    def test_2d_returns_2d_novar(self):
        N = jnp.eye(3) * 2.0
        out = matrix.NoiseMatrix12D_novar(N)
        assert isinstance(out, matrix.NoiseMatrix2D_novar)
        np.testing.assert_allclose(np.asarray(out.N), np.asarray(N))

    def test_result_is_constant_kernel(self):
        assert isinstance(matrix.NoiseMatrix12D_novar(jnp.ones(4)),
                          matrix.ConstantKernel)
        assert isinstance(matrix.NoiseMatrix12D_novar(jnp.eye(4)),
                          matrix.ConstantKernel)
