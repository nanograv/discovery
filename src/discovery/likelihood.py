import functools
from typing import Callable
# from dataclasses import dataclass

import numpy as np
import jax

from . import matrix
from . import signals
from . import metamatrix
from . import metamath
from . import _kernels
from . import summary
from . import utils

# import jax

# Kernel
#   ConstantKernel
#       define solve_1d, perhaps solve_2d (operate on numpy)
#   VariableKernel
#       define make_solve_1d, perhaps make_solve_2d (return functions that operate on jax)
#
#   all define make_kernelproduct (make_kernelterms)
#
# GP
#   ConstantGP
#       consists of a ConstantKernel and a numpy matrix
#   VariableGP
#       consists of a VariableKernel and a numpy matrix
#
# WoodburyKernel can return a ConstantKernel or a VariableKernel

# npta = je.PulsarLikelihood(je.residuals(psr),
#                            je.makenoise_measurement(psr, noisedict),
#                            je.makegp_ecorr(psr, noisedict),
#                            je.makegp_timing(psr),
#                            je.makegp_fourier('red_noise', psr, je.powerlaw, 10),
#                            je.makegp_fourier('red_noise', psr,
#                                              je.makepowerlaw_crn(5), 10, T=Tspan,
#                                              common=['crn_log10_A', 'crn_gamma']),
#                            concat=True)

def ffunc(graph):
    if callable(graph):
        return graph

    func = metamatrix.func(graph)

    def outfunc(params):
        return func(params=params)
    outfunc.params = func.params

    if hasattr(func, 'graph'):
        outfunc.graph = func.graph

    return outfunc


def _logl_outside_trace(method):
    """Build a logL closure outside any active JAX trace.

    The legacy precompute (and, on the metamath path, constant folding) runs
    on first access. Under ``jax.jit`` those values would be tracers cached
    in the closure.
    """
    @functools.wraps(method)
    def wrapped(self):
        with jax.ensure_compile_time_eval():
            return method(self)
    return wrapped


class PulsarLikelihood(summary.SummaryMixin):
    def __init__(self, args, concat=True):
        # retain the original components so the model can describe itself
        # (see discovery.summary); the math path uses only y, delay, N below.
        # `concat` is kept too so the kernel-tree view knows whether GPs were
        # fused into one Woodbury layer or chained.
        self.signals = list(args)
        self.concat = concat

        y     = [arg for arg in args if isinstance(arg, np.ndarray) or isinstance(arg, jax.Array)]
        delay = [arg for arg in args if callable(arg)]
        noise = [arg for arg in args if isinstance(arg, matrix.Kernel)]
        cgps  = [arg for arg in args if isinstance(arg, matrix.ConstantGP)]
        vgps  = [arg for arg in args if isinstance(arg, matrix.VariableGP)]
        # pgps  = [arg for arg in args if isinstance(arg, matrix.ComponentGP)]

        if len(y) == 0 and len(delay) == 0:
            raise ValueError("I need exactly one residual vector or one or more delay functions.")
        if len(y) > 1 or len(noise) > 1:
            raise ValueError("Only one residual vector and one noise Kernel allowed.")
        elif len(noise) == 0:
            raise ValueError("I need exactly one noise Kernel.")

        if len(y) == 0:
            y = [0.0]

        noise, y = noise[0], y[0]

        if _kernels.get_mode() == "metamath" and type(noise).__module__ == metamath.__name__:
            raise TypeError(
                "The legacy likelihood.PulsarLikelihood was given metamath kernels. Use discovery.PulsarLikelihood, "
                "or call discovery.config(kernels='matrix') before building the signals.")

        if any(getattr(gp, 'project', False) for gp in cgps + vgps):
            raise NotImplementedError(
                "project=True (timing-model projection) needs discovery.config(kernels='metamath').")

        if cgps:
            if len(cgps) > 1 and concat:
                cgp = matrix.CompoundGP(cgps)
                csm = matrix.WoodburyKernel(noise, cgp.F, cgp.Phi)
            else:
                csm = noise
                for cgp in cgps:
                    csm = matrix.WoodburyKernel(csm, cgp.F, cgp.Phi)
        else:
            csm = noise

        if vgps:
            for vgp in vgps:
                if hasattr(vgp, 'gpname') and vgp.gpname == 'gw':
                    self.gw = vgp

            if len(vgps) > 1 and concat:
                vgp = matrix.CompoundGP(vgps)
                vsm = matrix.WoodburyKernel(csm, vgp.F, vgp.Phi)
                vsm.index = getattr(vgp, 'index', None)
                vsm.mean = getattr(vgp, 'mean', None)
            else:
                vsm = csm
                for vgp in vgps:
                    vsm = matrix.WoodburyKernel(vsm, vgp.F, vgp.Phi)
                    vsm.index = getattr(vgp, 'index', None)
                    vsm.mean = getattr(vgp, 'mean', None)
        else:
            vsm = csm

        if len(delay) > 0:
            y = matrix.CompoundDelay(y, delay)

        self.y, self.delay, self.N = y, delay, vsm

        # a bit kludgy, we'll find a better way
        for gp in cgps + vgps:
            if hasattr(gp, 'name'):
                self.name = gp.name

    # allow replacement of residuals
    def __setattr__(self, name, value):
        if name == 'residuals' and 'logL' in self.__dict__:
            self.y = value

            if len(self.delay) > 0:
                self.y = matrix.CompoundDelay(self.y, self.delay)

            del self.logL
        else:
            self.__dict__[name] = value

    @functools.cached_property
    def sample_conditional(self):
        cond = self.conditional
        index = self.N.index

        def sample_cond(key, params):
            mu, cf = cond(params)

            key, subkey = matrix.jnpsplit(key)
            c = mu + matrix.jsp.linalg.solve_triangular(cf[0].T, matrix.jnpnormal(subkey, mu.shape), lower=False)

            return key, {par: c[sli] for par, sli in index.items()}

        sample_cond.params = cond.params

        return sample_cond

    @functools.cached_property
    def conditional(self):
        if hasattr(self.N, 'make_conditional'):
            return ffunc(self.N.make_conditional(self.y))

        if self.delay:
            raise NotImplementedError('No PulsarLikelihood.conditional with delays so far.')

        # if there's only one woodbury to do (N + T Phi T)
        # as opposed to (N + T Phi T + ... + T Phi T)
        N_Nmat = self.N.N_var if hasattr(self.N, 'N_var') else self.N.N
        if isinstance(N_Nmat, matrix.NoiseMatrix):
            # NOTE: signature differs from the non-simple branches below.
            # make_kernelsolve_simple returns ksolve(params) -> (mu, cf) with cf
            # already the lower cho_factor of Sigma = Pinv + FtNmF, so cond just
            # forwards them. The non-simple branches get raw (FtNmy, FtNmF)
            # components and assemble Sigma + factor inside cond themselves.
            ksolve = self.N.make_kernelsolve_simple(self.y)
            def cond(params):
                mu, cf = ksolve(params)
                return mu, cf
            # ksolve.params already unions N_var, P_var and any parameters the
            # design matrix depends on (e.g. a free chromatic index).
            cond.params = ksolve.params
            return cond
        P_var_inv = getattr(self.N.P_var, 'Phi_inv', None) or self.N.P_var.make_inv()

        ksolve = N_Nmat.make_kernelsolve(self.y, self.N.F)

        if not ksolve.params:
            FtNmy, FtNmF = ksolve(params={})

            def cond(params):
                Pinv, _ = P_var_inv(params)
                Sm = (matrix.jnp.diag(Pinv) if Pinv.ndim == 1 else Pinv) + FtNmF
                cf = matrix.jsp.linalg.cho_factor(Sm, lower=True)
                mu = matrix.jsp.linalg.cho_solve(cf, FtNmy)

                return mu, cf

            cond.params = P_var_inv.params
        else:
            def cond(params):
                FtNmy, FtNmF = ksolve(params)
                Pinv, _ = P_var_inv(params)
                Sm = (matrix.jnp.diag(Pinv) if Pinv.ndim == 1 else Pinv) + FtNmF
                cf = matrix.jsp.linalg.cho_factor(Sm, lower=True)
                mu = matrix.jsp.linalg.cho_solve(cf, FtNmy)

                return mu, cf

            cond.params = sorted(set(ksolve.params + P_var_inv.params))

        return cond

    @functools.cached_property
    def clogL(self):
        if hasattr(self.N, 'make_coefficientproduct'):
            return ffunc(self.N.make_coefficientproduct(self.y))

        if self.delay:
            raise NotImplementedError('No PulsarLikelihood.clogL with delays so far.')
        else:
            return self.N.make_kernelproduct_gpcomponent(self.y)

    @functools.cached_property
    @_logl_outside_trace
    def logL(self):
        return ffunc(self.N.make_kernelproduct(self.y))


    @functools.cached_property
    def sample(self):
        if callable(self.y):
            noiseonly = self.N.make_sample()
            delays = self.delay

            def make_sample(key, params):
                key, noise = noiseonly(key, params)
                return key, noise + sum(delay(params) for delay in delays)
            make_sample.params = sorted(set(noiseonly.params + sum([delay.params for delay in delays], [])))

            return make_sample

        return self.N.make_sample()
    
    @functools.cached_property
    def white_noise_matrix(self):
        """
        Return the diagonal white noise matrix for this pulsar.
        It will be scaled by EFAC and ECORR, but will NOT include EQUAD."""
        def _return_next_layer_or_wn(obj):
            """
            for sorting through the depths of this model
            """
            if isinstance(obj, np.ndarray):
                return obj
            if hasattr(obj, 'N'): 
                return obj.N
            elif hasattr(obj, 'N_var'):
                return obj.N_var
            elif hasattr(obj, 'getN'):
                return obj.getN
        obj = self
        # keep going until we hit a function
        # or an array
        while not isinstance(obj, np.ndarray) and not isinstance(obj, Callable):
            if isinstance(obj, matrix.NoiseMatrixSM_novar) or isinstance(obj, matrix.NoiseMatrixSM_var):
                print("WARNING: Kernel ecorr is included, but the 'white_noise_matrix' property just returns the diagonal, scaled TOA errors")
            obj = _return_next_layer_or_wn(obj)
        return obj

class GlobalLikelihood(summary.SummaryMixin):
    def __init__(self, psls, globalgp=None):
        self.psls = psls
        self.globalgp = signals.CompoundGlobalGP(globalgp) if isinstance(globalgp, list) else globalgp

    # allow replacement of residuals
    def __setattr__(self, name, value):
        if name == 'residuals':
            for psl, y in zip(self.psls, value):
                psl.y = y

            for p in ['os', 'os_rhosigma', 'logL', 'sample_conditional', 'conditional']:
                if p in self.__dict__:
                    delattr(self, p)
        else:
            self.__dict__[name] = value

    @functools.cached_property
    def sample(self):
        if self.globalgp is None:
            sls = [psl.sample for psl in self.psls]
            if len(sls) == 0:
                raise ValueError('No PulsarLikelihoods in GlobalLikelihood: ' +
                    'if you provided them using a generator, it may have been consumed already. ' +
                    'In that case you can use a list.')

            def sampler(key, params):
                ys = []
                for sl in sls:
                    key, y = sl(key, params)
                    ys.append(y)

                return key, ys

            sampler.params = sorted(set.union(*[set(sl.params) for sl in sls]))
        else:
            sls = [psl.sample for psl in self.psls]
            if len(sls) == 0:
                raise ValueError('No PulsarLikelihoods in GlobalLikelihood: ' +
                    'if you provided them using a generator, it may have been consumed already. ' +
                    'In that case you can use a list.')

            Phi_sample = self.globalgp.Phi.make_sample()

            Fs = [matrix.jnparray(F) for F in self.globalgp.Fs]

            i0, slcs = 0, []
            for F in self.globalgp.Fs:
                slcs.append(slice(i0, i0 + F.shape[1]))
                i0 = i0 + F.shape[1]

            def sampler(key, params):
                key, c = Phi_sample(key, params)

                ys = []
                for sl, F, slc in zip(sls, Fs, slcs):
                    key, y = sl(key, params)
                    ys.append(y + matrix.jnp.dot(F, c[slc]))

                # ys = [key, _ := sl(key, params) + jnp.dot(F, c[slc]) for sl, F, slc in zip(sls, Fs, slcs)]
                return key, ys

            sampler.params = sorted(set(sum([sl.params for sl in sls], []) + Phi_sample.params))

        return sampler

    @functools.cached_property
    @_logl_outside_trace
    def logL(self):
        if self.globalgp is None:
            logls = [psl.logL for psl in self.psls]
            if len(logls) == 0:
                raise ValueError('No PulsarLikelihoods in GlobalLikelihood: ' +
                    'if you provided them using a generator, it may have been consumed already. ' +
                    'In that case you can use a list.')

            def loglike(params):
                return sum(logl(params) for logl in logls)

            loglike.params = sorted(set.union(*[set(logl.params) for logl in logls]))
        else:
            if isinstance(self.globalgp.Phi, metamath.NoiseMatrix):
                Ns, self.ys = zip(*[(psl.N, psl.y) for psl in self.psls])
                # A global GP with a dense analytic inverse installs it on its
                # own Phi (Phi.inv) when it is built; nothing is set here.
                self.gsm = metamath.GlobalWoodburyKernel(Ns, self.globalgp.Fs, self.globalgp.Phi)

                loglike = ffunc(self.gsm.make_kernelproduct(self.ys))
            else:
                P_var_inv = self.globalgp.Phi_inv or self.globalgp.Phi.make_inv()
                kterms = [psl.N.make_kernelterms(psl.y, Fmat) for psl, Fmat in zip(self.psls, self.globalgp.Fs)]

                if len(kterms) == 0:
                    raise ValueError('No PulsarLikelihoods in GlobalLikelihood: ' +
                        'if you provided them using a generator, it may have been consumed already. ' +
                        'In that case you can use a list.')

                # npsr = len(self.globalgp.Fs)
                # ngp = self.globalgp.Fs[0].shape[1]

                kmeans = getattr(self.globalgp, 'means', None)

                def loglike(params):
                    terms = [kterm(params) for kterm in kterms]

                    p0 = sum([term[0] for term in terms])
                    FtNmy = matrix.jnp.concatenate([term[1] for term in terms])

                    Pinv, ldP = P_var_inv(params)

                    # for i, term in enumerate(terms):
                    #     Pinv = Pinv.at[i*ngp:(i+1)*ngp,i*ngp:(i+1)*ngp].add(term[2])
                    # cf = matrix.jsp.linalg.cho_factor(Pinv)

                    # this seems a bit slower than the .at/.set scheme in plogL below
                    FtNmF = matrix.jsp.linalg.block_diag(*[term[2] for term in terms])
                    cf = matrix.jsp.linalg.cho_factor(Pinv + FtNmF)

                    logp = p0 + 0.5 * (FtNmy.T @ matrix.jsp.linalg.cho_solve(cf, FtNmy) - ldP - 2.0 * matrix.jnp.sum(matrix.jnp.log(matrix.jnp.diag(cf[0]))))

                    if kmeans is not None:
                        # -0.5 a0t.FtNmF.a0 + 0.5 a0t.FtNmF.Sm.FtNmF.a0 + a0t.FtNmy - a0t.FtNmF.Sm.FtNmy
                        # -0.5 (a0t.FtNmF).a0 + (FtNmy)t.a0 + 0.5 (a0t.FtNmF).Sm.FtNmF.a0 - (FtNmy)t.Sm.FtNmF.a0
                        # -0.5 (a0t.FtNmF).(a0 - Sm.FtNmF.a0) + (FtNmy)t.(a0 - Sm.FtNmF.a0)

                        a0 = kmeans(params)
                        FtNmFa0 = FtNmF @ a0
                        logp = logp - (0.5 * FtNmFa0.T - FtNmy.T) @ (a0 - matrix.jsp.linalg.cho_solve(cf, FtNmFa0))

                    return logp

                params_kterms = list(set.union(*[set(kterm.params) for kterm in kterms]))
                params_kmeans = kmeans.params if kmeans is not None else []
                loglike.params = sorted(set(params_kterms + params_kmeans + P_var_inv.params))

        return loglike

    # MPI parallel likelihood
    @functools.cached_property
    def plogL(self):
        import mpi4py
        import mpi4jax

        mpicomm = mpi4py.MPI.COMM_WORLD
        jaxcomm = mpicomm.Clone()

        size = mpicomm.Get_size()
        rank = mpicomm.Get_rank()

        if self.globalgp is None:
            logls = [psl.logL for psl in self.psls]

            def loglike(params):
                slogl = sum(logl(params) for logl in logls)
                slogl, tk = mpi4jax.allreduce(slogl, mpi4py.MPI.SUM, comm=jaxcomm)
                return slogl

            local_list = sorted(set.union(*[set(logl.params) for logl in logls]))
            loglike.params = sorted(set([p for l in mpicomm.allgather(local_list) for p in l]))
        else:
            # handle the case where there are more matrices in self.globalgp than likelihoods
            Fmats = {name: Fmat for name, Fmat in zip(self.globalgp.name, self.globalgp.Fs)}
            kterms = [psl.N.make_kernelterms(psl.y, Fmats[psl.name]) for psl in self.psls]

            if rank == 0:
                npsr = len(self.globalgp.Fs)
                ngp = self.globalgp.Fs[0].shape[1]

                P_var_inv = self.globalgp.Phi_inv or self.globalgp.Phi.make_inv()

                def loglike(params):
                    b0 = matrix.jnp.zeros((size,), dtype=matrix.jnp.float64)
                    b1 = matrix.jnp.zeros((npsr, ngp), dtype=matrix.jnp.float64)
                    b2 = matrix.jnp.zeros((npsr, ngp, ngp), dtype=matrix.jnp.float64)

                    t0, t1, t2 = zip(*[kterm(params) for kterm in kterms])

                    b0 = b0.at[0].set(sum(t0))
                    b1 = b1.at[0::size,:].set(matrix.jnp.array(t1))
                    b2 = b2.at[0::size,:,:].set(matrix.jnp.array(t2))

                    for i in range(1, size):
                        b, tk = mpi4jax.recv(b0[i], source=i, tag=0, comm=jaxcomm)
                        b0 = b0.at[i].set(b)
                        b, tk = mpi4jax.recv(b1[i::size,:], source=i, tag=1, token=tk, comm=jaxcomm)
                        b1 = b1.at[i::size,:].set(b)
                        b, tk = mpi4jax.recv(b2[i::size,:,:], source=i, tag=2, token=tk, comm=jaxcomm)
                        b2 = b2.at[i::size,:,:].set(b)

                    p0 = matrix.jnp.sum(b0)
                    FtNmy = b1.flatten()

                    Pinv, ldP = P_var_inv(params)
                    cf = matrix.jsp.linalg.cho_factor(Pinv + matrix.jsp.linalg.block_diag(*b2))

                    ret = p0 + 0.5 * (FtNmy.T @ matrix.jsp.linalg.cho_solve(cf, FtNmy) - ldP - 2.0 * matrix.jnp.sum(matrix.jnp.log(matrix.jnp.diag(cf[0]))))
                    ret, tk = mpi4jax.bcast(ret, root=0, comm=jaxcomm)

                    return ret

                local_list = P_var_inv.params + sorted(set.union(*[set(kterm.params) for kterm in kterms]))
            else:
                def loglike(params):
                    t0, t1, t2 = zip(*[kterm(params) for kterm in kterms])

                    tk = mpi4jax.send(sum(t0), dest=0, tag=0, comm=jaxcomm)
                    tk = mpi4jax.send(matrix.jnp.array(t1), dest=0, tag=1, token=tk, comm=jaxcomm)
                    tk = mpi4jax.send(matrix.jnp.array(t2), dest=0, tag=2, token=tk, comm=jaxcomm)

                    ret, tk = mpi4jax.bcast(1.0, root=0, comm=jaxcomm)

                    return ret

                local_list = sorted(set.union(*[set(kterm.params) for kterm in kterms]))

            loglike.params = sorted(set([p for l in mpicomm.allgather(local_list) for p in l]))

        return loglike

    @functools.cached_property
    def sample_conditional(self):
        cond = self.conditional
        index = self.globalgp.index

        def sample_cond(key, params):
            mu, cf = cond(params)

            # conditional normal draws are obtained as `mu + y` after solving `cf.T y = x` for a normal deviate `x`
            key, subkey = matrix.jnpsplit(key)
            c = mu + matrix.jsp.linalg.solve_triangular(cf[0].T, matrix.jnpnormal(subkey, mu.shape), lower=False)

            return key, {par: c[sli] for par, sli in index.items()}

        sample_cond.params = cond.params

        return sample_cond

    @functools.cached_property
    def conditional(self):
        if self.globalgp is None:
            raise ValueError("Nothing to predict in GlobalLikelihood without a globalgp!")
        else:
            P_var_inv = self.globalgp.Phi_inv or self.globalgp.Phi.make_inv()
            ndim = 1 if isinstance(self.globalgp.Phi, matrix.NoiseMatrix1D_var) else 2

            ksolves = [psl.N.make_kernelsolve(psl.y, Fmat) for psl, Fmat in zip(self.psls, self.globalgp.Fs)]

            if len(ksolves) == 0:
                raise ValueError('No PulsarLikelihoods in GlobalLikelihood: ' +
                    'if you provided them using a generator, it may have been consumed already. ' +
                    'In that case you can use a list.')

            if not any(ksolve.params for ksolve in ksolves):
                solves = [ksolve({}) for ksolve in ksolves]
                FtNmy = matrix.jnp.concatenate([solve[0] for solve in solves])

                # FtNmF = matrix.jsp.linalg.block_diag(*[solve[1] for solve in solves])
                FtNmFs = [solve[1] for solve in solves]
                ngp = FtNmFs[0].shape[0]

                def cond(params):
                    Pinv, _ = P_var_inv(params)

                    Sm = matrix.jnp.diag(Pinv) if Pinv.ndim == 1 else Pinv
                    for i, FtNmF in enumerate(FtNmFs):
                        Sm = Sm.at[i*ngp:(i+1)*ngp, i*ngp:(i+1)*ngp].add(FtNmF)

                    cf = matrix.jsp.linalg.cho_factor(Sm, lower=True)
                    mu = matrix.jsp.linalg.cho_solve(cf, FtNmy)

                    return mu, cf

                cond.params = P_var_inv.params
            else:
                def cond(params):
                    # each solve is a tuple TtSy, TtST
                    solves = [ksolve(params) for ksolve in ksolves]

                    FtNmy = matrix.jnp.concatenate([solve[0] for solve in solves])

                    Pinv, _ = P_var_inv(params)

                    # phiinv = (matrix.jnp.diag(Pinv) if Pinv.ndim == 1 else Pinv)
                    # tnt = matrix.jsp.linalg.block_diag(*[solve[1] for solve in solves])
                    # Sm = phiinv + tnt
                    Sm = (matrix.jnp.diag(Pinv) if ndim == 1 else Pinv) + matrix.jsp.linalg.block_diag(*[solve[1] for solve in solves])

                    # the variance of the normal is S = Sm^-1; but if we want normal deviates y
                    # with that variance, we can use the Cholesky decomposition
                    # S = L L^T => Sm = L^-T L^-1, and then solve L^-T y = x for randn x
                    # where cf = L^-1. See enterprise/signals/utils.py:ConditionalGP

                    # to get the actual covariance, one would use cho_solve(cf, identity matrix)

                    cf = matrix.jsp.linalg.cho_factor(Sm, lower=True)
                    mu = matrix.jsp.linalg.cho_solve(cf, FtNmy)

                    return mu, cf
                    # return mu, cf, phiinv, tnt

                cond.params = sorted(set(sum([ksolve.params for ksolve in ksolves], []) + P_var_inv.params))

        return cond


class ArrayLikelihood(summary.SummaryMixin):
    def __init__(self, psls, *, commongp=None, globalgp=None, transform=None,
                 decenter=False, extsignals=None):
        # clogL/logL without a commongp are plain sums over the pulsar
        # likelihoods, so these arguments would be stored and then ignored.
        if commongp is None and (transform is not None or extsignals is not None):
            raise ValueError(
                "ArrayLikelihood: extsignals/transform requires a commongp")
        for es in extsignals or []:
            if len(es.Fs) != len(psls):
                raise ValueError(
                    f"ArrayLikelihood: ExtSignal {es.name!r} has {len(es.Fs)} bases "
                    f"for {len(psls)} pulsars")
        self.psls = psls
        self.commongp = commongp
        self.globalgp = signals.CompoundGlobalGP(globalgp) if isinstance(globalgp, list) else globalgp
        self.transform = transform
        self.decenter = decenter
        # extsignals: deterministic signals on their OWN basis (matrix.ExtSignal),
        # for signals needing higher frequencies than the GP bases reach (e.g. a
        # CW); see discovery.deterministic.makecw_extsignal. For same-basis
        # deterministic Fourier signals, use makecommongp_fourier(..., means=...)
        # instead. logL and conditional subtract F @ coeffs(params) from the
        # residuals before the Woodbury; clogL folds the same signal in as
        # cross-terms.
        self.extsignals = extsignals

    @functools.cached_property
    def conditional(self):
        # eventually move to constructor
        if self.commongp is None or self.globalgp is not None:
            raise ValueError("ArrayLikelihood.conditional currently only works with commongp.")

        if not hasattr(self, 'vsm'):
            commongp = matrix.VectorCompoundGP(self.commongp)
            Ns, self.ys = zip(*[(psl.N, psl.y) for psl in self.psls])
            self.vsm = matrix.VectorWoodburyKernel_varP(Ns, commongp.F, commongp.Phi)
            self.vsm.index = getattr(commongp, 'index', None)
            self.vsm.means = getattr(commongp, 'means', None)

        # Always from psl.y, not self.ys: logL may have run first and the two
        # cached properties must not subtract the signal twice.
        raw_ys = tuple(psl.y for psl in self.psls)
        ys = utils.residuals_minus_extsignals(raw_ys, self.extsignals)
        if hasattr(self.vsm, 'make_conditional'):
            return ffunc(self.vsm.make_conditional(ys))
        else:
            raise NotImplementedError('No ArrayLikelihood.conditional with this setup so far.')

    @functools.cached_property
    def sample_conditional(self):
        cond = self.conditional
        index = self.vsm.index

        def sample_cond(key, params):
            mu, cf = cond(params)

            key, subkey = matrix.jnpsplit(key)
            c = mu + matrix.jsp.linalg.solve_triangular(jax.numpy.transpose(cf[0], axes=(0,2,1)),
                                                        matrix.jnpnormal(subkey, mu.shape), lower=False)

            # TODO: handling of indices is not consistent with GlobalLikelihood, returning only pulsars here
            return key, {psl.name: ci for psl, ci in zip(self.psls, c)}

        sample_cond.params = cond.params

        return sample_cond

    @functools.cached_property
    def clogL(self):
        if self.commongp is None and self.globalgp is None:
            def loglike(params):
                return sum(psl.clogL(params) for psl in self.psls)
            loglike.params = sorted(set.union(*[set(psl.clogL.params) for psl in self.psls]))

            return loglike
        elif self.commongp is None:
            raise NotImplementedError("ArrayLikelihood does not support a globalgp without a commongp")
        elif self.globalgp is None:
            commongp = matrix.VectorCompoundGP(self.commongp)
        else:
            cgp = self.commongp if isinstance(self.commongp, list) else [self.commongp]
            commongp = matrix.VectorCompoundGP(cgp + [self.globalgp])

        Ns, self.ys = zip(*[(psl.N, psl.y) for psl in self.psls])

        # Both this line and the decentering code below assume N and F are constants.
        self.vsm = matrix.VectorWoodburyKernel_varP(Ns, commongp.F, commongp.Phi)

        if self.decenter:
            # build a decentering reparam closure. Precomputes per-pulsar
            # NmF / FtNmF / NmFty at trace time (constant N assumption).
            #
            # Bridge between matrix.py kernels (have .solve_2d) and metamath
            # kernels (have .make_solve as a graph). Same for Fs — under the
            # monkeypatch, mh.CompoundGP.F can produce metamath graphs which
            # we materialize once at trace time.
            def _solve_2d(N, F):
                if hasattr(N, 'solve_2d'):
                    return N.solve_2d(F)
                f = metamatrix.func(N.make_solve)
                return f(F, params={})

            def _eval_F(F):
                if isinstance(F, dict):
                    return matrix.jnp.asarray(metamatrix.func(F)(params={}))
                return matrix.jnp.asarray(F)

            vsm_Fs = [_eval_F(F) for F in self.vsm.Fs]
            NmFs, ldNs = zip(*[_solve_2d(N, F) for N, F in zip(self.vsm.Ns, vsm_Fs)])
            FtNmFs = [F.T @ NmF for F, NmF in zip(vsm_Fs, NmFs)]
            NmFtys = [NmF.T @ y for NmF, y in zip(NmFs, self.ys)]
            FtNmF, NmFty = matrix.jnparray(FtNmFs), matrix.jnparray(NmFtys)

            def decenter_transform(params, c):
                cgp_list = (self.commongp if isinstance(self.commongp, list)
                            else [self.commongp])
                phis_invs_commongp = [gp.Phi.getN(params)**-1 for gp in cgp_list]
                if self.globalgp is not None:
                    # decenter using CURN: just the diagonal of the globalgp Phi
                    phis_invs_globalgp = (matrix.jnp.diag(
                        self.globalgp.Phi.getN(params)**-1
                    ).reshape((len(self.psls), -1)))
                    phis_invs = matrix.jnp.concatenate(
                        [*phis_invs_commongp, phis_invs_globalgp], axis=1)
                else:
                    phis_invs = matrix.jnp.concatenate([*phis_invs_commongp], axis=1)
                i1, i2 = matrix.jnp.diag_indices(phis_invs.shape[1], ndim=2)

                cf = matrix.matrix_factor(FtNmF.at[:, i1, i2].add(phis_invs), lower=True)
                am = matrix.jsp.linalg.solve_triangular(
                    cf[0], c, trans=1, lower=cf[1])
                mus = matrix.matrix_solve(cf, NmFty)
                # Jacobian of f^-1 wrt xi: |L|; cf[0] is L^-1.
                ldL = -matrix.jnp.logdet(cf[0][:, i1, i2])

                return am + mus, ldL
            decenter_transform.params = []

        if hasattr(commongp, 'prior'):
            self.vsm.prior = commongp.prior
        if hasattr(commongp, 'index'):
            self.vsm.index = commongp.index
        # propagate commongp.means so the GP prior is centered on a0 when set
        self.vsm.means = getattr(commongp, 'means', None)

        # reparam stage: bijections on the GP coefficients; Jacobians compose.
        reparams = []
        if self.decenter:
            reparams.append(decenter_transform)
        if self.transform is not None:
            reparams.extend(self.transform if isinstance(self.transform, (list, tuple))
                            else [self.transform])

        loglike = self.vsm.make_kernelproduct_gpcomponent(
            self.ys, transform=reparams, extsignals=self.extsignals)

        # metamath.VectorWoodburyKernel returns a graph; matrix.py still
        # returns a callable. ffunc converts a graph to a `(params) -> ...`
        # callable at the outer boundary; for an already-callable result it's
        # a no-op.
        return ffunc(loglike)

    @functools.cached_property
    @_logl_outside_trace
    def logL(self):
        if self.commongp is None:
            if self.globalgp is None:
                logls = [psl.logL for psl in self.psls]

                def loglike(params):
                    return sum(logl(params) for logl in logls)
                loglike.params = sorted(set.union(*[set(logl.params) for logl in logls]))
                loglike.graphs = [logl.graph for logl in logls if hasattr(logl, 'graph')]

                return loglike
            else:
                raise NotImplementedError("Currently ArrayLikelihood does not support a globalgp without a commongp")

        commongp = matrix.VectorCompoundGP(self.commongp)

        Ns, self.ys = zip(*[(psl.N, psl.y) for psl in self.psls])
        ys = utils.residuals_minus_extsignals(self.ys, self.extsignals)
        self.vsm = matrix.VectorWoodburyKernel_varP(Ns, commongp.F, commongp.Phi)
        self.vsm.index = getattr(commongp, 'index', None)
        self.vsm.means = getattr(commongp, 'means', None)

        if self.globalgp is None:
            loglike = ffunc(self.vsm.make_kernelproduct(ys))
        else:
            if isinstance(self.globalgp.Phi, metamath.NoiseMatrix):
                Ns, self.ys = zip(*[(psl.N, psl.y) for psl in self.psls])
                ys = utils.residuals_minus_extsignals(self.ys, self.extsignals)
                self.gsm = metamath.GlobalWoodburyKernel(self.vsm, self.globalgp.Fs, self.globalgp.Phi)

                loglike = ffunc(self.gsm.make_kernelproduct(ys))
            else:
                P_var_inv = self.globalgp.Phi_inv or self.globalgp.Phi.make_inv()
                kterms = self.vsm.make_kernelterms(ys, self.globalgp.Fs)

                npsr = len(self.globalgp.Fs)
                ngp = self.globalgp.Fs[0].shape[1]

                kmeans = getattr(self.globalgp, 'means', None)

                def loglike(params):
                    terms = kterms(params)

                    p0 = matrix.jnp.sum(terms[0])
                    FtNmy = terms[1].reshape(npsr * ngp)

                    Pinv, ldP = P_var_inv(params)

                    # alternatives to block_diag (with similar runtimes on CPU, slower on GPU)
                    # for i in range(npsr):
                    #    Pinv = Pinv.at[i*ngp:(i+1)*ngp,i*ngp:(i+1)*ngp].add(terms[2][i,:,:])
                    #    cf = matrix.jsp.linalg.cho_factor(Pinv)
                    #
                    #    Pinv = jax.lax.fori_loop(0, npsr,
                    #               lambda i, Pinv: jax.lax.dynamic_update_slice(Pinv,
                    #                   jax.lax.dynamic_slice(Pinv, (i*ngp,i*ngp), (ngp,ngp)) +
                    #                   jax.lax.squeeze(jax.lax.dynamic_slice(terms[2], (i,0,0), (1,ngp,ngp)), [0]),
                    #                   (i*ngp,i*ngp)),
                    #               Pinv)
                    #    cf = matrix.jsp.linalg.cho_factor(Pinv)

                    FtNmF = matrix.jsp.linalg.block_diag(*terms[2])
                    cf = matrix.matrix_factor(Pinv + FtNmF)

                    logp = p0 + 0.5 * (FtNmy.T @ matrix.matrix_solve(cf, FtNmy) - ldP - matrix.matrix_norm * matrix.jnp.sum(matrix.jnp.log(matrix.jnp.diag(cf[0]))))

                    if kmeans is not None:
                        a0 = kmeans(params)
                        FtNmFa0 = FtNmF @ a0
                        logp = logp - (0.5 * FtNmFa0.T - FtNmy.T) @ (a0 - matrix.jsp.linalg.cho_solve(cf, FtNmFa0))

                    return logp

                params_kmeans = kmeans.params if kmeans is not None else []
                loglike.params = sorted(set(kterms.params + params_kmeans + P_var_inv.params))

        return loglike

    def cglogL(self, cgmaxiter=100, make_logdet='CG-MDL', detmatvecs=5, detsamples=200, clip=None):
        commongp = matrix.VectorCompoundGP(self.commongp)

        Ns, self.ys = zip(*[(psl.N, psl.y) for psl in self.psls])
        self.vsm = matrix.VectorWoodburyKernel_varP(Ns, commongp.F, commongp.Phi)
        self.vsm.index = getattr(commongp, 'index', None)

        if self.globalgp is None:
            loglike = self.vsm.make_kernelproduct(self.ys)
        else:
            factors = self.globalgp.factors
            kterms = self.vsm.make_kernelterms(self.ys, self.globalgp.Fs)

            npsr = len(self.globalgp.Fs)
            ngp = self.globalgp.Fs[0].shape[1]

            logdet_estimator = matrix.make_logdet_estimator(npsr * ngp, detmatvecs, detsamples, clip)
            rndkey = jax.random.PRNGKey(1)

            def loglike(params):
                terms = kterms(params)

                p0, FtNmy, FtNmF = matrix.jnp.sum(terms[0]), terms[1], terms[2]

                # get Cholesky factors of orf and phi matrices
                orfcf, phicf = factors(params)

                # compute log Phi (not needed for Gseries)
                ldP = (npsr * 2.0 * matrix.jnp.sum(matrix.jnp.log(matrix.jnp.diag(phicf[0]))) +
                       ngp  * 2.0 * matrix.jnp.sum(matrix.jnp.log(matrix.jnp.diag(orfcf[0]))))

                # reconstruct the inverse matrices
                orfinv = matrix.jsp.linalg.cho_solve(orfcf, matrix.jnp.eye(npsr))
                phiinv = matrix.jsp.linalg.cho_solve(phicf, matrix.jnp.eye(ngp))

                # define a preconditioner solve M^-1 y with block-diag M_i = FtNmF_i + orfinv[i,i] phi
                precf = matrix.jsp.linalg.cho_factor(FtNmF + matrix.jnp.diag(orfinv)[:, None, None] * phiinv[None, :, :])
                def precond(FtNmy):
                    return matrix.jsp.linalg.cho_solve(precf, FtNmy)

                # define the application of Gamma^-1 x phi^-1 + FtNmF to a "vector" FtNmy (npsr, ngp)
                def matvec(FtNmy):
                    return (matrix.jsp.linalg.cho_solve(orfcf, matrix.jsp.linalg.cho_solve(phicf, FtNmy.T).T) +
                            matrix.jnp.squeeze(FtNmF @ FtNmy[..., None])) # matrix.jnp.einsum('kij,kj->ki', FtNmF, FtNmy))

                sol = matrix.cgsolve(matvec, FtNmy, M=precond, maxiter=cgmaxiter)

                jnp, jspa = matrix.jnp, matrix.jsp.linalg

                if make_logdet == 'G-series':
                    # expand in G
                    # log |Phi| = m log |Gamma^-1| + n log |phi^-1| + sum_i Gamma_ii Tr (phi G_i)
                    #                                                 - 1/2 sum_i Gamma_ii^2 Tr (phi G_i)^2
                    #                                                 + 1/3 sum_i Gamma_ii^3 Tr (phi G_i)^3
                    # furthermore the first term cancels with ldP, so ldP not needed

                    phiG = phicf[0].T @ (phicf[0] @ FtNmF)
                    orfdiag = matrix.jnp.diag(orfcf[0].T @ orfcf[0])
                    logdet = (orfdiag @ matrix.jnp.trace(phiG, axis1=1, axis2=2)
                            -0.5 * orfdiag**2 @ jax.numpy.trace(phiG @ phiG, axis1=1, axis2=2)
                            +(1/3.0) * orfdiag**3 @ jax.numpy.trace(phiG @ phiG @ phiG, axis1=1, axis2=2))

                    return p0 + 0.5 * (matrix.jnp.sum(FtNmy * sol) - logdet)
                elif make_logdet == 'D-series':
                    # let Phi = D + B with D diagonal
                    # then log |D + B| = log |D| - 1/2 Tr((D^-1 B)^2) + 1/3 Tr((D^-1 B)^3) - ...
                    # (first order Tr(D^-1 B) vanishes)

                    cfD = jspa.cho_factor(jnp.diag(orfinv)[:,None,None] * phiinv[None,:,:] + FtNmF)
                    i1, i2 = jnp.diag_indices(ngp, ndim=2)
                    logD = 2.0 * jnp.sum(jnp.log(jnp.abs(cfD[0][:, i1, i2])))

                    E = jax.vmap(lambda c, m: jspa.cho_solve((c, False), m), in_axes=(0, None))(cfD[0], phiinv)

                    traces = jnp.einsum('nij,mji->nm', E, E)
                    gamma_prod = orfinv * orfinv.T
                    off_diag_mask = ~jnp.eye(npsr, dtype=bool)

                    traces3 = jnp.einsum('aij,bjk,ckl->abc', E, E, E)
                    gamma_prod3 = jnp.einsum('ij,jk,ki->ijk', orfinv, orfinv, orfinv)
                    i_idx, j_idx, k_idx = jnp.meshgrid(jnp.arange(npsr), jnp.arange(npsr), jnp.arange(npsr), indexing="ij")
                    off_diag_mask3 = (i_idx != j_idx) & (j_idx != k_idx) & (k_idx != i_idx)

                    logdet = logD - 0.5 * jnp.sum(gamma_prod * traces * off_diag_mask) + (1/3.0) * jnp.sum(gamma_prod3 * traces3 * off_diag_mask3)

                    return p0 + 0.5 * (matrix.jnp.sum(FtNmy * sol) - ldP - logdet)
                elif make_logdet == 'CG-MDL':
                    # Lanczos-Hutchinson for log |K + F Phi F^T| = log |K| + log |I + F^T K^{-1} F Phi|

                    def detmatvec(y):
                        Y = y.reshape((npsr, ngp))
                        AY = jnp.einsum('akl,al->ak',
                                        FtNmF, jnp.einsum('ab,bc,cl->al',
                                                          orfcf[0].T, orfcf[0], jnp.einsum('li,ij,aj->al',
                                                                                           phicf[0].T, phicf[0], Y))) + Y
                        return AY.reshape(npsr * ngp)

                    logdet = logdet_estimator(detmatvec, rndkey)

                    return p0 + 0.5 * (matrix.jnp.sum(FtNmy * sol) - logdet)
                elif make_logdet == 'CG-Woodbury':
                    # Lanczos-Hutchinson for Sigma with preconditioner

                    i1, i2 = matrix.jnp.diag_indices(precf[0].shape[1], ndim=2)
                    logpre = 2.0 * matrix.jnp.sum(matrix.jnp.log(matrix.jnp.abs(precf[0][:, i1, i2])))

                    def prematvec(y):
                        Y = y.reshape((npsr, ngp))
                        AY = jspa.cho_solve(precf, matvec(Y))
                        return AY.reshape(npsr * ngp)

                    logdet = logdet_estimator(prematvec, rndkey) + logpre

                    return p0 + 0.5 * (matrix.jnp.sum(FtNmy * sol) - ldP - logdet)
                else:
                    raise ValueError("Unknown logdet method: {}".format(make_logdet))

            loglike.params = sorted(set(kterms.params + factors.params))

        return loglike
