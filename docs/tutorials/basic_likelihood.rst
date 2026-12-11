Basic Likelihood
================

This tutorial develops the model from :doc:`/quickstart` and extends it to
multiple pulsars. Run the code from the repository root so the example
``data/`` paths resolve.

Single Pulsar Likelihood
-------------------------

Loading Data
~~~~~~~~~~~~

First, load a pulsar dataset:

.. code-block:: python

   import discovery as ds

   psr = ds.Pulsar.read_feather('data/v1p1_de440_pint_bipm2019-B1855+09.feather')

Building the Likelihood
~~~~~~~~~~~~~~~~~~~~~~~~

A basic likelihood combines residuals, noise, and signal components:

.. code-block:: python

   signals = [
       psr.residuals,
       ds.makenoise_measurement(psr, psr.noisedict),
       ds.makegp_ecorr(psr, psr.noisedict),
       ds.makegp_timing(psr, svd=True),
       ds.makegp_fourier(psr, ds.powerlaw, components=30, name='rednoise'),
   ]

   psl = ds.PulsarLikelihood(signals)
   logl = psl.logL

The resulting ``logl`` is a JAX-ready function that takes a parameter dictionary.

Understanding Parameters
~~~~~~~~~~~~~~~~~~~~~~~~

The likelihood automatically names parameters based on pulsar name and component:

.. code-block:: python

   print(psl.logL.params)
   # ['B1855+09_rednoise_gamma', 'B1855+09_rednoise_log10_A']

We pass ``psr.noisedict`` to the measurement-noise and ECORR constructors,
so they use the stored values and do not add free parameters for this pulsar.
We do not pass it to the Fourier GP constructor, so the red-noise amplitude
and spectral index remain free.

Evaluating the Likelihood
~~~~~~~~~~~~~~~~~~~~~~~~~~

Create a parameter dictionary and evaluate:

.. code-block:: python

   import jax

   params = {
       'B1855+09_rednoise_log10_A': -14.0,
       'B1855+09_rednoise_gamma': 4.33
   }

   # JIT-compile for performance
   logl_jit = jax.jit(logl)
   logL_value = logl_jit(params)

Computing Gradients
~~~~~~~~~~~~~~~~~~~

JAX provides automatic differentiation:

.. code-block:: python

   # Gradient function
   grad_logl = jax.jit(jax.grad(logl))

   # Evaluate gradient
   grads = grad_logl(params)
   # {'B1855+09_rednoise_log10_A': ..., 'B1855+09_rednoise_gamma': ...}

Multi-Pulsar Analysis
---------------------

Both ``ArrayLikelihood`` and ``GlobalLikelihood`` can model a spatially
correlated gravitational-wave (GW) background. Choose based on how you want
to build the pulsar models:

- Use ``ArrayLikelihood`` to batch a GP across pulsars that use the same
  basis size and prior form for that component. The GP parameters can still
  differ by pulsar.
- Use ``GlobalLikelihood`` to assemble individually specified
  ``PulsarLikelihood`` models, for example when only one pulsar needs an
  extra noise component. The models can be combined with or without a
  correlated process.

Loading Multiple Pulsars
~~~~~~~~~~~~~~~~~~~~~~~~

Load five pulsars and define the measurement-noise, ECORR, and timing-model
components used by both examples. ``Tspan`` sets the common Fourier frequency
spacing.

.. code-block:: python

   import glob

   paths = sorted(glob.glob('data/v1p1_de440_pint_bipm2019-*.feather'))
   psrs = [ds.Pulsar.read_feather(path) for path in paths[:5]]
   Tspan = ds.getspan(psrs)

   def base_signals(psr):
       return [
           psr.residuals,
           ds.makenoise_measurement(psr, psr.noisedict),
           ds.makegp_ecorr(psr, psr.noisedict),
           ds.makegp_timing(psr, svd=True),
       ]

ArrayLikelihood: Vectorized Red Noise
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a common uncorrelated red-noise (CURN) model, use ``commongp`` to batch
intrinsic red noise and a common-spectrum process. Each pulsar has its own
intrinsic red-noise parameters. The ``crn_log10_A`` and ``crn_gamma`` parameters
are shared, but the common process does not correlate different pulsars.

.. code-block:: python

   array_psls = [ds.PulsarLikelihood(base_signals(psr)) for psr in psrs]

   curn = ds.ArrayLikelihood(
       array_psls,
       commongp=ds.makecommongp_fourier(
           psrs, ds.makepowerlaw_crn(14), 30, T=Tspan,
           common=['crn_log10_A', 'crn_gamma'], name='rednoise',
       ),
   )

To model a GW background instead of CURN, batch only the intrinsic red noise
in ``commongp`` and add a separate ``globalgp`` with Hellings–Downs correlations:

.. code-block:: python

   gw_background = ds.makegp_fourier_global(
       psrs, ds.powerlaw, ds.hd_orf, 14, T=Tspan, name='gw',
   )
   hd = ds.ArrayLikelihood(
       array_psls,
       commongp=ds.makecommongp_fourier(
           psrs, ds.powerlaw, 30, T=Tspan, name='rednoise',
       ),
       globalgp=gw_background,
   )

GlobalLikelihood: An Extra Noise Component for One Pulsar
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Build each pulsar's intrinsic red noise into its own likelihood. To illustrate
how the models can differ, add a dispersion-measure (DM) GP only for B1855+09.
The same GW background still correlates all five pulsars.

.. code-block:: python

   individual_psls = []
   for psr in psrs:
       signals = base_signals(psr)
       signals.append(ds.makegp_fourier(
           psr, ds.powerlaw, 30, T=Tspan, name='rednoise',
       ))
       if psr.name == 'B1855+09':
           signals.append(ds.makegp_fourier(
               psr, ds.powerlaw, 14, T=Tspan,
               fourierbasis=ds.fourierbasis_dm, name='dm_gp',
           ))
       individual_psls.append(ds.PulsarLikelihood(signals))

   gbl = ds.GlobalLikelihood(individual_psls, globalgp=gw_background)

   print(sorted(set(gbl.logL.params) - set(hd.logL.params)))
   # ['B1855+09_dm_gp_gamma', 'B1855+09_dm_gp_log10_A']

Adding Priors and Evaluating the Models
---------------------------------------

Both likelihoods expose free parameters through ``logL.params``. The example
below overrides the default range for the GW log-amplitude; omit
``priordict`` to use Discovery's defaults.

.. code-block:: python

   priordict = {'gw_(.*_)?log10_A': [-17, -12]}

   for label, model in [('ArrayLikelihood', hd), ('GlobalLikelihood', gbl)]:
       logl = jax.jit(model.logL)
       logp = jax.jit(ds.makelogprior_uniform(model.logL.params, priordict))
       params = ds.sample_uniform(model.logL.params, priordict)
       value = logl(params)
       print(f'{label} log-likelihood: {value}')
       print(f'{label} log-posterior: {value + logp(params)}')

The prior helper uses the first matching regular expression for each parameter.
Override a built-in range by reusing its pattern from ``ds.priordict_standard``.
The resulting function returns zero inside the bounds and negative infinity
outside, up to a constant normalization.

Next Steps
----------

- :doc:`simulations` - Generating synthetic data
- :doc:`optimal_statistic` - Optimal statistic analysis
- :doc:`/components/noise_signals` - Available signal components
- :doc:`curn_example` - A worked common uncorrelated red-noise analysis
- :doc:`/api/likelihood` - Likelihood API reference
