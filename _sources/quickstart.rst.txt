Quick Start
===========

Build and evaluate a timing likelihood for one pulsar using the example data
that ships with the repository. Follow :doc:`installation` first, then run the
code below from the repository root so the relative ``data/`` path resolves.

Evaluate a Single-Pulsar Likelihood
-----------------------------------

.. code-block:: python

   import discovery as ds
   import jax

   psr = ds.Pulsar.read_feather(
       "data/v1p1_de440_pint_bipm2019-B1855+09.feather"
   )
   model = ds.PulsarLikelihood([
       psr.residuals,
       ds.makenoise_measurement(psr, psr.noisedict),
       ds.makegp_ecorr(psr, psr.noisedict),
       ds.makegp_timing(psr, svd=True),
       ds.makegp_fourier(psr, ds.powerlaw, components=30, name="rednoise"),
   ])

   print("Free parameters:", model.logL.params)
   params = {
       "B1855+09_rednoise_log10_A": -14.0,
       "B1855+09_rednoise_gamma": 4.33,
   }
   logl = jax.jit(model.logL)
   print("Log-likelihood:", float(logl(params)))

The model uses the stored white-noise values for this pulsar and marginalizes
over the timing-model and red-noise coefficients. The two free parameters are
the base-10 log amplitude and spectral index of the red-noise power law. The
first call to ``logl`` compiles the likelihood; later calls with the same
argument structure, shapes, and dtypes can reuse the compiled code.

Next Steps
----------

- :doc:`tutorials/basic_likelihood` adds gradients, priors, and multiple pulsars.
- :doc:`guide/model_summary` shows how to inspect a model's components.
- :doc:`examples` links to more example notebooks.
