.. Discovery documentation master file

Welcome to Discovery's documentation!
======================================

Discovery is a next-generation PTA data analysis package built on JAX.

.. toctree::
   :maxdepth: 1
   :caption: User Guide

   installation
   quickstart
   guide/overview
   guide/model_summary

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   tutorials/basic_likelihood
   tutorials/curn_example
   tutorials/params_example
   tutorials/optimal_statistic
   tutorials/simulations
   tutorials/cookbook_models
   tutorials/cw_extsignal_example

.. toctree::
   :maxdepth: 1
   :caption: Component Reference

   components/noise_signals
   components/chromatic_noise
   components/priors_spectra
   components/orf
   components/delays

.. toctree::
   :maxdepth: 1
   :caption: Other Useful Information

   guide/data_model
   guide/pulsar_data

.. toctree::
   :maxdepth: 1
   :caption: Advanced Topics

   advanced/conditional_sampling
   advanced/single_precision

.. toctree::
   :maxdepth: 1
   :caption: Development

   Build the documentation <README>
   developer
   metamatrix
   metamatrix_dev
   design/README
   design/metamatrix/architecture
   design/metamatrix/deletion_checklist
   design/metamatrix/parity_coverage
   design/single_precision/README
   design/single_precision/future
   design/single_precision/research_refdelta
   design/single_precision/research_nested
   design/single_precision/adr/0001-reference-is-a-frozen-covariance
   design/single_precision/adr/0002-respect-fused-nesting-no-flattening
   design/single_precision/adr/0003-reference-delta-is-opt-in
   design/single_precision/adr/0004-timing-model-projection

.. toctree::
   :maxdepth: 1
   :caption: API Reference

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Examples

   examples

Overview
========

Discovery provides advanced tools for pulsar timing array analysis, including:

- JAX-based likelihood computations for efficient gradient-based inference
- Flexible signal modeling with support for stochastic and deterministic signals
- Solar wind and chromatic delay models
- Integration with modern sampling frameworks
- GPU acceleration support

Getting Started
===============

Start with :doc:`installation`, then run your first likelihood on the bundled
pulsar data in the :doc:`quickstart`. The :doc:`tutorials/basic_likelihood`
tutorial extends that model to multiple pulsars.

For function signatures and options, see the :doc:`api/index`.

Quick Links
===========

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
