Optimal Statistic API
=====================

.. currentmodule:: discovery.optimal

Use :class:`OS` to combine pairwise pulsar correlations into an estimate of
squared gravitational-wave amplitude for a chosen spatial template. For a
worked example, see :doc:`/tutorials/optimal_statistic`.

.. autoclass:: OS

   ``gbl`` is a :class:`~discovery.likelihood.GlobalLikelihood` containing at
   least two pulsars. Each pulsar likelihood must have a GP named ``gw`` with
   a shared log-amplitude parameter such as ``gw_log10_A``. Use the same GW
   spectrum and Fourier grid for each pulsar: the statistic uses the GW
   coefficient covariance from the first pulsar. The ``globalgp`` attached to
   ``gbl``, if any, is not used.

   ``os``, ``os_rhosigma``, and ``scramble`` are cached properties that return
   callables. Pass a parameter dictionary to the returned callable.

   .. py:attribute:: params

      Names of the parameters used by the statistic.

   .. py:method:: os(params, orf=hd_orfa)

      Combine pairwise estimates using ``orf`` as the spatial correlation
      template. Returns a dictionary:

      - ``os``: Estimate of the squared GW amplitude. It can be negative.
      - ``os_sigma``: Standard deviation of that estimate.
      - ``snr``: ``os / os_sigma``.
      - ``log10_A``: The input log-amplitude used in the model, not a fitted
        value returned by the statistic.

   .. py:method:: os_rhosigma(params)

      Return ``(rhos, sigmas)``, the pairwise estimates and their standard
      deviations before the amplitude rescaling applied by ``os``. Entries
      follow ``OS.pairs`` in input pulsar order, with each pair listed once.

   .. py:method:: scramble(params, pos, orf=hd_orfa)

      Return the same fields as ``os`` using replacement sky positions to
      evaluate the spatial template. ``pos`` contains one unit vector per
      pulsar in input order. The data and pairwise estimates are unchanged.

Angular Correlation Templates
-----------------------------

These functions take ``z``, the cosine of the angular separation, rather than
separate sky-position vectors. For a comparison of the two interfaces, see
:doc:`/components/orf`.

.. autofunction:: hd_orfa

   Hellings–Downs template; the default for the optimal statistic.

.. autofunction:: monopole_orfa

   Constant template for distinct sky positions.

.. autofunction:: dipole_orfa

   Cosine template for distinct sky positions.
