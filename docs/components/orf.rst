Overlap Reduction Functions
===========================

An overlap reduction function (ORF) describes the spatial correlation of a
common process across pulsars. The spectrum determines how its power varies
with frequency; the ORF determines how that power is correlated between pairs
of pulsars.

Global Gaussian Processes
-------------------------

Pass a function of two unit sky-position vectors to
:func:`~discovery.signals.makeglobalgp_fourier`. The function is evaluated for
all pulsar pairs, including each pulsar paired with itself.

.. list-table:: Built-in ORFs for global Gaussian processes
   :header-rows: 1
   :widths: 45 55

   * - Function
     - Correlation
   * - :func:`~discovery.signals.hd_orf`
     - Hellings–Downs angular dependence for an isotropic tensor gravitational-wave background.
   * - :func:`~discovery.signals.monopole_orf`
     - The same correlation for every distinct pair, as in a common clock error.
   * - :func:`~discovery.signals.dipole_orf`
     - The cosine of the separation angle, as in a dipolar ephemeris error.
   * - :func:`~discovery.signals.uncorrelated_orf`
     - No cross-correlation for different sky positions. The pulsars can still share the same spectrum.

For example, given a list ``psrs`` of loaded pulsars:

.. code-block:: python

   import discovery as ds

   gw = ds.makeglobalgp_fourier(
       psrs, ds.powerlaw, ds.hd_orf,
       components=14, T=ds.getspan(psrs), name="gw",
   )

Pass ``gw`` as ``globalgp`` when constructing a
:class:`~discovery.likelihood.GlobalLikelihood` or
:class:`~discovery.likelihood.ArrayLikelihood`.

Optimal Statistic
-----------------

The :class:`~discovery.optimal.OS` uses a different interface. Its ``orf``
argument takes the array of cosine separations :math:`z_{ij} = \hat{p}_i \cdot \hat{p}_j`
for distinct pairs and returns one weight per pair. Use
:func:`~discovery.optimal.hd_orfa`, :func:`~discovery.optimal.monopole_orfa`, or
:func:`~discovery.optimal.dipole_orfa` rather than the two-position functions
above.

.. code-block:: python

   # os_obj and params are constructed in the Optimal Statistic tutorial.
   result = os_obj.os(params, orf=ds.monopole_orfa)

See :doc:`/tutorials/optimal_statistic` for a worked example and
:doc:`/api/optimal` for the callable signatures.
