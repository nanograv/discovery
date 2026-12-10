Installation
============

Discovery requires Python 3.10 or later. The default installation runs on CPU;
no GPU is needed for the tutorials.

Install with pip
----------------

In your active Python environment, run:

.. code-block:: bash

   pip install discovery-pulsar

Install from Source
-------------------

Clone the repository to get both the package and the example data used in
:doc:`quickstart`:

.. code-block:: bash

   git clone https://github.com/nanograv/discovery.git
   cd discovery
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -e .

On Windows PowerShell, activate the environment with
``.venv\Scripts\Activate.ps1`` instead of the ``source`` command.

Verify the Installation
-----------------------

After installing with pip or from source, verify that Discovery imports in
the active environment:

.. code-block:: bash

   python -c "import discovery; print(discovery.__version__)"

Optional Dependencies
---------------------

On a compatible NVIDIA system, install the ``cuda`` extra to request the
CUDA 12 build of JAX:

.. code-block:: bash

   python -m pip install -e ".[cuda]"
   python -c "import jax; print(jax.devices())"

Check the `JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_
for supported platforms and driver requirements. Other extras include ``flow``
for normalizing flows and ``mpi`` for MPI support. To build the Sphinx site,
see :doc:`README`.

.. _running-the-notebooks:

Running the Notebooks
---------------------

Use the editable source installation above so the notebooks can find the
bundled ``data/`` directory. In the same environment, install the plotting
and sampling dependencies:

.. code-block:: bash

   python -m pip install -e ".[docs]" numpyro corner

Select this environment as your notebook kernel. CURN, Params sampling,
and continuous-wave examples use NumPyro; the continuous-wave notebook also
uses Corner for its posterior plot.

Once the import check succeeds, try the :doc:`quickstart`.
