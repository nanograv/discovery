# Discovery
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17711453.svg)](https://doi.org/10.5281/zenodo.17711453)

<img src="discovery.png" alt="Logo" width="300" align="left" style="margin-right: 20px;"/>

_Discovery_ is a next-generation pulsar-timing-array data-analysis package, _built
for speed_ on a [JAX](https://jax.readthedocs.io/en/latest/) backend that supports
GPU execution and autodifferentiation.

<br clear="left"/>

## Installation

Discovery requires Python 3.12 or newer. Install it from PyPI as
`discovery-pulsar` and import it as `discovery`:

```bash
pip install discovery-pulsar
```

For CUDA-enabled JAX on Linux with an Nvidia GPU, use
`pip install "discovery-pulsar[cuda]"`.

To develop Discovery or access the example notebooks and data, clone the repository:

```bash
git clone https://github.com/nanograv/discovery.git
cd discovery
pip install -e .
```

_Discovery_ needs a modern Python with `numpy`, `scipy`, `jax`, and `pyarrow`. It
runs on CPU and is happiest on an Nvidia GPU with CUDA-enabled JAX. Some
subpackages (e.g. `discovery.samplers`, `discovery.flow`) and the docs build need
extra dependencies — install those with extras, e.g. `pip install -e ".[docs]"`.

## Documentation

Full documentation — guide, tutorials, the model cookbook, and the API
reference — is at **https://nanograv.github.io/discovery/**.

Graph-backend (metamatrix) notes for users and developers live in the Sphinx
docs under *Development* (`docs/metamatrix.md`, `docs/metamatrix_dev.md`).
Durable design notes (ADRs, research math, deletion checklist) are under
`docs/design/`.


## Citing _Discovery_

If you use _Discovery_ in your research, please cite it. This entry uses the Zenodo DOI that covers all versions of _Discovery_:

```bibtex
@software{discovery_pulsar,
  author    = {Vallisneri, Michele and
               Meyers, Patrick M. and
               Wright, David and
               Johnson, Aaron D. and
               Baier, Jeremy G. and
               van Haasteren, Rutger},
  title     = {nanograv/discovery},
  year      = 2025,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.17711453},
  url       = {https://doi.org/10.5281/zenodo.17711453},
}
```

Each release also has its own DOI. To cite the exact version you used, find it on the [Zenodo page](https://doi.org/10.5281/zenodo.17711453). 
If your bibliography style does not recognize `@software`, change it to `@misc`.
