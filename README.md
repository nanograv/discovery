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

To install the documentation build dependencies, use `pip install -e ".[docs]"`.

## Documentation

See the [Discovery documentation](https://nanograv.github.io/discovery/) for
guides, tutorials, and the API reference.
