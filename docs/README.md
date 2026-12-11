# Build the Documentation

With an active Python environment (see [Installation](installation.rst)), run
these commands from the repository root:

```bash
python -m pip install -e ".[docs]"
make -C docs html
```

Open `docs/_build/html/index.html` in your browser. If `make` is unavailable,
run `python -m sphinx -b html docs docs/_build/html` from the repository root.
To remove build artifacts, run `make -C docs clean`.

## Documentation Structure

- `conf.py` - Sphinx configuration file
- `index.rst` - Main documentation index
- `guide/` and `tutorials/` - User guides and worked examples
- `api/` - API reference pages that pull in Python docstrings
- `_build/` - Build output (not tracked in Git)

## Adding Documentation

Write guides in reStructuredText or Markdown, and use NumPy-style docstrings
for API documentation. Add new pages to the appropriate `toctree` in
`index.rst` or a section index so they appear in the site navigation. Rebuild
and preview the HTML after making changes.

### NumPy Docstring Format

Use numpy-style docstrings with sections like:

```python
def example_function(param1, param2):
    """
    Short description.

    Longer description with more details.

    Parameters
    ----------
    param1 : type
        Description of param1.
    param2 : type
        Description of param2.

    Returns
    -------
    return_type
        Description of return value.

    Notes
    -----
    Additional notes or mathematical equations:

    .. math::

        E = mc^2

    References
    ----------
    .. [1] Author et al. (Year), "Title", Journal.
    """
```

## Configuration

The documentation is configured in `conf.py` with:

- **Theme**: PyData Sphinx Theme (`pydata_sphinx_theme`)
- **Extensions**:
  - `myst_nb` - Renders Markdown and notebooks (notebooks are not executed during the build)
  - `sphinx.ext.autodoc` - Auto-generate documentation from docstrings
  - `sphinx.ext.napoleon` - Support for numpy-style docstrings
  - `numpydoc` - Enhanced support for NumPy-style docstrings
  - `sphinx.ext.mathjax` - Math equation rendering
  - `sphinx.ext.intersphinx` - Links to other documentation
