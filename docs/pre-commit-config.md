---
orphan: true
---

# Pre-commit configuration

The `pre-commit` Python package runs Git hooks that check changes before you commit them.
The configuration in `.pre-commit-config.yaml` focuses on Python checks that help prevent build failures.
In general, only formatting runs automatically. Examples include formatting code with Black and sorting imports with isort.
Linting is left to the user's discretion.
