---
name: Bug report
about: Report an installation problem, unexpected result or performance regression
---

**What happened, and what did you expect?**

**Smallest example that reproduces the problem**

Please include a runnable snippet or a CLI command, the output or traceback,
and any options you set. A small synthetic array or a random seed is ideal.
Remove private data, usernames, local paths and credentials from code,
tracebacks and screenshots before posting.

**Environment**

- CubicalRipser version (`python -c "import cripser; print(cripser.__version__)"`) or Git commit
- Installation method and the platform family if relevant
- Python and NumPy versions, or compiler and build type for the CLI

For large inputs, include the shape, dtype and memory order. For timing
differences, include the worker settings and the versions you compared.
