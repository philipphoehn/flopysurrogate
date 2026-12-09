# Contributing to FloPySurrogate

Thank you for considering a contribution!

## Development setup

```bash
git clone https://github.com/flopy-surrogate/flopy-surrogate.git
cd flopy-surrogate
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

## Code style
- Ruff (100-char lines, sorted imports)
- Mypy (strict on new code)
- `from __future__ import annotations` in all modules
- Docstrings: NumPy style

## Running tests
```bash
pytest tests/ -q
ruff check src/ tests/ scripts/
mypy src/ --ignore-missing-imports
```

## Submitting a PR
1. Fork and create a feature branch
2. Add tests for new functionality
3. Ensure `make test` passes
4. Open a PR with a clear description

## Code of conduct
We follow the Contributor Covenant. See `CODE_OF_CONDUCT.md`.
