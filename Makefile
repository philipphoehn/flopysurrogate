.PHONY: build test verify-clone release publish clean docs-build docs-serve

build:
	python -m build

test:
	ruff check src/ tests/ scripts/ docs/
	python -m mypy src/ --ignore-missing-imports
	python -m pytest tests/ -q

verify-clone:
	bash scripts/verify_fresh_clone.sh --mode head

docs-build:
	mkdocs build --strict

docs-serve:
	mkdocs serve

release: test build
	echo '--- Packaging smoke test ---'
	python -m venv /tmp/release-smoke
	/tmp/release-smoke/bin/pip install -q dist/*.whl
	/tmp/release-smoke/bin/python -c "import flopy_surrogate; print(flopy_surrogate.__version__)"
	/tmp/release-smoke/bin/python -m flopy_surrogate --help
	rm -rf /tmp/release-smoke
	echo 'Release artifacts ready in dist/'

publish: release
	python -m twine upload dist/*

clean:
	rm -rf dist/ build/ *.egg-info src/*.egg-info .mypy_cache .ruff_cache .pytest_cache .coverage htmlcov site/
