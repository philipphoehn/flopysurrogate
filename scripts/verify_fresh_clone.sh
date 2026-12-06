#!/usr/bin/env bash
# Fresh-clone gate for FloPySurrogate.
#
# Proves the state under test is self-consistent: every file the package imports is
# tracked, the project builds from the export alone, the built wheel imports and
# exposes its public API, and the test suite passes there. A green run means a
# fresh `git clone` cannot be broken by a missing file.
#
# Modes (--mode):
#   index    gate the staged index -- what `git commit` right now would contain.
#            Default: meaningful while the working tree is dirty, and it is the
#            check that catches files imported but never committed.
#   head     gate the last commit -- what a fresh clone receives.
#   workdir  gate the working tree (development convenience, weakest guarantee).
#
# Optional checks (--with-lint): run `ruff check` and `mypy` inside the export.
# Off by default so the gate's contract stays "builds + installs + tests pass".
#
# Note: no child virtualenv is used on purpose. A venv created with
# --system-site-packages mixes the base interpreter's site-packages with the
# active environment's, which can yield two numpy builds and breaks binary
# extension imports. The gate instead installs the built wheel into an isolated
# target directory and imports it from there.
#
# Exit status is 0 only when every enabled check passes.

set -euo pipefail

mode=index
with_lint=0
python_bin="${PYTHON:-python}"

while [ $# -gt 0 ]; do
    case "$1" in
        --mode) mode="${2:-}"; shift 2 ;;
        --with-lint) with_lint=1; shift ;;
        --python) python_bin="${2:-}"; shift 2 ;;
        -h | --help)
            sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "verify_fresh_clone: unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "$mode" in index | head | workdir) ;; *)
    echo "verify_fresh_clone: unknown mode '$mode' (use index|head|workdir)" >&2
    exit 2
esac

if ! git rev-parse --git-dir >/dev/null 2>&1; then
    echo "verify_fresh_clone: not inside a git repository" >&2
    exit 2
fi

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

work="$(mktemp -d "${TMPDIR:-/tmp}/flopy_gate.XXXXXX")"
trap 'rm -rf "$work"' EXIT

export_dir="$work/export"
mkdir -p "$export_dir"

echo "== fresh-clone gate: mode=$mode repo=$repo_root =="

# 1. Nothing the package needs may be missing from version control.
if [ "$mode" != workdir ]; then
    untracked="$(git ls-files --others --exclude-standard)"
    if [ -n "$untracked" ]; then
        echo "FAIL: untracked, non-ignored files exist; a fresh clone would not have them:" >&2
        printf '  %s\n' $untracked >&2
        exit 1
    fi
    echo "ok: no untracked non-ignored files"
fi

# 2. Export exactly the state under test.
case "$mode" in
    head)
        git archive HEAD | tar -x -C "$export_dir"
        ;;
    index)
        git checkout-index -a --prefix="$export_dir/"
        ;;
    workdir)
        (cd "$repo_root" && tar -cf - --exclude=.git --exclude='__pycache__' .) |
            tar -xf - -C "$export_dir"
        ;;
esac

exported="$(find "$export_dir" -name '*.py' -not -path '*/build/*' | wc -l)"
echo "ok: exported $exported python files"

# 3. Build the export. Done with the gate interpreter, not with pip on the source
# tree, so the build backend is importable regardless of how the environment was
# set up.
if ! "$python_bin" -c 'import build, setuptools, wheel' >/dev/null 2>&1; then
    echo "FAIL: gate interpreter needs build/setuptools/wheel (pip install -e '.[dev]')" >&2
    exit 1
fi
mkdir -p "$work/dist"
"$python_bin" -m build --no-isolation --outdir "$work/dist" "$export_dir" >/dev/null
wheel="$(ls "$work/dist"/*.whl)"
sdist="$(ls "$work/dist"/*.tar.gz)"
echo "ok: built $(basename "$wheel") and $(basename "$sdist") from the export"

# 4. Install the wheel into an isolated directory and import it from a location
# where the source tree is not on sys.path. This proves the *distribution* works,
# not just the checkout.
site="$work/site"
mkdir -p "$site"
"$python_bin" -m pip install --quiet --no-deps --target "$site" "$wheel"
if [ "$mode" = workdir ]; then
    expected_version="$("$python_bin" -c 'import sys; sys.path.insert(0, "'"$repo_root"'/src"); import flopy_surrogate; print(flopy_surrogate.__version__)')"
else
    expected_version="$("$python_bin" -c 'import sys; sys.path.insert(0, "'"$export_dir"'/src"); import flopy_surrogate; print(flopy_surrogate.__version__)')"
fi
export GATE_SITE="$site" GATE_EXPECTED="$expected_version"
(
    cd "$work"
    PYTHONPATH="$site" "$python_bin" - <<PY
import os, pathlib, sys
import flopy_surrogate as m
loaded = pathlib.Path(m.__file__).resolve()
assert str(pathlib.Path(os.environ["GATE_SITE"]) / 'flopy_surrogate' / '__init__.py') == str(loaded), loaded
assert m.__version__ == os.environ["GATE_EXPECTED"], (m.__version__, os.environ["GATE_EXPECTED"])
missing = [n for n in m.__all__ if not hasattr(m, n)]
assert not missing, missing
from flopy_surrogate import SurrogateSimulator, MLPHeadPredictor
from flopy_surrogate.env import FloPyGroundwaterEnv, MF6FileEnv
from flopy_surrogate.train import Trainer
from flopy_surrogate.utils import plot_head_comparison
from flopy_surrogate.core.checkpoint import load_checkpoint, save_checkpoint
print(f"ok: wheel imports from {loaded.parent} (version {m.__version__}, __all__ complete)")
PY
)

# 5. Run the exported test suite with the gate interpreter.
if ! (cd "$export_dir" && "$python_bin" -m pytest -q -p no:cacheprovider); then
    echo "FAIL: test suite does not pass in the export" >&2
    exit 1
fi
echo "ok: pytest passed in the export"

# 6. Optional static gates.
if [ "$with_lint" -eq 1 ]; then
    if "$python_bin" -m ruff --version >/dev/null 2>&1; then
        (cd "$export_dir" && "$python_bin" -m ruff check src tests examples conftest.py) || {
            echo "FAIL: ruff check" >&2; exit 1; }
        echo "ok: ruff check clean"
    else
        echo "skip: ruff not installed"
    fi
    if "$python_bin" -m mypy --version >/dev/null 2>&1; then
        (cd "$export_dir" && "$python_bin" -m mypy src/flopy_surrogate) || {
            echo "FAIL: mypy" >&2; exit 1; }
        echo "ok: mypy clean"
    else
        echo "skip: mypy not installed"
    fi
fi

echo "PASS: fresh-clone gate (mode=$mode)"
