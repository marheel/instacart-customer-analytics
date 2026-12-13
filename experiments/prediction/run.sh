#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -n "${PYTHON_BIN:-}" ]; then
    py=$PYTHON_BIN
elif [ -f ../../.python-path ]; then
    IFS= read -r py < ../../.python-path
else
    py=../../.venv/bin/python
fi
if [ ! -x "$py" ]; then
    echo "Set PYTHON_BIN to the Python executable in your configured virtual environment." >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/instacart-mpl"
# 在 macOS 上，两种提升树库可以复用 scikit-learn 自带的 OpenMP 动态库。
omp_dir=$("$py" -B -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("sklearn").origin).parent / ".dylibs")')
if [ "$(uname -s)" = Darwin ] && [ -d "$omp_dir" ]; then
    export DYLD_LIBRARY_PATH="$omp_dir${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
case "${1:-}" in
    --download) exec "$py" -B ../../download.py ;;
    --verify) exec "$py" -B validate.py ;;
    ""|--grid-search) ;;
    *) echo "Usage: ./run.sh [--download|--verify|--grid-search]" >&2; exit 2 ;;
esac
"$py" -B prepare.py
"$py" -B train.py "$@"
"$py" -B validate.py
"$py" -B report.py
