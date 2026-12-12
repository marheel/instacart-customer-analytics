#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -n "${PYTHON_BIN:-}" ]; then
    py=$PYTHON_BIN
elif [ -f .python-path ]; then
    IFS= read -r py < .python-path
else
    py=.venv/bin/python
fi
if [ ! -x "$py" ]; then
    echo "Set PYTHON_BIN to the executable in your configured virtual environment." >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/instacart-mpl"
case "${1:-}" in
    --download) exec "$py" -B download.py ;;
    --all)
        "$py" -B analyze.py
        "$py" -B render.py
        exec ./experiments/prediction/run.sh
        ;;
    "") "$py" -B analyze.py && exec "$py" -B render.py ;;
    *) echo "Usage: ./run.sh [--download|--all]" >&2; exit 2 ;;
esac
