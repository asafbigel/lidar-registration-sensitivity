#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
python_bin="${REPORT_PYTHON:-python3}"
if [[ -z "${REPORT_PYTHON:-}" && -x "$root/.venv/bin/python" ]]; then python_bin="$root/.venv/bin/python"; fi
export PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" "$root/build.py" "$@"
