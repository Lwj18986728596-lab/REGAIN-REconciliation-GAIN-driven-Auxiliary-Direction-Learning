#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON_EXE:-python3}" "$here/reproduce.py" --dataset beijingmultisite "$@"
