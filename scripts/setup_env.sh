#!/usr/bin/env bash
# Create the two pinned CPU-only PyTorch environments used by RecomputeGuard.
# Primary:   .runtime/venv       -> torch==2.14.0+cpu (S1 #199251 and #96136; all tests)
# Secondary: .runtime/venv-96136 -> torch==2.3.1+cpu (S1 #96136 second pinned environment)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/.runtime/python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.runtime/uv-cache}"
CPU_INDEX="https://download.pytorch.org/whl/cpu"
PYPI_INDEX="https://pypi.org/simple"

mkdir -p .runtime/python .runtime/uv-cache

uv python install 3.12

if [ ! -x .runtime/venv/bin/python ]; then
  uv venv --python 3.12 .runtime/venv
fi
uv pip install --python .runtime/venv/bin/python \
  --index-strategy unsafe-best-match \
  --index-url "$CPU_INDEX" --extra-index-url "$PYPI_INDEX" \
  "torch==2.14.0+cpu" "pytest==9.2.0" "ruff==0.17.8"

if [ ! -x .runtime/venv-96136/bin/python ]; then
  uv venv --python 3.12 .runtime/venv-96136
fi
uv pip install --python .runtime/venv-96136/bin/python \
  --index-strategy unsafe-best-match \
  --index-url "$CPU_INDEX" --extra-index-url "$PYPI_INDEX" \
  "torch==2.3.1+cpu" "pytest==9.2.0"

uv pip install --python .runtime/venv/bin/python --no-build-isolation --no-deps -e .

echo "Primary:   $ROOT/.runtime/venv ($(.runtime/venv/bin/python -c 'import torch; print(torch.__version__)'))"
echo "Secondary: $ROOT/.runtime/venv-96136 ($(.runtime/venv-96136/bin/python -c 'import torch; print(torch.__version__)'))"
