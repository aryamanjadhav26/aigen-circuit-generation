#!/usr/bin/env bash
# Create the Python environment in .venv (uv if available, else venv + pip).
# Usage: scripts/setup/setup_env.sh [--graphbench-lib]
#   --graphbench-lib  also install the official loader (graphbench-lib + torch_geometric);
#                     not required, aigen.data.graphbench reads the raw split files itself.
# Env: PYTHON (default python3.12 / python3), TORCH_INDEX_URL (e.g. a specific CUDA wheel index).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-$(command -v python3.12 || command -v python3)}"
EXTRA=""
[[ "${1:-}" == "--graphbench-lib" ]] && EXTRA="graphbench-lib torch_geometric"

if command -v uv >/dev/null 2>&1; then
  uv venv --python "$PY" .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  if [[ -n "${TORCH_INDEX_URL:-}" ]]; then uv pip install torch --index-url "$TORCH_INDEX_URL"; fi
  uv pip install -r requirements.txt $EXTRA
  uv pip install -e . --no-deps
else
  "$PY" -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install -U pip
  if [[ -n "${TORCH_INDEX_URL:-}" ]]; then pip install torch --index-url "$TORCH_INDEX_URL"; fi
  pip install -r requirements.txt $EXTRA
  pip install -e . --no-deps
fi
python - <<'PY'
import torch, numpy
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(),
      "bf16:", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
print("numpy", numpy.__version__)
PY
