#!/usr/bin/env bash
# Build all datasets. Safe to re-run: finished outputs are skipped.
#   Stage A : all 65,536 4-input functions, ABC size + delay references (~5 min on 8 cores)
#   Stage B : GraphBench chipdesign (official split), converted + verified, default in6_out1
# Usage: scripts/setup/prepare_data.sh [stage_a] [graphbench] (default: both)
# Env:
#   AIGEN_DATA   where datasets live (default: ./datasets). On PACE point this at scratch,
#                e.g. AIGEN_DATA=$HOME/scratch/aigen/datasets; ./datasets becomes a symlink.
#   GB_CONFIGS   GraphBench configs (default "in6_out1"; full: "in6_out1 in6_out2 in7_out1 in7_out2 in8_out1 in8_out2")
#   GB_MAX_GATES reference-size filter (default 64; use a large value to keep everything)
#   WORKERS      parallel ABC workers (default: nproc)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate
DATA="${AIGEN_DATA:-$ROOT/datasets}"
mkdir -p "$DATA"
if [[ "$DATA" != "$ROOT/datasets" && ! -e "$ROOT/datasets" ]]; then ln -s "$DATA" "$ROOT/datasets"; fi
WORKERS="${WORKERS:-$(nproc)}"
STEPS=("$@"); [[ ${#STEPS[@]} -eq 0 ]] && STEPS=(stage_a graphbench)

[[ -x third_party/abc/abc ]] || scripts/setup/build_abc.sh

for step in "${STEPS[@]}"; do
  case "$step" in
    stage_a)
      if [[ -f "$DATA/stage_a/splits.npz" ]]; then echo "[data] stage_a exists, skipping"
      else python -m aigen.data.stage_a --out "$DATA/stage_a" --scripts size delay --workers "$WORKERS"; fi ;;
    graphbench)
      python -m aigen.data.graphbench --root "$DATA/graphbench_raw" --out "$DATA/graphbench" \
        --configs ${GB_CONFIGS:-in6_out1} --max-gates "${GB_MAX_GATES:-64}" ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
python -m pytest -q tests/test_data_integrity.py
