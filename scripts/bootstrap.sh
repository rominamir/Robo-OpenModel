#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then uv venv .venv --python 3.11; fi
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m unittest discover -s tests -v
# Training environment is deliberately separate from the existing vLLM service.
if [[ "${1:-}" == "--training" ]]; then
  if [[ ! -x .venv-train/bin/python ]]; then uv venv .venv-train --python 3.12; fi
  if [[ ! -f requirements/training.lock ]]; then
    uv pip compile requirements/training.in -o requirements/training.lock
  fi
  uv pip sync --python .venv-train/bin/python requirements/training.lock
fi
