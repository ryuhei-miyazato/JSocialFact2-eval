#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ "${1:-}" == "setup" ]]; then
  shift
  packages=(-r src/requirements.txt)
  preview=false
  for option in "$@"; do
    case "$option" in
      --data-only) packages=('huggingface-hub>=1,<2') ;;
      --dry-run) preview=true ;;
      *) echo "Usage: bash run.sh setup [--data-only] [--dry-run]" >&2; exit 2 ;;
    esac
  done
  if [[ "$preview" == true ]]; then
    echo "python3 -m venv .venv"
    echo ".venv/bin/python -m pip install -U pip"
    printf '.venv/bin/python -m pip install'
    printf ' %q' "${packages[@]}"
    printf '\n'
    exit 0
  fi
  python3 -m venv .venv
  .venv/bin/python -m pip install -U pip
  .venv/bin/python -m pip install "${packages[@]}"
  echo "Environment ready: .venv"
  exit 0
fi

PY="${PYTHON:-python3}"
if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; fi
exec "$PY" src/main.py "$@"
