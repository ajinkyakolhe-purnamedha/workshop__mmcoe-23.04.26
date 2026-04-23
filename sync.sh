#!/usr/bin/env bash
# Sync every paired .ipynb / .py pair in workshop__final/.
# Edit either file; running this script makes them match.
#
# Jupytext picks the newer file as the source of truth for each pair.
# If you edited the .py, running this regenerates the .ipynb (and vice versa).
#
# Usage:
#   ./sync.sh          # sync every unit's lecture_demo + lab
#   ./sync.sh 01       # sync only Unit 1
#
# Requires: pip install jupytext

set -euo pipefail
cd "$(dirname "$0")"

FILTER="${1:-}"

shopt -s nullglob
for pair in */lecture_demo.ipynb */lab.ipynb; do
  unit_dir="$(dirname "$pair")"
  if [[ -n "$FILTER" && "$unit_dir" != "$FILTER"* ]]; then
    continue
  fi
  echo "→ $pair"
  jupytext --sync "$pair"
done

echo "Done."
