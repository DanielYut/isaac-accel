#!/usr/bin/env bash
# Usage: ./install.sh [/path/to/isaacsim]
# --no-deps: Isaac Sim already ships numpy and psutil, and pip must not replace them.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
sim="${1:-${ISAACSIM_PATH:-}}"
if [ -z "$sim" ]; then
  for d in "$HOME/isaacsim" "$HOME/isaac-sim" /isaac-sim /opt/isaacsim; do
    if [ -x "$d/python.sh" ]; then sim="$d"; break; fi
  done
fi
if [ ! -x "$sim/python.sh" ]; then
  echo "Isaac Sim not found. Run: ./install.sh /path/to/isaacsim" >&2
  exit 1
fi
"$sim/python.sh" -m pip install --no-deps --force-reinstall "$here"
cd /tmp
"$sim/python.sh" -m isaac_accel tune
