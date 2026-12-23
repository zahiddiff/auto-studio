#!/usr/bin/env bash
# Auto Studio installer for macOS / Linux: creates a private Python environment.
# Safe to run again at any time: it repairs an unfinished or damaged installation.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'

pip_ok() { .venv/bin/python -m pip --version >/dev/null 2>&1; }
add_pip() { [ -x .venv/bin/python ] && .venv/bin/python -m ensurepip --upgrade --default-pip >/dev/null 2>&1; pip_ok; }
new_env() { rm -rf .venv; "$PY" -m venv .venv; pip_ok || add_pip; }

if ! { pip_ok || add_pip || new_env; }; then
  echo "Python could not set up pip, its package installer." >&2
  echo "On Ubuntu / Debian, run: sudo apt install python3-venv   then run ./install.sh again." >&2
  exit 1
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
echo "Done! Start the app with ./run.sh"
