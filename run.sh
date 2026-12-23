#!/usr/bin/env bash
cd "$(dirname "$0")"
.venv/bin/python -c "import fastapi, uvicorn, PIL.Image" >/dev/null 2>&1 || ./install.sh || exit 1
exec .venv/bin/python -m autostudio "$@"
