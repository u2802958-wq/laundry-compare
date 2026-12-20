#!/usr/bin/env bash
# 미리보기용 실행: 가상환경은 프로젝트 밖(~/.cache)에 둔다 (프로젝트 용량 제한)
set -e
cd "$(dirname "$0")"
VENV="${VENV_DIR:-$HOME/.cache/laundry-venv}"
[ -x "$VENV/bin/python" ] || uv venv -q "$VENV"
uv pip install -q --python "$VENV/bin/python" -r requirements.txt
exec "$VENV/bin/python" -m uvicorn app:app --host 0.0.0.0 --port "${PORT:-5173}" --reload --reload-dir . --reload-include "*.py"
