#!/bin/zsh
set -e
cd "$(dirname "$0")"
if [[ -x .venv/bin/python ]]; then
  PEO_PYTHON="$PWD/.venv/bin/python"
elif [[ -x /Users/liuyang/.venv/bin/python ]] && /Users/liuyang/.venv/bin/python -c 'import torch,numpy,pandas,scipy' >/dev/null 2>&1; then
  PEO_PYTHON=/Users/liuyang/.venv/bin/python
else
  echo '请使用兼容的 Python 3.10+ 创建 .venv 并安装 requirements.txt。详见 README.md。'
  read -k 1
  exit 1
fi
exec "$PEO_PYTHON" server.py --port 8765 --open
