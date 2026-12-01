#!/bin/bash
set -euo pipefail
export PATH="/opt/conda/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONPATH=/opt/runtime
cd /
# Stop leftover agent processes and keep the verifier files root-only.
pkill -KILL -u agent || true
chmod 700 /tests || true
python /tests/grade.py
