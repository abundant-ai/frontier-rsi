#!/bin/bash
set -euo pipefail
export PATH="/opt/conda/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONPATH=/opt/runtime
cd /
# Stop leftover agent processes and keep the verifier files root-only.
pkill -KILL -u agent || true
chmod 700 /tests || true
if [ -L /logs/verifier ] || [ ! -d /logs/verifier ]; then rm -f /logs/verifier; fi
install -d -o root -g root -m 700 /logs/verifier
chown root:root /logs
chmod go-w /logs
python /tests/grade.py
