#!/bin/sh
set -eu
cd "$(dirname "$0")"
FL_RUNTIME="${FL_PYTHON:-python3}"
if [ -z "${FL_PYTHON:-}" ] && [ -f .python-path ]; then
    FL_RUNTIME="$(cat .python-path)"
fi
exec "$FL_RUNTIME" run.py "$@"
