#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
exec python -B -m backend
