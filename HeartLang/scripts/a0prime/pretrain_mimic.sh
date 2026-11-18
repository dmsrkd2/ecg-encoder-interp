#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec "${HEARTLANG_PYTHON:-python}" scripts/a0prime/experiment.py pretrain "$@"
