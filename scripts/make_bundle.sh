#!/usr/bin/env bash
# On the Mac: pack the code (no venv, data, results) into lora_layers.tar.gz and print its md5.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="$PWD/lora_layers.tar.gz"
COPYFILE_DISABLE=1 tar -czf "$OUT" \
    --exclude='__pycache__' --exclude='.pytest_cache' --exclude='.ruff_cache' \
    pyproject.toml uv.lock README.md setup.sh src tests slurm scripts
echo "bundle: $OUT ($(du -h "$OUT" | cut -f1))"
echo "md5:    $(md5 -q "$OUT")"
