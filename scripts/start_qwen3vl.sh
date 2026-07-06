#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/../.env"

cd "$LLAMA_CPP_HOME"

./build/bin/llama-server \
  -m "$VLM_MODEL" \
  --mmproj "$VLM_MMPROJ" \
  --host "$VLM_SERVER_HOST" \
  --port "$VLM_SERVER_PORT" \
  -ngl 99 \
  -c 32768 \
  -fa on

