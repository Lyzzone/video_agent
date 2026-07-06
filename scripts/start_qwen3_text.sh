#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/../.env"

cd "$LLAMA_CPP_HOME"

./build/bin/llama-server \
  -m "$TEXT_MODEL" \
  --host "$TEXT_SERVER_HOST" \
  --port "$TEXT_SERVER_PORT" \
  -ngl 99 \
  -c 32768 \
  -fa on

