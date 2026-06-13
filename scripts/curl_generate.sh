#!/usr/bin/env bash
set -euo pipefail
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explica en español qué es QLoRA.","max_new_tokens":180}'
