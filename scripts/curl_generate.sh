#!/usr/bin/env bash
set -euo pipefail
# Con API_KEY definida (en el entorno) se manda como Bearer; sin ella, la API abierta de siempre.
auth=()
if [[ -n "${API_KEY:-}" ]]; then
  auth=(-H "Authorization: Bearer ${API_KEY}")
fi
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  ${auth[@]+"${auth[@]}"} \
  -d '{"prompt":"Explica en español qué es QLoRA.","max_new_tokens":180}'
