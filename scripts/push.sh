#!/usr/bin/env bash
set -euo pipefail
CONFIG="${1:-configs/qwen15b_8gb.yaml}"
docker compose run --rm train python -m src.push_to_hub --config "$CONFIG"
