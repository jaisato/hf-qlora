#!/usr/bin/env bash
set -euo pipefail
docker compose run --rm train python -m src.train --config configs/qwen05b_smoke.yaml
