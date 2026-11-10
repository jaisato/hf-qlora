#!/usr/bin/env bash
# Audita el lock y las dependencias ligeras sin excepciones de vulnerabilidades.
# Python 3.12 permite instalar filelock >=4.2.1 y retirar las doce excepciones
# que mantenía la imagen antigua de Python 3.10.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== pip-audit: requirements.lock =="
# El lock ya está resuelto. torch/CUDA se instalan aparte según la plataforma.
pip-audit --no-deps --disable-pip --progress-spinner off -r requirements.lock

echo "== pip-audit: requirements-dev.txt =="
pip-audit --progress-spinner off -r requirements-dev.txt
