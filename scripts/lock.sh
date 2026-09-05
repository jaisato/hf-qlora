#!/usr/bin/env bash
# Regenera requirements.lock a partir de requirements.txt.
#
# torch se instala fuera del lock con el wheel de la plataforma (cu128 en el
# Dockerfile, cpu en CI), así que ni torch ni las librerías CUDA que arrastra
# (nvidia-*-cu12, triton) se emiten: sus versiones dependen del wheel de torch
# que se instale y fijarlas aquí con las del wheel genérico de PyPI (cu126)
# entraría en conflicto con el de cu128. La versión de torch sí se usa como
# restricción (requirements-torch.txt) para que el resto de pines sea
# compatible con ella.
set -euo pipefail
cd "$(dirname "$0")/.."

NO_EMIT=(
  torch
  triton
  nvidia-cublas-cu12
  nvidia-cuda-cupti-cu12
  nvidia-cuda-nvrtc-cu12
  nvidia-cuda-runtime-cu12
  nvidia-cudnn-cu12
  nvidia-cufft-cu12
  nvidia-cufile-cu12
  nvidia-curand-cu12
  nvidia-cusolver-cu12
  nvidia-cusparse-cu12
  nvidia-cusparselt-cu12
  nvidia-nccl-cu12
  nvidia-nvjitlink-cu12
  nvidia-nvtx-cu12
)

args=()
for pkg in "${NO_EMIT[@]}"; do
  args+=(--no-emit-package "$pkg")
done

uv pip compile requirements.txt \
  --constraint requirements-torch.txt \
  --python-version 3.10 \
  --python-platform x86_64-unknown-linux-gnu \
  --output-file requirements.lock \
  "${args[@]}" \
  "$@"
