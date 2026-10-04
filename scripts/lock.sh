#!/usr/bin/env bash
# Regenera requirements.lock a partir de requirements.txt.
#
# torch se instala fuera del lock con el wheel de la plataforma (cu129 en el
# Dockerfile, cpu en CI), así que ni torch ni las librerías CUDA que arrastra
# se emiten: sus versiones dependen del wheel de torch que se instale y
# fijarlas aquí con las del wheel genérico de PyPI entraría en conflicto con el
# de cu129 (y en CI, sobre el wheel cpu, descargaría gigas de cuBLAS y cuDNN
# que nada usa). La versión de torch sí se usa como restricción
# (requirements-torch.txt) para que el resto de pines sea compatible con ella.
#
# La lista de exclusión nombra las dos generaciones de esas librerías: los
# wheels de torch <= 2.8 dependen de nvidia-*-cu12 y triton; desde 2.9 el wheel
# de PyPI es CUDA 13 y depende del metapaquete cuda-toolkit, de cuda-bindings y
# de nvidia-* sin sufijo o con -cu13. Un nombre que no esté en la resolución se
# ignora, así que las dos listas conviven. Un torch nuevo puede traer nombres
# nuevos: tests/test_project_layout.py falla si el lock vuelve a emitir alguno
# (torch, triton y cualquier prefijo nvidia- o cuda-).
set -euo pipefail
cd "$(dirname "$0")/.."

NO_EMIT=(
  torch
  triton
  # torch >= 2.9: wheel CUDA 13 de PyPI.
  cuda-toolkit
  cuda-bindings
  cuda-pathfinder
  nvidia-cublas
  nvidia-cuda-cupti
  nvidia-cuda-nvrtc
  nvidia-cuda-runtime
  nvidia-cudnn-cu13
  nvidia-cufft
  nvidia-cufile
  nvidia-curand
  nvidia-cusolver
  nvidia-cusparse
  nvidia-cusparselt-cu13
  nvidia-nccl-cu13
  nvidia-nvjitlink
  nvidia-nvshmem-cu13
  nvidia-nvtx
  # torch <= 2.8: wheel CUDA 12 de PyPI.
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
