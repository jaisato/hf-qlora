# syntax=docker/dockerfile:1.7
#
# Una sola imagen para los cuatro servicios de docker-compose (test-gpu, train,
# shell, api). El HEALTHCHECK de la API está en docker-compose.yml, en el
# servicio `api`: aquí marcaría como "unhealthy" a los contenedores de
# entrenamiento, que no abren ningún puerto.
#
# `-devel` sólo hace falta si algún paquete compila extensiones CUDA al
# instalarse; torch y bitsandbytes traen las suyas en el wheel, así que
# `nvidia/cuda:12.9.1-cudnn-runtime-ubuntu24.04` (varios GB menos) debería
# bastar. Se puede probar sin tocar este fichero: `--build-arg CUDA_IMAGE=...`.
#
# Lo que sí hace falta en runtime es gcc (build-essential) y python3-dev:
# Triton, que viene con torch, compila en caliente un módulo C que incluye
# Python.h la primera vez que lanza un kernel. Sin las cabeceras, el primer
# paso de entrenamiento muere con "Python.h: No such file or directory".
# Ubuntu 24.04 proporciona Python 3.12 y sus cabeceras desde el mismo repositorio.
# CUDA 12.9 coincide con el wheel cu129 de torch.
ARG CUDA_IMAGE=nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

# Debe coincidir con requirements-torch.txt: requirements.lock se resuelve
# contra esa versión de torch.
ARG TORCH_VERSION=2.13.0
ARG PYTORCH_CUDA_INDEX=https://download.pytorch.org/whl/cu129

# Usuario sin privilegios. Con el bind mount de docker-compose, lo que escribe
# el contenedor (outputs/, wandb/) queda con este UID/GID en el host; pásalos
# iguales a los tuyos (`id -u`, `id -g`) si no son 1000.
ARG APP_UID=1000
ARG APP_GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # TRANSFORMERS_CACHE está obsoleto desde transformers 4.36 y desaparece en
    # la 5.x; HF_HOME ya cubre esa ruta.
    HF_HOME=/home/app/.cache/huggingface \
    HF_DATASETS_CACHE=/home/app/.cache/huggingface/datasets \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PATH="/opt/venv/bin:${PATH}"

# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip python3-dev \
    git git-lfs curl ca-certificates build-essential tini \
    && rm -rf /var/lib/apt/lists/* \
    # Ubuntu 24.04 reserva UID/GID 1000 para su usuario de imagen `ubuntu`.
    # Se sustituye por `app`; los UID/GID configurables conservan su contrato.
    && if getent passwd ubuntu > /dev/null; then userdel --remove ubuntu; fi \
    && if getent group ubuntu > /dev/null; then groupdel ubuntu; fi \
    && groupadd --gid "${APP_GID}" app \
    && useradd --uid "${APP_UID}" --gid app --create-home --shell /bin/bash app \
    && python3 -m venv /opt/venv

# Un override de CUDA_IMAGE debe conservar Python 3.12 y sus cabeceras.
RUN python -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'

WORKDIR /workspace

# La caché de pip vive en un cache mount de BuildKit: persiste entre builds sin
# quedarse dentro de la imagen, así que no hace falta PIP_NO_CACHE_DIR.
# torch va aparte, con el wheel CUDA de su propio índice (ver requirements.txt).
# hadolint ignore=DL3013
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install "torch==${TORCH_VERSION}" --index-url "${PYTORCH_CUDA_INDEX}"

COPY requirements.lock requirements-dev.txt /tmp/requirements/
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r /tmp/requirements/requirements.lock -r /tmp/requirements/requirements-dev.txt \
    && python -m pip check

COPY --chown=app:app . /workspace

# Los directorios de caché existen ya con el propietario correcto: un volumen
# con nombre que se monte ahí hereda ese propietario al crearse.
RUN mkdir -p /home/app/.cache/huggingface /home/app/.cache/torch \
    && chown app:app /workspace \
    && chown -R app:app /home/app/.cache

USER app
RUN git lfs install --skip-repo

ENTRYPOINT ["tini", "--"]
CMD ["bash"]
