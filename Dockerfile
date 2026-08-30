# syntax=docker/dockerfile:1.7
ARG CUDA_IMAGE=nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04
FROM ${CUDA_IMAGE}

ARG TORCH_VERSION=2.7.0
ARG PYTORCH_CUDA_INDEX=https://download.pytorch.org/whl/cu128

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # TRANSFORMERS_CACHE está obsoleto desde transformers 4.36 y desaparece en
    # la 5.x; requirements.txt pide >=4.51, así que sólo servía para emitir un
    # FutureWarning en cada arranque. HF_HOME ya cubre esa ruta.
    HF_HOME=/root/.cache/huggingface \
    HF_DATASETS_CACHE=/root/.cache/huggingface/datasets \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip \
    git git-lfs curl ca-certificates build-essential tini \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /workspace

RUN python -m pip install --upgrade pip setuptools wheel
RUN python -m pip install "torch==${TORCH_VERSION}" --index-url "${PYTORCH_CUDA_INDEX}"

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install -r /tmp/requirements.txt && git lfs install --skip-repo

COPY . /workspace

ENTRYPOINT ["tini", "--"]
CMD ["bash"]
