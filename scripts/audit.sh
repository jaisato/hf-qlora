#!/usr/bin/env bash
# Auditoría de vulnerabilidades conocidas (pip-audit) del lock de ejecución y
# de las dependencias de desarrollo. La usa CI (job `audit`) y `make audit`.
#
# Avisos aceptados a sabiendas. Salvo el último, todos afectan a transformers
# 4.57.x / datasets 4.8.x y sólo tienen arreglo en la rama mayor siguiente
# (transformers 5.x, datasets 5.x), que este kit aún no ha migrado: cambiar de
# rama mayor exige revalidar el entrenamiento con GPU, que CI no puede hacer.
# Todos comparten el mismo vector -cargar un repositorio de modelo o dataset
# controlado por un atacante-, y este kit carga los modelos oficiales de Qwen,
# sus propios checkpoints y un JSONL local. Revisar esta lista en cuanto se
# haga la migración a transformers 5 y en cada actualización de accelerate.
IGNORED_VULNS=(
  # transformers: script de conversión de checkpoints X-CLIP (no se usa).
  PYSEC-2025-217
  # transformers: Trainer._load_rng_state usa torch.load sin weights_only con
  # torch < 2.6; aquí torch es 2.7 (weights_only por defecto) y el checkpoint
  # que se reanuda es el propio.
  PYSEC-2026-2288
  # transformers: config.json malicioso con _attn_implementation_internal
  # apuntando a un repo del Hub (modelo no confiable). Fix en 5.3.0.
  PYSEC-2026-2289
  # transformers: carga de modelos LightGlue con trust_remote_code sobrescrito
  # desde config.json (no se cargan modelos LightGlue). Fix en 5.5.0.
  PYSEC-2026-2290
  # transformers: claves de chat_template de un tokenizer_config.json malicioso
  # usadas como nombre de fichero al guardar (tokenizer no confiable). Fix en 5.10.0.
  CVE-2026-9856
  # datasets: path traversal en los builders de carpetas (imagefolder,
  # audiofolder) vía file_name; aquí sólo se usa el builder json. Fix en 5.0.1.
  PYSEC-2026-3716
  # accelerate: path traversal en load_checkpoint_in_model y
  # load_checkpoint_and_dispatch por entradas weight_map sin sanear en el
  # índice de un checkpoint fragmentado (modelo no confiable). Sin versión
  # corregida: 1.14.0 es la última publicada a 2026-09-09.
  CVE-2026-69112
)

set -euo pipefail
cd "$(dirname "$0")/.."

args=()
for vuln in "${IGNORED_VULNS[@]}"; do
  args+=(--ignore-vuln "$vuln")
done

echo "== pip-audit: requirements.lock =="
# --no-deps: el lock ya es la resolución completa (salvo torch, que se instala
# aparte), así que se auditan los pines tal cual, sin instalar nada.
pip-audit --no-deps --progress-spinner off -r requirements.lock "${args[@]}"

echo "== pip-audit: requirements-dev.txt =="
# Se auditan las dependencias declaradas (pip-audit las resuelve en un entorno
# temporal), no el entorno actual: así el resultado no depende del setuptools o
# pip que traiga el intérprete de turno, que no controla este repositorio.
pip-audit --progress-spinner off -r requirements-dev.txt "${args[@]}"
