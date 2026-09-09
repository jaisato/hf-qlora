#!/usr/bin/env bash
# Auditoría de vulnerabilidades conocidas (pip-audit) del lock de ejecución y
# de las dependencias de desarrollo. La usa CI (job `audit`) y `make audit`.
#
# Avisos aceptados a sabiendas. Cada entrada dice qué camino afecta y por qué
# este kit no lo recorre; se retira en cuanto el lock lleve una versión con
# arreglo (los seis de transformers 4.57.x y datasets 4.8.x que había aquí se
# fueron con la migración a transformers 5.10+ y datasets 5.0.1). Revisar la
# lista en cada actualización del lock: `pip-audit` sin `--ignore-vuln`
# sobre requirements.lock dice cuáles siguen abiertos.
IGNORED_VULNS=(
  # accelerate: path traversal en load_checkpoint_in_model y
  # load_checkpoint_and_dispatch por entradas weight_map sin sanear en el
  # índice de un checkpoint fragmentado (modelo no confiable; este kit carga
  # los modelos oficiales de Qwen y sus propios checkpoints). Sin versión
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
