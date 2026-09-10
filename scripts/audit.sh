#!/usr/bin/env bash
# Auditoría de vulnerabilidades conocidas (pip-audit) del lock de ejecución y
# de las dependencias de desarrollo. La usa CI (.github/workflows/audit.yml, en
# cada push y cada semana por programación) y `make audit`.
#
# Avisos aceptados a sabiendas. Cada entrada dice qué camino afecta y por qué
# este kit no lo recorre; se retira en cuanto el lock lleve una versión con
# arreglo. Los seis de transformers 4.57.x y datasets 4.8.x que hubo aquí se
# fueron con la migración a transformers 5.10+ y datasets 5.0.1, y el path
# traversal de accelerate en los checkpoints fragmentados (CVE-2026-69112) con
# accelerate 1.15.0. Revisar la lista en cada actualización del lock:
# `pip-audit` sin `--ignore-vuln` sobre requirements.lock dice cuáles siguen
# abiertos.
IGNORED_VULNS=()

set -euo pipefail
cd "$(dirname "$0")/.."

# La expansión con `+` deja una lista vacía en cero argumentos también bajo
# `set -u` en bash < 4.4, que trata "${vacia[@]}" como variable sin definir.
args=()
for vuln in ${IGNORED_VULNS[@]+"${IGNORED_VULNS[@]}"}; do
  args+=(--ignore-vuln "$vuln")
done

echo "== pip-audit: requirements.lock =="
# --no-deps: el lock ya es la resolución completa (salvo torch, que se instala
# aparte), así que se auditan los pines tal cual, sin instalar nada.
pip-audit --no-deps --progress-spinner off -r requirements.lock ${args[@]+"${args[@]}"}

echo "== pip-audit: requirements-dev.txt =="
# Se auditan las dependencias declaradas (pip-audit las resuelve en un entorno
# temporal), no el entorno actual: así el resultado no depende del setuptools o
# pip que traiga el intérprete de turno, que no controla este repositorio.
pip-audit --progress-spinner off -r requirements-dev.txt ${args[@]+"${args[@]}"}
