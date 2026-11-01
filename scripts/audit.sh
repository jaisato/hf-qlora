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
IGNORED_VULNS=(
  # filelock 3.32.5: el arreglo (4.2.1) exige Python >= 3.11 y este lock se
  # resuelve para 3.10 (la imagen CUDA de Ubuntu 22.04 trae 3.10), así que no
  # hay versión instalable con arreglo; filelock 4.1.0, la última para 3.10,
  # sigue afectada y añade CVE-2026-112906. Ninguno toca lo que se usa aquí:
  # huggingface_hub y datasets usan FileLock (flock) y SoftFileLock sólo como
  # reserva, nunca ReadWriteLock.
  # ReadWriteLock (bloqueo lector/escritor sobre SQLite) en Linux:
  CVE-2026-112940
  # ReadWriteLock en Windows (la imagen y CI son Linux):
  CVE-2026-112913
  # Bloqueos "soft" en Windows (la imagen y CI son Linux):
  CVE-2026-112907
  # Lote del 30-10 contra la misma rama 3.x, también con arreglo sólo en 4.2.1
  # (o 4.0.9), inalcanzable desde 3.10. Lo que esta pila usa en Linux es
  # FileLock -> UnixFileLock (flock) sobre las cachés de HF_HOME y de torch.
  # UnixFileLock vacía (y con `mode`, cambia permisos de) el fichero regular que
  # encuentre en la ruta del bloqueo, aunque sea un enlace plantado: exige que
  # otro usuario pueda crear nombres en el directorio de la caché, y aquí es
  # /home/app/.cache (de `app`, único usuario del contenedor) o ~/.cache en el
  # host. Se retira en cuanto la imagen pase a un Python >= 3.11:
  CVE-2026-112909
  # SoftFileLock / MarkerSoftFileLock / SoftFileLease, y FileLock sólo si cae a
  # "soft" por ENOSYS (sistemas de ficheros sin flock); en ext4/overlayfs no:
  CVE-2026-112939
  CVE-2026-112935
  # StrictSoftFileLock y SoftReadWriteLock: no los usa ninguna dependencia:
  CVE-2026-112938
  CVE-2026-112911
  CVE-2026-112908
  # ReadWriteLock sobre SQLite (symlink y PRAGMA por adquisición): no se usa:
  CVE-2026-112936
  CVE-2026-112915
  # `mode` ignorado en Windows (la imagen y CI son Linux):
  CVE-2026-112910
)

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
