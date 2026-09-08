"""Publicación en Hugging Face Hub, compartida por el entrenamiento y por `src.push_to_hub`.

Hay una sola manera de subir una carpeta, y siempre pasa por aquí, para que la
lista de exclusión se aplique en los dos caminos.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import create_repo, update_repo_settings, upload_folder

# Lo que nunca debe salir de la carpeta del adaptador.
#
# `training_args.bin` es el pickle completo de `TrainingArguments` que
# `Trainer.save_model` escribe junto al modelo. No se redacta: si se pasó
# `hub_token=` al construir la configuración, el token está dentro, y
# `trainer.push_to_hub()` lo subía tal cual (su lista de exclusión sólo tapa
# `_*` y `checkpoint-*`). El resto son estados del optimizador, del scheduler y
# de los generadores aleatorios: pesan, no sirven para inferencia y sólo tienen
# sentido para reanudar un entrenamiento en esta máquina.
ADAPTER_UPLOAD_IGNORE_PATTERNS: tuple[str, ...] = (
    "training_args.bin",
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
    "rng_state*",
    "checkpoint-*",
)


def publish_folder(
    folder: str | Path,
    repo_id: str,
    *,
    token: str,
    private: bool,
    commit_message: str,
    ignore_patterns: Sequence[str] = ADAPTER_UPLOAD_IGNORE_PATTERNS,
) -> Any:
    """Crea (o reutiliza) el repo, fija su visibilidad y sube la carpeta.

    `create_repo(..., exist_ok=True)` no toca la visibilidad de un repo que ya
    existe: cambiar `HF_HUB_PRIVATE` y volver a publicar dejaba el repo como
    estaba, sin ningún aviso. `update_repo_settings` sí la aplica.
    """
    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"No existe la carpeta a subir: {folder_path}")

    create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True, token=token)
    update_repo_settings(repo_id=repo_id, private=private, repo_type="model", token=token)

    return upload_folder(
        folder_path=str(folder_path),
        repo_id=repo_id,
        repo_type="model",
        token=token,
        commit_message=commit_message,
        ignore_patterns=list(ignore_patterns),
    )
