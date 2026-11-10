"""Integridad de archivos al adquirir bloqueos de caché."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest
from filelock import FileLock


@pytest.mark.skipif(os.name != "posix", reason="El contenedor utiliza bloqueos Unix")
def test_lock_preserves_symlink_target_content_and_permissions(tmp_path: Path) -> None:
    target = tmp_path / "cache-metadata.json"
    original = b'{"model": "local-test", "complete": true}\n'
    target.write_bytes(original)
    target.chmod(0o600)
    lock_path = tmp_path / "cache.lock"
    lock_path.symlink_to(target)

    try:
        with FileLock(lock_path, timeout=0, mode=0o666):
            pass
    except OSError:
        # Rechazar el enlace es válido; dañar el archivo al adquirir no lo es.
        pass

    assert target.read_bytes() == original
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
