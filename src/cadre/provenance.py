"""Content identities linking evaluation rows to the exact model artifact."""

from __future__ import annotations

import hashlib
from pathlib import Path


def checkpoint_identity(
    checkpoint: str, backbone: str, model_metadata: dict[str, object]
) -> dict[str, object]:
    """Return a stable identity for a Hub baseline or local checkpoint file."""
    if checkpoint == backbone:
        return {
            "kind": "huggingface_revision",
            "backbone": backbone,
            "revision": model_metadata.get("model_revision"),
        }
    path = Path(checkpoint)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {
        "kind": "checkpoint_file",
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }
