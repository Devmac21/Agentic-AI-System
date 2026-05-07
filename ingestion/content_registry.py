"""Map file content (SHA-256) to logical document_id so re-uploads dedupe."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from configs.settings import get_settings


class ContentRegistry:
    """
    Persistent mapping: content_sha256_hex -> { document_id, labels, ... }.

    Prevents duplicate temp-upload paths from minting multiple logical documents
    for the same bytes, which breaks per-document retrieval balancing.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    @classmethod
    def default(cls) -> ContentRegistry:
        s = get_settings()
        return cls(s.data_dir / "content_registry.json")

    def _load(self) -> None:
        if not self._path.exists():
            self._data = {}
            return
        try:
            self._data = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(self._data, dict):
                self._data = {}
        except (json.JSONDecodeError, OSError):
            self._data = {}

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._data, ensure_ascii=False, indent=2, sort_keys=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._path.parent),
            prefix=".content_registry_",
            suffix=".tmp",
        )
        try:
            os.close(fd)
            Path(tmp_name).write_text(payload, encoding="utf-8")
            Path(tmp_name).replace(self._path)
        except Exception:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def get(self, content_sha256_hex: str) -> Optional[dict[str, Any]]:
        entry = self._data.get(content_sha256_hex.lower())
        if not isinstance(entry, dict):
            return None
        return entry

    def register(
        self,
        content_sha256_hex: str,
        *,
        document_id: str,
        canonical_label: str,
        original_filename: Optional[str],
        chunk_count: int,
    ) -> None:
        h = content_sha256_hex.lower()
        self._data[h] = {
            "document_id": document_id,
            "canonical_label": canonical_label,
            "original_filename": original_filename,
            "chunk_count": chunk_count,
        }
        self.save()

    def update_chunk_count(self, content_sha256_hex: str, chunk_count: int) -> None:
        h = content_sha256_hex.lower()
        if h in self._data and isinstance(self._data[h], dict):
            self._data[h]["chunk_count"] = chunk_count
            self.save()

    def remove(self, content_sha256_hex: str) -> None:
        h = content_sha256_hex.lower()
        if h in self._data:
            del self._data[h]
            self.save()
