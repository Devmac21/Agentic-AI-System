"""
Optional Redis cache for embedding-heavy keys.

Also stores per-text embedding vectors (json list) for SentenceTransformer deduplication.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

import numpy as np

from configs.settings import get_settings


class RetrievalCache:
    """JSON-friendly cache with graceful degradation when Redis is absent."""

    def __init__(self) -> None:
        self._client = None
        url = get_settings().redis_url
        if url:
            try:
                import redis

                self._client = redis.Redis.from_url(url, decode_responses=True)
                self._client.ping()
            except Exception:
                self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    def _key(self, prefix: str, payload: str) -> str:
        h = hashlib.sha256(payload.encode()).hexdigest()[:24]
        return f"rc:{prefix}:{h}"

    def _emb_key(self, text: str, normalized: bool) -> str:
        h = hashlib.sha256(f"emb:v1|{normalized}|{text}".encode()).hexdigest()
        return f"rc:emb:{h}"

    def get_embedding_array(self, text: str, normalized: bool) -> Optional[np.ndarray]:
        """Return float32 vector or None on miss / no Redis."""
        if not self._client:
            return None
        raw = self._client.get(self._emb_key(text, normalized))
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return np.asarray(data, dtype=np.float32)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    def set_embedding_array(
        self,
        text: str,
        vec: np.ndarray,
        normalized: bool,
        *,
        ttl_sec: int = 604800,
    ) -> None:
        if not self._client:
            return
        try:
            payload = json.dumps(vec.astype(float).tolist(), ensure_ascii=False)
            self._client.setex(self._emb_key(text, normalized), ttl_sec, payload)
        except Exception:
            pass

    def get_json(self, prefix: str, payload: str) -> Optional[Any]:
        if not self._client:
            return None
        raw = self._client.get(self._key(prefix, payload))
        if raw:
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return None
        return None

    def set_json(self, prefix: str, payload: str, value: Any, ttl_sec: int = 3600) -> None:
        if not self._client:
            return
        self._client.setex(
            self._key(prefix, payload),
            ttl_sec,
            json.dumps(value, ensure_ascii=False),
        )