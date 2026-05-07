"""Dense embedding with SentenceTransformers."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List, Optional, Sequence

import numpy as np

from configs.settings import get_settings

log = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _model():
    from sentence_transformers import SentenceTransformer

    sid = get_settings().embedding_model
    return SentenceTransformer(sid)


def _encode_texts_core(
    texts: Sequence[str],
    normalize: bool,
    batch_size: Optional[int],
) -> np.ndarray:
    model = _model()
    lst = list(texts)
    if not lst:
        raise ValueError("encode_texts: empty texts")
    bs = batch_size if batch_size is not None else get_settings().embedding_encode_batch_size
    bs = max(8, min(int(bs), len(lst)))
    emb = model.encode(
        lst,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        batch_size=bs,
        show_progress_bar=False,
    )
    return np.asarray(emb, dtype=np.float32)


def encode_texts(
    texts: Sequence[str],
    normalize: bool = True,
    *,
    batch_size: Optional[int] = None,
    use_redis_cache: bool = True,
) -> np.ndarray:
    """
    Encode a batch of strings into a float32 matrix.

    When ``REDIS_URL`` is set and ``embedding_redis_cache`` is true, reuses per-text vectors
    (production-style hot-path deduplication across indexing and search).
    """
    s = get_settings()
    lst = list(texts)
    if not lst:
        raise ValueError("encode_texts: empty texts")

    if not (use_redis_cache and s.embedding_redis_cache and s.redis_url):
        return _encode_texts_core(lst, normalize, batch_size)

    try:
        from memory.redis_cache import RetrievalCache

        cache = RetrievalCache()
        if not cache.available:
            return _encode_texts_core(lst, normalize, batch_size)

        dim = int(_model().get_sentence_embedding_dimension())
        out = np.zeros((len(lst), dim), dtype=np.float32)
        miss_i: List[int] = []
        miss_t: List[str] = []

        for i, t in enumerate(lst):
            hit = cache.get_embedding_array(t, normalize)
            if hit is not None and hit.shape[0] == dim:
                out[i] = hit
            else:
                miss_i.append(i)
                miss_t.append(t)

        if miss_t:
            fresh = _encode_texts_core(miss_t, normalize, batch_size)
            for k, idx in enumerate(miss_i):
                v = fresh[k]
                out[idx] = v
                cache.set_embedding_array(lst[idx], v, normalize)
        return out
    except Exception as exc:
        log.warning("Embedding Redis cache path failed (%s); encoding without cache.", exc)
        return _encode_texts_core(lst, normalize, batch_size)
