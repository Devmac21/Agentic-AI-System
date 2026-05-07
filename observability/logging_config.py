"""Structured logging and simple timing utilities."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Any, Dict, Generator, Optional

from configs.settings import get_settings


def configure_logging() -> None:
    level = getattr(logging, get_settings().log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@contextmanager
def latency_span(event: str, extra: Optional[Dict[str, Any]] = None) -> Generator[Dict[str, Any], None, None]:
    """Measure wall time; yields dict filled with duration_ms."""
    log = logging.getLogger("latency")
    meta: Dict[str, Any] = dict(extra or {})
    t0 = time.perf_counter()
    try:
        yield meta
    finally:
        ms = (time.perf_counter() - t0) * 1000
        meta["duration_ms"] = ms
        log.info("%s completed in %.2fms %s", event, ms, meta)
