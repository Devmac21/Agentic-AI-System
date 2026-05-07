"""Optional multimodal ingestion hooks (images → text descriptions).

Requires additional GPU/vision dependencies for full BLIP/CLIP pipelines; not enabled by default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def describe_image_placeholder(path: Path) -> Optional[str]:
    """
    Placeholder for image captioning.

    Wire a vision model here for true multimodal RAG (e.g. BLIP2, GPT-4V).
    """
    _ = path
    return None
