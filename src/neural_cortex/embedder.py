"""Optional, offline-first ONNX multilingual embedder with windowed mean-pooling."""

from __future__ import annotations

import importlib.util
import os
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .schema import get_models_dir

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384
WINDOW_CHARS = 420
WINDOW_OVERLAP = 60
MAX_WINDOWS = 8

_LOCK = threading.Lock()
_MODEL: Any = None
_LOAD_FAILED = False


def get_model_name() -> str:
    """Return configured ONNX embedding model name."""
    custom = os.environ.get("NEURAL_CORTEX_MODEL", "").strip()
    return custom or DEFAULT_MODEL_NAME


def vectors_available() -> bool:
    """Return True if optional vector dependencies (fastembed + numpy) are installed."""
    return (
        importlib.util.find_spec("fastembed") is not None
        and importlib.util.find_spec("numpy") is not None
    )


def is_model_cached(models_dir: Path | None = None) -> bool:
    """Return True if an ONNX model file is already cached locally."""
    d = models_dir or get_models_dir()
    if not d.exists():
        return False
    return any(d.rglob("*.onnx"))


def get_embedder(allow_download: bool = True) -> Any:
    """Lazily initialize and cache the ONNX TextEmbedding instance (offline-first)."""
    global _MODEL, _LOAD_FAILED
    if _MODEL is not None:
        return _MODEL
    if _LOAD_FAILED and not allow_download:
        return None
    if not vectors_available():
        _LOAD_FAILED = True
        return None

    with _LOCK:
        if _MODEL is not None:
            return _MODEL
        models_dir = get_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        model_name = get_model_name()
        try:
            from fastembed import TextEmbedding

            if is_model_cached(models_dir):
                try:
                    _MODEL = TextEmbedding(
                        model_name=model_name,
                        cache_dir=str(models_dir),
                        local_files_only=True,
                        threads=4,
                    )
                    return _MODEL
                except Exception:
                    pass

            if not allow_download:
                return None

            _MODEL = TextEmbedding(
                model_name=model_name,
                cache_dir=str(models_dir),
                local_files_only=False,
                threads=4,
            )
            _LOAD_FAILED = False
            return _MODEL
        except Exception:
            _LOAD_FAILED = True
            return None


def _split_windows(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return [""]
    if len(text) <= WINDOW_CHARS:
        return [text]

    windows: list[str] = []
    start = 0
    step = max(100, WINDOW_CHARS - WINDOW_OVERLAP)
    while start < len(text) and len(windows) < MAX_WINDOWS:
        chunk = text[start : start + WINDOW_CHARS].strip()
        if chunk:
            windows.append(chunk)
        if start + WINDOW_CHARS >= len(text):
            break
        start += step
    return windows or [text[:WINDOW_CHARS]]


def _l2_normalize(vec: Any) -> Any:
    import numpy as np

    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        return (vec / norm).astype(np.float32)
    return np.zeros_like(vec, dtype=np.float32)


def embed_text(text: str, allow_download: bool = True) -> Any:
    """Embed a single text (with windowed mean-pooling for long inputs)."""
    res = embed_batch([text], allow_download=allow_download)
    return res[0] if res and res[0] is not None else None


def embed_batch(texts: Sequence[str], allow_download: bool = True) -> list[Any]:
    """Batch-embed multiple texts efficiently in a single ONNX pass."""
    if not texts:
        return []
    model = get_embedder(allow_download=allow_download)
    if model is None:
        return [None for _ in texts]

    import numpy as np

    all_windows: list[str] = []
    ranges: list[tuple[int, int]] = []
    for t in texts:
        wins = _split_windows(t or "")
        s = len(all_windows)
        all_windows.extend(wins)
        ranges.append((s, len(all_windows)))

    try:
        with _LOCK:
            raw_vecs = list(model.embed(all_windows, batch_size=32))
    except Exception:
        return [None for _ in texts]

    results: list[Any] = []
    for s, e in ranges:
        sub = [_l2_normalize(np.asarray(v, dtype=np.float32)) for v in raw_vecs[s:e]]
        if not sub:
            results.append(None)
        elif len(sub) == 1:
            results.append(sub[0])
        else:
            pooled = _l2_normalize(np.mean(np.stack(sub, axis=0), axis=0))
            results.append(pooled)
    return results


def pack_vector(vec: Any) -> bytes:
    """Serialize a float32 vector to raw bytes for SQLite BLOB storage."""
    import numpy as np

    return np.asarray(vec, dtype=np.float32).tobytes()


def unpack_vector(blob: bytes | None, dim: int = EMBEDDING_DIM) -> Any:
    """Deserialize a SQLite BLOB back into a float32 NumPy array if available."""
    if not blob or dim <= 0 or len(blob) != dim * 4:
        return None
    if importlib.util.find_spec("numpy") is None:
        return None
    import numpy as np

    return np.frombuffer(blob, dtype=np.float32)
