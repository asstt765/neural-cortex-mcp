"""Neural Cortex MCP — Local-first hybrid associative memory for AI coding agents."""

from __future__ import annotations

from .engine import NeuralCortexEngine
from .sanitizer import redact_secrets

__version__ = "1.0.1"

__all__ = ["NeuralCortexEngine", "__version__", "redact_secrets"]
