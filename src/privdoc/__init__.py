"""PrivDoc — local-first, privacy-preserving document Q&A over RAG.

Everything runs on your machine by default; no query or document data is sent
to any third-party service unless you explicitly configure a remote LLM.
"""

from .config import Config, OllamaConfig

__all__ = ["Config", "OllamaConfig"]
__version__ = "0.1.0"
