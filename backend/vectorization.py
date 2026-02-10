from typing import List
import hashlib
import os
import numpy as np

from .config import settings

_model = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

def get_model():
    global _model
    if SentenceTransformer is None:
        return None
    if os.getenv("VERCEL") == "1" or os.getenv("DISABLE_TRANSFORMER_EMBEDDINGS") == "1":
        return None
    if _model is False:
        return None
    if _model is None:
        try:
            _model = SentenceTransformer(settings.EMBEDDING_MODEL)
        except Exception:
            _model = False
            return None
    return _model


def _fallback_embedding(text: str, dim: int) -> np.ndarray:
    """Create deterministic embeddings without ML dependencies.

    This keeps the app runnable in constrained environments (e.g. serverless).
    """
    vec = np.zeros((dim,), dtype=np.float32)
    tokens = (text or "").lower().split()
    if not tokens:
        return vec
    for tok in tokens:
        h = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "big") % dim
        sign = 1.0 if (h[4] % 2 == 0) else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec

def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    if chunk_size is None:
        chunk_size = settings.CHUNK_SIZE
    if overlap is None:
        overlap = settings.CHUNK_OVERLAP

    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def embed_texts(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, settings.EMBEDDING_DIM), dtype=np.float32)
    model = get_model()
    if model is None:
        embs = [_fallback_embedding(t, settings.EMBEDDING_DIM) for t in texts]
        return np.array(embs, dtype=np.float32)
    embs = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return np.array(embs, dtype=np.float32)

def embed_query(q: str) -> np.ndarray:
    return embed_texts([q])[0]
