"""
Embedding service — wraps the gemini-embedding-001 model via an
enterprise-internal GenAI endpoint (Sec. 4.3).

Used for computing cosine-similarity features in both the value-mapping
re-ranking model (source_target_embedding_sim) and the scope-selection
model (dim_embedding_sim, col_dim_embedding_sim).  Results are cached
in-memory per process lifetime; failures fall back to a zero-vector.
"""

import logging
import math
from typing import Any, Dict, List

from config import settings

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 0


class EmbeddingService:
    def __init__(self) -> None:
        self._cache: Dict[str, List[float]] = {}
        self._client = None  # lazy-init
        self._vector_dim = EMBEDDING_DIM

    def _zero_vector(self) -> List[float]:
        if self._vector_dim <= 0:
            return []
        return [0.0] * self._vector_dim

    def _remember_vector_dim(self, vectors: List[List[float]]) -> None:
        for vector in vectors:
            if vector:
                self._vector_dim = len(vector)
                return

    @staticmethod
    def _vector_from_item(item: Any) -> List[float]:
        if item is None:
            return []
        if isinstance(item, dict):
            if "values" in item:
                return item.get("values") or []
            if "embedding" in item:
                return item.get("embedding") or []
        values = getattr(item, "values", None)
        if values is not None:
            return list(values)
        embedding = getattr(item, "embedding", None)
        if embedding is not None:
            return list(embedding)
        return []

    def _extract_vectors(self, response: Any) -> List[List[float]]:
        embeddings = getattr(response, "embeddings", None)
        if embeddings is None and isinstance(response, dict):
            embeddings = response.get("embeddings")
        if embeddings is None:
            return []

        if isinstance(embeddings, list):
            vectors = [self._vector_from_item(item) for item in embeddings]
        else:
            vectors = [self._vector_from_item(embeddings)]

        self._remember_vector_dim(vectors)
        return vectors

    def _embed_contents(self, contents: str | List[str]) -> List[List[float]]:
        client = self._get_client()
        if client is None:
            payload = contents if isinstance(contents, list) else [contents]
            return [self._zero_vector() for _ in payload]

        try:
            response = client.models.embed_content(
                model=settings.EMBEDDING_MODEL,
                contents=contents,
            )
            vectors = self._extract_vectors(response)
            if vectors:
                return vectors
            raise RuntimeError("Empty embeddings payload returned")
        except Exception as exc:
            payload = contents if isinstance(contents, list) else [contents]
            logger.warning("GenAI embedding failed: %s — returning zero vectors.", exc)
            return [self._zero_vector() for _ in payload]

    def _get_client(self):
        """Lazy-initialize the Google GenAI client for embeddings."""
        if self._client is not None:
            return self._client
        if not settings.NEXUS_ONEAPI_KEY:
            logger.warning("NEXUS_ONEAPI_KEY not set — embeddings disabled (zero vectors will be used).")
            return None
        try:
            from google import genai
            from google.genai.types import HttpOptions

            self._client = genai.Client(
                vertexai=True,
                http_options=HttpOptions(base_url=settings.NEXUS_OPENAI_ENDPOINT),
                api_key=settings.NEXUS_ONEAPI_KEY,
            )
        except ImportError:
            logger.warning("google-genai package not installed — embeddings disabled.")
        return self._client

    def get_embedding(self, text: str) -> List[float]:
        """Return embedding for *text*, using cache when possible."""
        if not text:
            return self._zero_vector()

        if text in self._cache:
            return self._cache[text]

        vec = self._embed_contents(text)[0]

        self._cache[text] = vec
        return vec

    def get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts (uses cache, batches uncached ones)."""
        if not texts:
            return []

        uncached = [t for t in texts if t not in self._cache]

        if uncached:
            vectors = self._embed_contents(uncached)
            if len(vectors) != len(uncached):
                logger.warning(
                    "Embedding response size mismatch: expected %d vectors, got %d.",
                    len(uncached),
                    len(vectors),
                )
                vectors = vectors[: len(uncached)] + [self._zero_vector()] * max(0, len(uncached) - len(vectors))

            for text, vector in zip(uncached, vectors):
                self._cache[text] = vector

        return [self._cache.get(t, self._zero_vector()) for t in texts]

    @staticmethod
    def cosine_similarity(a: List[float], b: List[float]) -> float:
        """Cosine similarity between two vectors; returns 0.0 for zero vectors."""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def clear_cache(self) -> None:
        self._cache.clear()


embedding_service = EmbeddingService()
