"""Feature engineering for the value-mapping re-ranking model (Sec. 4.3).

Computes a 13-dimensional feature vector for each (source value, candidate
target value) pair.  The features are grouped into three categories:

  Lexical features (6):
    levenshtein_similarity, exact_match, contains_match,
    prefix_3_match, digit_match_normalized, length_ratio

  Context features (4):
    same_source_system_hint, same_source_column_name,
    scope_table_token_jaccard, transactional_table_token_jaccard

  Semantic features (3):
    source_target_embedding_sim  (cosine similarity via gemini-embedding-001),
    target_description_similarity (Levenshtein vs. Blueprint text descriptions),
    source_token_count  (auxiliary token-level signal)

The feature vector matches the VectorAssembler input of the Spark ML
GBTClassifier training pipeline.
"""

import json
import re
from typing import Dict, List, Set

import pandas as pd
from Levenshtein import distance as _lev_distance


# ── Normalization helpers ────────────────────────────────────

_EMB_MODEL_INSTANCE = None  # None = not yet tried; False = tried and failed


def _get_embedding_model():
    """Lazy-load a local embedding model as offline fallback.

    At runtime, the prototype uses the gemini-embedding-001 model via the
    embedding service.  This local SentenceTransformer fallback is only used
    when the remote embedding endpoint is unavailable (e.g. during offline
    development or in the training notebooks).
    """
    global _EMB_MODEL_INSTANCE
    if _EMB_MODEL_INSTANCE is None:
        try:
            from sentence_transformers import SentenceTransformer
            _EMB_MODEL_INSTANCE = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        except Exception as exc:
            import logging as _logging
            _logging.getLogger(__name__).warning("SentenceTransformer load failed: %s", exc)
            _EMB_MODEL_INSTANCE = False  # sentinel: stop retrying
    return _EMB_MODEL_INSTANCE if _EMB_MODEL_INSTANCE else None

def normalize(value: str) -> str:
    """Lowercase, replace underscores with spaces, strip."""
    if not value or not isinstance(value, str):
        return ""
    return value.lower().replace("_", " ").strip()


def tokenize(normalized: str) -> List[str]:
    """Split normalized string into tokens."""
    if not normalized:
        return []
    return normalized.split()


def extract_digits(value: str) -> str:
    """Extract concatenated digit sequences from a string."""
    if not value or not isinstance(value, str):
        return ""
    return "".join(re.findall(r"\d+", value))


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union > 0 else 0.0


def _parse_tokens(raw) -> List[str]:
    """Parse a token list from a CSV cell (JSON string) or a native list (Delta/Parquet)."""
    if raw is None or (isinstance(raw, float)):
        return []
    # Delta tables deliver native Python lists / numpy arrays
    if isinstance(raw, (list, tuple)):
        return [str(x) for x in raw]
    try:
        import numpy as np
        if isinstance(raw, np.ndarray):
            return [str(x) for x in raw]
    except ImportError:
        pass
    s = str(raw)
    if not s:
        return []
    try:
        return json.loads(s.replace("'", '"'))
    except (json.JSONDecodeError, ValueError):
        return tokenize(normalize(s))


# ── Feature vector computation (batch) ──────────────────────

FEATURE_COLUMNS = [
    "levenshtein_similarity",
    "exact_match",
    "contains_match",
    "prefix_3_match",
    "digit_match_normalized",
    "length_ratio",
    "source_token_count",
    "same_source_system_hint",
    "same_source_column_name",
    "scope_table_token_jaccard",
    "transactional_table_token_jaccard",
    "target_description_similarity",
    "source_target_embedding_sim",  # cosine similarity via gemini-embedding-001
]


def compute_features_batch(
    source_value: str,
    candidates: pd.DataFrame,
    request_scope: Dict[str, str],
    blueprint_descriptions: Dict[tuple, List[str]] = None,
) -> pd.DataFrame:
    """
    Compute all 13 features for *source_value* vs every row in *candidates*.

    Returns a DataFrame with columns ``FEATURE_COLUMNS`` plus a private
    ``_candidate_target_value`` column that carries the original target string.

    *blueprint_descriptions*: {(dimension_norm, target_value_norm): [desc1, desc2, …]}
    loaded from the `*_text_blueprint` Fabric tables.
    """
    source_norm = normalize(source_value)
    source_tokens = set(tokenize(source_norm))
    source_digits = extract_digits(source_value)
    source_len = len(source_norm)
    source_token_count = len(source_tokens)

    # Pre-normalize request scope once
    req_mapping_table = request_scope.get("mapping_table_name") or ""
    req_source_system = request_scope.get("source_system_hint") or ""
    req_source_column = request_scope.get("source_column_name") or ""
    req_transactional = request_scope.get("transactional_table_name") or ""

    req_table_tokens = set(tokenize(normalize(req_mapping_table)))
    req_trans_tokens = set(tokenize(normalize(req_transactional)))

    # Blueprint description lookup context
    bp_descs = blueprint_descriptions or {}
    req_dimension = normalize(request_scope.get("dimension") or "")

    # Batch-compute embedding similarities (one encode() call for the whole batch)
    _emb_model = _get_embedding_model()
    if _emb_model is not None and not candidates.empty:
        import numpy as np
        cand_norms_list = [str(row.get("candidate_norm", "")) for _, row in candidates.iterrows()]
        texts = [source_norm] + cand_norms_list
        embs = _emb_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        src_emb = embs[0]
        cand_embs = embs[1:]
        emb_sims: List[float] = [float((src_emb * cand_embs[i]).sum()) for i in range(len(cand_norms_list))]
    else:
        emb_sims = [0.0] * len(candidates)

    records: List[Dict] = []

    for i, (_, row) in enumerate(candidates.iterrows()):
        cand_norm = str(row.get("candidate_norm", ""))
        cand_len = len(cand_norm)

        # ── String similarity ────────────────────────────────
        lev_dist = _lev_distance(source_norm, cand_norm)
        max_len = max(source_len, cand_len, 1)
        lev_sim = 1.0 - lev_dist / max_len
        length_ratio = (
            min(source_len, cand_len) / max(source_len, cand_len)
            if max(source_len, cand_len) > 0
            else 0.0
        )
        prefix_3 = (
            1.0
            if len(source_norm) >= 3
            and len(cand_norm) >= 3
            and source_norm[:3] == cand_norm[:3]
            else 0.0
        )

        # ── Exact-match features ─────────────────────────────
        exact = 1.0 if source_norm == cand_norm else 0.0
        contains = 1.0 if cand_norm and cand_norm in source_norm else 0.0

        # ── Digit pattern ────────────────────────────────────
        cand_digits = extract_digits(str(row.get("candidate_target_value", "")))
        digit_match_norm = (
            1.0
            if source_digits and cand_digits and source_digits == cand_digits
            else 0.0
        )

        # ── Metadata match ───────────────────────────────────
        cand_sys = str(row.get("source_system_hint", ""))
        cand_col = str(row.get("source_column_name", ""))

        same_sys = (
            1.0
            if req_source_system
            and cand_sys
            and normalize(req_source_system) == normalize(cand_sys)
            else 0.0
        )
        same_col = (
            1.0
            if req_source_column
            and cand_col
            and normalize(req_source_column) == normalize(cand_col)
            else 0.0
        )

        # ── Metadata token Jaccard ───────────────────────────
        cand_scope_table_tok = set(
            _parse_tokens(row.get("candidate_scope_table_tokens", "[]"))
        )
        cand_scope_trans_tok = set(
            _parse_tokens(
                row.get("candidate_scope_transactional_table_tokens", "[]")
            )
        )

        table_jac = _jaccard(req_table_tokens, cand_scope_table_tok)
        trans_jac = _jaccard(req_trans_tokens, cand_scope_trans_tok)

        # ── Blueprint description similarity ─────────────────
        cand_dim = normalize(str(row.get("dimension", ""))) or req_dimension
        cand_target_raw = str(row.get("candidate_target_value", ""))
        desc_list = bp_descs.get((cand_dim, normalize(cand_target_raw)), [])
        if desc_list and source_norm:
            desc_sim = max(
                1.0 - _lev_distance(source_norm, d) / max(source_len, len(d), 1)
                for d in desc_list
            )
        else:
            desc_sim = 0.0

        records.append(
            {
                "_candidate_target_value": str(
                    row.get("candidate_target_value", "")
                ),
                "levenshtein_similarity": lev_sim,
                "exact_match": exact,
                "contains_match": contains,
                "prefix_3_match": prefix_3,
                "digit_match_normalized": digit_match_norm,
                "length_ratio": length_ratio,
                "source_token_count": float(source_token_count),
                "same_source_system_hint": same_sys,
                "same_source_column_name": same_col,
                "scope_table_token_jaccard": table_jac,
                "transactional_table_token_jaccard": trans_jac,
                "target_description_similarity": desc_sim,
                "source_target_embedding_sim": emb_sims[i],
            }
        )

    return pd.DataFrame(records) if records else pd.DataFrame()
