"""
Scope-selection service (Sec. 4.2).

Given a transactional table, source column, dimension, and optionally sample
values, recommends the best-fitting mapping table (MT) and mapping type.

Scoring: computes 10+1 matching features per (source column, candidate MT)
pair, then ranks via:
    - The scope-selection GBT model if loaded from Fabric
    - A weighted-sum fallback when the model is not yet available

Feature groups (see Appendix for full listing):
    Structural:  dimension_match, scope_dim_exact, system_match
    Lexical:     col_name_sim, token_jaccard_col
    Value-based: value_overlap, fact_mt_value_hit_ratio
    Semantic:    dim_embedding_sim, col_dim_embedding_sim, neighbor_dim_support
    Diagnostic:  embedding_sim (retained for fallback scoring)
"""

import concurrent.futures
import logging
import re
from typing import Dict, List, Optional

import pandas as pd

from config import settings
from services.embedding_service import embedding_service
from services.feature_engineering import normalize, tokenize, _jaccard

logger = logging.getLogger(__name__)

_MT_COMPARISON_COLUMN_PATTERN = re.compile(r"source|from|input|wert|value|key", re.IGNORECASE)

# Features used by the scope-selection GBT model (Sec. 4.2).
# _score_features() uses model_service.mt_input_cols from the loaded model
# artefact so that feature alignment is guaranteed at inference time.
MT_GBT_FEATURE_COLUMNS = [
    "dimension_match",       # semantic similarity between MT name and dimension
    "scope_dim_exact",       # scope catalog has explicit (MT, dimension) entry
    "system_match",          # ERP source-system prefix match
    "col_name_sim",          # max Levenshtein(source column, scope source_column_names)
    "token_jaccard_col",     # token Jaccard(source column, MT name)
    "value_overlap",         # Jaccard of observed source values
    "fact_mt_value_hit_ratio",  # share of sampled fact values found in candidate MT values
    "dim_embedding_sim",     # cosine sim embedding(dimension) vs embedding(MT name)
    "col_dim_embedding_sim", # cosine sim embedding("col:{col}\ndim:{dim}") vs embedding(MT name)
    "neighbor_dim_support",  # fraction of other columns in same table mapped to MT dimension
]

# embedding_sim (source column vs MT source columns) — retained for
# weighted-sum fallback scoring when the GBT model is not loaded.
MT_FEATURE_COLUMNS = MT_GBT_FEATURE_COLUMNS + ["embedding_sim"]

# Fallback weights (used when GBT model not loaded).
_WEIGHTS = {
    "dimension_match":       0.25,
    "scope_dim_exact":       0.15,
    "fact_mt_value_hit_ratio": 0.12,
    "dim_embedding_sim":     0.15,
    "col_dim_embedding_sim": 0.08,
    "embedding_sim":         0.08,
    "col_name_sim":          0.10,
    "neighbor_dim_support":  0.08,
    "value_overlap":         0.05,
    "token_jaccard_col":     0.02,
}

_INTERPRETABLE_MT_SUPPORT_WEIGHTS = {
    "dimension_match": 0.18,
    "scope_dim_exact": 0.14,
    "fact_mt_value_hit_ratio": 0.24,
    "col_name_sim": 0.14,
    "token_jaccard_col": 0.12,
    "dim_embedding_sim": 0.08,
    "col_dim_embedding_sim": 0.05,
    "embedding_sim": 0.03,
    "value_overlap": 0.02,
}

try:
    from Levenshtein import distance as _lev_distance  # type: ignore
except ImportError:
    def _lev_distance(a: str, b: str) -> int:  # type: ignore
        # Very simple fallback — should not be needed in production
        if a == b:
            return 0
        return max(len(a), len(b))


def _lev_sim(a: str, b: str) -> float:
    """Normalized Levenshtein similarity [0, 1]."""
    if not a and not b:
        return 1.0
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return 1.0 - _lev_distance(a, b) / max_len


def _left_hit_ratio(left_values: frozenset, candidate_values: frozenset) -> float:
    """Coverage ratio: share of left/query values also present in candidate values."""
    if not left_values or not candidate_values:
        return 0.0
    return len(left_values & candidate_values) / len(left_values)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


_MT_EXPLANATION_FEATURE_LABELS = {
    "dimension_match": {"de": "Dimensionsignal", "en": "dimension signal"},
    "scope_dim_exact": {"de": "Katalogbezug", "en": "catalog evidence"},
    "fact_mt_value_hit_ratio": {"de": "Value-Hit-Ratio", "en": "value hit ratio"},
    "col_name_sim": {"de": "Spaltennamensignal", "en": "column-name signal"},
    "dim_embedding_sim": {"de": "semantische Dimensionsnaehe", "en": "semantic dimension proximity"},
    "col_dim_embedding_sim": {"de": "Spalten-/Dimensionsignatur", "en": "column-dimension signature"},
    "system_match": {"de": "Systemhinweis", "en": "system hint"},
    "value_overlap": {"de": "beobachtete Werteueberlappung", "en": "observed value overlap"},
    "neighbor_dim_support": {"de": "Nachbarschaftssignal", "en": "neighbor support"},
    "embedding_sim": {"de": "Embedding-Aehnlichkeit", "en": "embedding similarity"},
}

_COLUMN_EXPLANATION_FEATURE_LABELS = {
    "semantic_col_dim_sim": {"de": "Spalte-Dimension-Semantik", "en": "column-dimension semantics"},
    "name_pattern_sim": {"de": "Spaltenmuster", "en": "column pattern"},
    "scope_col_dim_match": {"de": "historischer Spaltenbezug", "en": "historical column evidence"},
    "value_overlap_signal": {"de": "Value-Overlap-Signal", "en": "value-overlap signal"},
    "value_semantic_sim": {"de": "Wertesemantik", "en": "value semantics"},
}

_EXPLANATION_FEATURE_IMPORTANCE = {
    "dimension_match": 1.0,
    "scope_dim_exact": 0.95,
    "fact_mt_value_hit_ratio": 0.9,
    "col_name_sim": 0.8,
    "dim_embedding_sim": 0.78,
    "col_dim_embedding_sim": 0.76,
    "system_match": 0.58,
    "value_overlap": 0.55,
    "neighbor_dim_support": 0.45,
    "embedding_sim": 0.4,
    "semantic_col_dim_sim": 0.95,
    "scope_col_dim_match": 0.82,
    "name_pattern_sim": 0.72,
    "value_overlap_signal": 0.66,
    "value_semantic_sim": 0.62,
}


class ScopeRecommenderService:
    def __init__(self) -> None:
        # Pre-computed per-MT indexed data — built in startup()
        # {mt_name: {"dimensions": set, "system_hints": set, "col_norms": list,
        #             "col_tokens": list, "tbl_norms": list, "tbl_tokens": list,
        #             "col_embeddings": list[list]}}
        self._mt_index: Dict[str, Dict] = {}
        self._is_initialized: bool = False

        # Column Discovery: (col_norm, dim_norm) → count of scopes using this combination
        self._col_dim_usage: Dict[tuple, int] = {}
        self._col_dim_usage_max: int = 1  # max count for normalization

        # Known dimensions (for "dimension_is_new" detection)
        self._all_dimensions: set = set()

        # Cached column sample values from Fabric: {table_name: {col_name: [val, ...]}}
        self._table_samples_cache: Dict[str, Dict[str, List[str]]] = {}
        # Cached sampled query-column values: {(table_name, column_name): [val, ...]}
        self._query_sample_cache: Dict[tuple[str, str], List[str]] = {}
        # Cached MT table contents for UI display: {mt_name: dict|None}
        self._mt_values_cache: Dict = {}
        # Cached normalized MT candidate values used for fact_mt_value_hit_ratio.
        self._mt_candidate_values_cache: Dict[str, frozenset] = {}

    # ── Lifecycle ───────────────────────────────────────────────────────

    def startup(self) -> None:
        """
        Pre-compute embeddings and indices for all MTs in scope_catalog.
        Called after model_service.startup() so scopes_df is available.
        """
        from services.model_service import model_service

        if model_service.scopes_df is None or model_service.scopes_df.empty:
            logger.warning("ScopeRecommenderService.startup: scopes_df not loaded yet — skipping.")
            return

        self._build_mt_index(model_service.scopes_df)

        # Pre-compute dimension embeddings for semantic matching
        all_dims = list(self._all_dimensions)
        if all_dims:
            logger.info("Pre-computing embeddings for %d unique dimensions …", len(all_dims))
            embedding_service.get_embeddings_batch(all_dims)

        # Pre-compute embeddings for all transactional table columns
        all_table_cols = list({normalize(c)
                              for cols in model_service.table_columns.values()
                              for c in cols if c and not c.startswith("cid_")})
        if all_table_cols:
            logger.info("Pre-computing embeddings for %d transactional column names …", len(all_table_cols))
            embedding_service.get_embeddings_batch(all_table_cols)

        self._is_initialized = True
        logger.info(
            "ScopeRecommenderService initialized: %d MTs, %d dimensions, %d col-dim pairs.",
            len(self._mt_index), len(self._all_dimensions), len(self._col_dim_usage),
        )

    def _build_mt_index(self, scopes_df: pd.DataFrame) -> None:
        """Build per-MT feature index, column-dimension usage, and pre-compute embeddings."""
        index: Dict[str, Dict] = {}
        col_dim_counts: Dict[tuple, int] = {}
        all_dims: set = set()

        for _, row in scopes_df.iterrows():
            mt = str(row.get("mapping_table_name") or "").strip()
            dim = str(row.get("dimension") or "").strip()
            hint = str(row.get("source_system_hint") or "").strip()
            src_col = str(row.get("source_column_name") or "").strip()
            src_tbl = str(row.get("transactional_table_name") or "").strip()

            if not mt:
                continue

            entry = index.setdefault(mt, {
                "dimension": dim,
                "dimensions": set(),
                "system_hints": set(),
                "col_norms": [],
                "col_tokens": [],
                "tbl_norms": [],
                "tbl_tokens": [],
                "col_embeddings": [],
            })
            dim_low = dim.lower().strip()
            if dim:
                entry["dimensions"].add(dim_low)
                all_dims.add(dim_low)
            if hint:
                entry["system_hints"].add(hint.lower().strip())
            if src_col:
                col_n = normalize(src_col)
                entry["col_norms"].append(col_n)
                entry["col_tokens"].append(set(tokenize(col_n)))
                # Track column-dimension usage for column discovery
                if dim_low:
                    key = (col_n, dim_low)
                    col_dim_counts[key] = col_dim_counts.get(key, 0) + 1
            if src_tbl:
                tbl_n = normalize(src_tbl)
                entry["tbl_norms"].append(tbl_n)
                entry["tbl_tokens"].append(set(tokenize(tbl_n)))

        # Pre-compute embeddings for all unique column names across all MTs
        all_cols = list({c for e in index.values() for c in e["col_norms"]})
        logger.info("Pre-computing embeddings for %d unique source column names …", len(all_cols))
        embedding_service.get_embeddings_batch(all_cols)

        # Pre-compute embeddings for all MT names (for dim_embedding_sim, col_dim_embedding_sim)
        all_mt_norms = [normalize(mt) for mt in index]
        logger.info("Pre-computing embeddings for %d MT names …", len(all_mt_norms))
        embedding_service.get_embeddings_batch(all_mt_norms)

        # Store embedding references
        for mt, entry in index.items():
            entry["col_embeddings"] = [embedding_service.get_embedding(c) for c in entry["col_norms"]]
            entry["mt_name_emb"] = embedding_service.get_embedding(normalize(mt))

        self._mt_index = index
        self._col_dim_usage = col_dim_counts
        self._col_dim_usage_max = max(col_dim_counts.values()) if col_dim_counts else 1
        self._all_dimensions = all_dims

    # ── Semantic Dimension Matching ──────────────────────────────────────

    def _semantic_dimension_match(self, dim_norm: str, mt_dimensions: set) -> float:
        """
        Compute semantic dimension similarity between query dimension and MT dimensions.
        Returns 1.0 for exact match, otherwise max cosine similarity of embeddings.
        """
        if not mt_dimensions:
            return 0.0
        if dim_norm in mt_dimensions:
            return 1.0

        dim_embedding = embedding_service.get_embedding(dim_norm)
        best = 0.0
        for mt_dim in mt_dimensions:
            sim = embedding_service.cosine_similarity(
                dim_embedding, embedding_service.get_embedding(mt_dim)
            )
            if sim > best:
                best = sim
        return max(0.0, best)

    # ── Column Discovery ─────────────────────────────────────────────────

    def _score_column_for_dimension(
        self,
        column_name: str,
        dim_norm: str,
        sample_values_norm: frozenset,
    ) -> Dict[str, float]:
        """Compute column-dimension affinity features.

        Designed for new/unmapped data: all features must work
        without prior mapping history for this exact (col, dim) pair.
        """
        col_norm = normalize(column_name)

        # 1. Semantic similarity: embed(column_name) vs embed(dimension)
        #    Core signal — works even for completely new columns and dimensions
        col_emb = embedding_service.get_embedding(col_norm)
        dim_emb = embedding_service.get_embedding(dim_norm)
        semantic_col_dim_sim = max(0.0, embedding_service.cosine_similarity(col_emb, dim_emb))

        # 2. Name pattern similarity: Levenshtein(column, dimension)
        name_pattern_sim = _lev_sim(col_norm, dim_norm)

        # 3. Scope column-dimension match: does ANY scope use this column name
        #    for a semantically similar dimension? Unlike historical_usage this
        #    works for new dimensions because it checks semantic similarity, not
        #    exact key matches.  Returns max(dim_sim) over all matching scopes.
        scope_col_dim_match = 0.0
        for (sc_col, sc_dim), _count in self._col_dim_usage.items():
            if sc_col != col_norm:
                continue
            # Exact dimension match → 1.0
            if sc_dim == dim_norm:
                scope_col_dim_match = 1.0
                break
            # Semantic match for new/variant dimension names
            sim = embedding_service.cosine_similarity(
                embedding_service.get_embedding(sc_dim), dim_emb
            )
            if sim > scope_col_dim_match:
                scope_col_dim_match = sim

        # 4. Value overlap signal: check sample values against observations of all
        #    MTs that handle this dimension (or semantically similar dimensions)
        from services.model_service import model_service
        value_overlap = 0.0
        if sample_values_norm:
            for mt, entry in self._mt_index.items():
                dim_sim = self._semantic_dimension_match(dim_norm, entry["dimensions"])
                if dim_sim < 0.5:
                    continue
                mt_obs = model_service.mt_source_values.get(normalize(mt), frozenset())
                if mt_obs:
                    overlap = float(_jaccard(sample_values_norm, mt_obs))
                    value_overlap = max(value_overlap, overlap * dim_sim)

        return {
            "semantic_col_dim_sim": round(semantic_col_dim_sim, 4),
            "name_pattern_sim": round(name_pattern_sim, 4),
            "scope_col_dim_match": round(max(0.0, scope_col_dim_match), 4),
            "value_overlap_signal": round(value_overlap, 4),
            "value_semantic_sim": 0.0,  # computed in 2nd pass with actual column values
        }

    def _compute_column_value_alignment(
        self,
        sample_values: List[str],
        dim_norm: str,
        dim_emb: Optional[List[float]] = None,
        max_mt_candidates: int = 8,
        include_mt_value_hits: bool = True,
    ) -> Dict[str, float]:
        """Compute value-based reranking signals for a candidate source column."""
        if not sample_values:
            return {
                "value_overlap_signal": 0.0,
                "value_semantic_sim": 0.0,
            }

        if dim_emb is None:
            dim_emb = embedding_service.get_embedding(dim_norm)

        sample_values_norm: frozenset = frozenset(
            normalize(v) for v in sample_values if v
        )
        if not sample_values_norm:
            return {
                "value_overlap_signal": 0.0,
                "value_semantic_sim": 0.0,
            }

        historical_overlap = self._compute_value_overlap(sample_values_norm, dim_norm)
        mt_hit_signal = 0.0
        if include_mt_value_hits:
            relevant_mts = []
            for mt, entry in self._mt_index.items():
                dim_sim = self._semantic_dimension_match(dim_norm, entry["dimensions"])
                if dim_sim < 0.5:
                    continue
                relevant_mts.append((dim_sim, mt))

            relevant_mts.sort(key=lambda item: item[0], reverse=True)
            for dim_sim, mt in relevant_mts[:max_mt_candidates]:
                mt_values = self._get_mt_candidate_values(mt)
                mt_hit_signal = max(
                    mt_hit_signal,
                    _left_hit_ratio(sample_values_norm, mt_values) * dim_sim,
                )
                if mt_hit_signal >= 0.999:
                    break

        return {
            "value_overlap_signal": round(max(historical_overlap, mt_hit_signal), 4),
            "value_semantic_sim": round(
                self._compute_value_semantic_sim(sample_values, dim_emb), 4
            ),
        }

    @staticmethod
    def _score_column(features: Dict[str, float]) -> float:
        """Weighted score for column-dimension affinity.

        When value_semantic_sim is available (>0), value features get
        significant weight.  Otherwise the fast features dominate.
        """
        vsim = features.get("value_semantic_sim", 0.0)
        if vsim > 0:
            # Full scoring with value features
            return (
                0.15 * features.get("semantic_col_dim_sim", 0.0)
                + 0.10 * features.get("name_pattern_sim", 0.0)
                + 0.15 * features.get("scope_col_dim_match", 0.0)
                + 0.15 * features.get("value_overlap_signal", 0.0)
                + 0.45 * vsim
            )
        # Fast-only scoring (no value features yet)
        return (
            0.55 * features.get("semantic_col_dim_sim", 0.0)
            + 0.15 * features.get("name_pattern_sim", 0.0)
            + 0.20 * features.get("scope_col_dim_match", 0.0)
            + 0.10 * features.get("value_overlap_signal", 0.0)
        )

    def _lookup_known_columns(
        self,
        transactional_table: str,
        dim_norm: str,
        max_cols: int = 5,
    ) -> Optional[List[Dict]]:
        """
        Look up known (table, dimension) → source column mappings from three sources
        in priority order:
          1. Overview catalog (combined_df from overview tables) — highest priority
          2. Scope catalog (scopes_df: mapping_table_name, dimension, source_column_name)
          3. Historical observations (tbl_dim_cols from training obs)

        Returns a list of column dicts with column_score=1.0 and is_exact_match=True,
        or None if no known mapping exists.
        """
        from services.model_service import model_service
        from services.overview_catalog_service import overview_catalog_service

        tbl_norm = normalize(transactional_table)
        found_cols: List[str] = []

        # ── Priority 1: Overview catalog (operational overview tables) ──
        known_rows = self._get_exact_overview_rows(transactional_table, dim_norm)
        if known_rows is not None and not known_rows.empty and "mapping_input_parameter" in known_rows.columns:
            seen: set = set()
            for _, row in known_rows.iterrows():
                raw = str(row.get("mapping_input_parameter") or "").strip()
                if not raw or raw.lower() == "nan":
                    continue
                for c in raw.split(","):
                    c = c.strip().strip("()")
                    if c and c not in seen and not c.startswith("cid_"):
                        seen.add(c)
                        found_cols.append(c)
            if found_cols:
                logger.info(
                    "Overview exact match (%s, %s) -> columns: %s",
                    transactional_table, dim_norm, found_cols,
                )

        # ── Priority 2: Scope catalog (scopes_df) ──
        if not found_cols and model_service.scopes_df is not None:
            scopes = model_service.scopes_df
            tbl_col = next(
                (c for c in ("transactional_table_name", "transactional_data_table_name") if c in scopes.columns),
                None,
            )
            if tbl_col and "dimension" in scopes.columns and "source_column_name" in scopes.columns:
                mask = (
                    scopes[tbl_col].str.lower().str.strip() == tbl_norm
                ) & (
                    scopes["dimension"].str.lower().str.strip() == dim_norm
                )
                scope_rows = scopes[mask]
                seen = set()
                for _, row in scope_rows.iterrows():
                    col = str(row.get("source_column_name") or "").strip()
                    if col and col not in seen and not col.startswith("cid_"):
                        seen.add(col)
                        found_cols.append(col)
                if found_cols:
                    logger.info(
                        "Scope catalog match (%s, %s) -> columns: %s",
                        transactional_table, dim_norm, found_cols,
                    )

        # ── Priority 3: Historical observations (tbl_dim_cols) ──
        if not found_cols:
            known_col_norms = model_service.tbl_dim_cols.get(tbl_norm, {}).get(dim_norm, frozenset())
            if known_col_norms:
                logger.info(
                    "Observation match (%s, %s) -> col norms: %s",
                    transactional_table, dim_norm, known_col_norms,
                )
                # Try to map normalized names back to actual column names
                try:
                    real_cols = overview_catalog_service.get_fact_table_columns(transactional_table)
                    col_map = {normalize(c): c for c in real_cols}
                    found_cols = [col_map.get(cn, cn) for cn in sorted(known_col_norms)]
                except Exception:
                    found_cols = list(sorted(known_col_norms))

        if not found_cols:
            return None

        exact_features = {
            "semantic_col_dim_sim": 1.0,
            "name_pattern_sim": 1.0,
            "scope_col_dim_match": 1.0,
            "value_overlap_signal": 1.0,
            "value_semantic_sim": 0.0,
        }
        return [
            {
                "column_name": col,
                "column_score": 1.0,
                "column_rank": i + 1,
                "column_features": exact_features,
                "is_exact_match": True,
            }
            for i, col in enumerate(found_cols[:max_cols])
        ]

    @staticmethod
    def _extract_mapping_input_columns(raw_value: object) -> set[str]:
        if pd.isna(raw_value):
            return set()
        raw = str(raw_value or "").strip()
        if not raw or raw.lower() == "nan":
            return set()
        return {
            normalize(part.strip().strip("()"))
            for part in raw.split(",")
            if part.strip()
        }

    @staticmethod
    def _parse_mapping_input_columns(raw_value: object) -> List[str]:
        if pd.isna(raw_value):
            return []
        raw = str(raw_value or "").strip()
        if not raw or raw.lower() == "nan":
            return []
        parsed: List[str] = []
        seen: set[str] = set()
        for part in raw.split(","):
            column_name = part.strip().strip("()")
            if not column_name:
                continue
            column_norm = normalize(column_name)
            if column_norm in seen:
                continue
            seen.add(column_norm)
            parsed.append(column_name)
        return parsed

    @staticmethod
    def _normalize_overview_source(source_value: object) -> str:
        raw = str(source_value or "").strip().lower()
        if not raw or raw == "nan":
            return ""
        collapsed = raw.replace("-", " ").replace("/", " ")
        collapsed = "_".join(part for part in collapsed.split() if part)
        source_aliases = {
            "mapping_table": "mapping_table",
            "mapping": "mapping_table",
            "derivation": "derivation",
            "derivation_logic": "derivation",
            "defined_value": "defined_value",
            "defined_values": "defined_value",
            "definedvalue": "defined_value",
        }
        return source_aliases.get(collapsed, collapsed)

    def _get_exact_overview_rows(
        self,
        transactional_table: str,
        dimension: str,
    ) -> Optional[pd.DataFrame]:
        from services.overview_catalog_service import overview_catalog_service

        overview_catalog_service.ensure_loaded()
        df = overview_catalog_service.combined_df
        if df is None or df.empty:
            return None

        if "transactional_data_table_name" not in df.columns or "dimension" not in df.columns:
            return None

        tbl_norm = normalize(transactional_table)
        dim_norm = normalize(dimension)

        exact_rows = df[
            df["transactional_data_table_name"].fillna("").map(normalize) == tbl_norm
        ]
        exact_rows = exact_rows[
            exact_rows["dimension"].fillna("").map(normalize) == dim_norm
        ].copy()
        if exact_rows.empty:
            return None

        source_series = exact_rows.get("overview_source")
        if source_series is not None:
            exact_rows["_overview_source_key"] = source_series.map(self._normalize_overview_source)
        else:
            exact_rows["_overview_source_key"] = ""

        if "mapping_type" in exact_rows.columns:
            fallback_sources = exact_rows["mapping_type"].map(self._normalize_overview_source)
            exact_rows["_overview_source_key"] = exact_rows["_overview_source_key"].where(
                exact_rows["_overview_source_key"] != "",
                fallback_sources,
            )

        return exact_rows

    def _get_overview_rows_for_source(self, overview_source: str) -> Optional[pd.DataFrame]:
        from services.overview_catalog_service import overview_catalog_service

        overview_catalog_service.ensure_loaded()
        df = overview_catalog_service.combined_df
        if df is None or df.empty:
            return None

        source_rows = df.copy()
        source_series = source_rows.get("overview_source")
        if source_series is not None:
            source_rows["_overview_source_key"] = source_series.map(self._normalize_overview_source)
        else:
            source_rows["_overview_source_key"] = ""

        if "mapping_type" in source_rows.columns:
            fallback_sources = source_rows["mapping_type"].map(self._normalize_overview_source)
            source_rows["_overview_source_key"] = source_rows["_overview_source_key"].where(
                source_rows["_overview_source_key"] != "",
                fallback_sources,
            )

        filtered = source_rows[source_rows["_overview_source_key"] == overview_source].copy()
        if filtered.empty:
            return None
        return filtered

    @staticmethod
    def _overview_derivation_row_to_dict(row: pd.Series, score: float, match_type: str) -> Dict:
        return {
            "dimension": str(row.get("dimension") or ""),
            "transactional_data_table_name": str(row.get("transactional_data_table_name") or ""),
            "derivation_logic": str(row.get("derivation_logic") or "") if pd.notna(row.get("derivation_logic")) else None,
            "derivation_logic_code": str(row.get("derivation_logic_code") or "") if pd.notna(row.get("derivation_logic_code")) else None,
            "mapping_input_parameter": str(row.get("mapping_input_parameter") or "") if pd.notna(row.get("mapping_input_parameter")) else None,
            "score": score,
            "match_type": match_type,
        }

    @staticmethod
    def _overview_defined_value_row_to_dict(row: pd.Series, score: float, match_type: str) -> Dict:
        return {
            "dimension": str(row.get("dimension") or ""),
            "transactional_data_table_name": str(row.get("transactional_data_table_name") or ""),
            "defined_values": str(row.get("defined_values") or "") if pd.notna(row.get("defined_values")) else None,
            "score": score,
            "match_type": match_type,
        }

    def _suggest_overview_logic(
        self,
        transactional_table: str,
        dimension: str,
        overview_source: str,
        max_items: int = 3,
    ) -> List[Dict]:
        source_rows = self._get_overview_rows_for_source(overview_source)
        if source_rows is None or source_rows.empty:
            return []

        tbl_norm = normalize(transactional_table)
        dim_norm = normalize(dimension)

        if overview_source == "derivation":
            row_to_dict = self._overview_derivation_row_to_dict
        else:
            row_to_dict = self._overview_defined_value_row_to_dict

        exact_rows = source_rows[
            (source_rows["transactional_data_table_name"].fillna("").map(normalize) == tbl_norm)
            & (source_rows["dimension"].fillna("").map(normalize) == dim_norm)
        ]
        if not exact_rows.empty:
            return [
                row_to_dict(row, 1.0, "exact")
                for _, row in exact_rows.head(max_items).iterrows()
            ]

        dim_rows = source_rows[
            source_rows["dimension"].fillna("").map(normalize) == dim_norm
        ]
        if not dim_rows.empty:
            return [
                row_to_dict(row, 0.9, "dimension_transfer")
                for _, row in dim_rows.head(max_items).iterrows()
            ]

        unique_dims = [
            str(value).strip()
            for value in source_rows["dimension"].dropna().tolist()
            if str(value).strip()
        ]
        if not unique_dims:
            return []

        dim_emb = embedding_service.get_embedding(dim_norm)
        scored_dims = []
        seen_dim_norms: set[str] = set()
        for raw_dim in unique_dims:
            candidate_dim_norm = normalize(raw_dim)
            if not candidate_dim_norm or candidate_dim_norm in seen_dim_norms:
                continue
            seen_dim_norms.add(candidate_dim_norm)
            sim = embedding_service.cosine_similarity(
                dim_emb,
                embedding_service.get_embedding(candidate_dim_norm),
            )
            if sim >= 0.5:
                scored_dims.append((candidate_dim_norm, sim))
        scored_dims.sort(key=lambda item: item[1], reverse=True)

        suggestions: List[Dict] = []
        for candidate_dim_norm, sim in scored_dims[:3]:
            matches = source_rows[
                source_rows["dimension"].fillna("").map(normalize) == candidate_dim_norm
            ]
            for _, row in matches.iterrows():
                suggestions.append(row_to_dict(row, round(sim * 0.85, 4), "semantic"))
                if len(suggestions) >= max_items:
                    return suggestions
        return suggestions

    @staticmethod
    def _merge_ranked_suggestions(
        primary: List[Dict],
        secondary: List[Dict],
        key_fields: List[str],
        max_items: int = 3,
    ) -> List[Dict]:
        merged: Dict[tuple, Dict] = {}
        for suggestion in [*(primary or []), *(secondary or [])]:
            key = tuple(normalize(str(suggestion.get(field) or "")) for field in key_fields)
            existing = merged.get(key)
            if existing is None or float(suggestion.get("score") or 0.0) > float(existing.get("score") or 0.0):
                merged[key] = suggestion
        ranked = sorted(merged.values(), key=lambda item: float(item.get("score") or 0.0), reverse=True)
        return ranked[:max_items]

    def _mapping_table_type_confidence(self, columns: List[Dict]) -> float:
        if not columns:
            return 0.0

        top_column = max(columns, key=lambda column: column.get("column_score", 0.0))
        mapping_tables = top_column.get("mapping_tables") or []
        if not mapping_tables:
            return 0.0

        best_mt = mapping_tables[0]
        second_mt_score = mapping_tables[1].get("score", 0.0) if len(mapping_tables) > 1 else 0.0
        best_mt_score = best_mt.get("score", 0.0)
        score_gap = max(best_mt_score - second_mt_score, 0.0)
        features = best_mt.get("features") or {}

        feature_support = (
            0.24 * features.get("dimension_match", 0.0)
            + 0.18 * features.get("scope_dim_exact", 0.0)
            + 0.18 * features.get("fact_mt_value_hit_ratio", 0.0)
            + 0.12 * features.get("col_name_sim", 0.0)
            + 0.10 * features.get("dim_embedding_sim", 0.0)
            + 0.10 * features.get("col_dim_embedding_sim", 0.0)
            + 0.08 * features.get("value_overlap", 0.0)
        )
        calibrated_raw_score = min(best_mt_score * 20.0, 1.0)
        calibrated_gap = min(score_gap * 40.0, 1.0)
        column_support = _clamp01(top_column.get("column_score", 0.0))

        return round(_clamp01(
            0.10
            + 0.42 * feature_support
            + 0.18 * column_support
            + 0.18 * calibrated_raw_score
            + 0.12 * calibrated_gap
        ), 4)

    def _mapping_table_proxy_confidence(self, columns: List[Dict]) -> float:
        """Estimate MT-type confidence from column affinity before MT ranking runs."""
        if not columns:
            return 0.0

        top_column = max(columns, key=lambda column: column.get("column_score", 0.0))
        if top_column.get("is_exact_match"):
            return 1.0

        features = top_column.get("column_features") or {}
        feature_support = (
            0.34 * features.get("semantic_col_dim_sim", 0.0)
            + 0.16 * features.get("scope_col_dim_match", 0.0)
            + 0.14 * features.get("name_pattern_sim", 0.0)
            + 0.18 * features.get("value_overlap_signal", 0.0)
            + 0.18 * features.get("value_semantic_sim", 0.0)
        )
        column_support = _clamp01(top_column.get("column_score", 0.0))
        return round(_clamp01(0.08 + 0.50 * feature_support + 0.42 * column_support), 4)

    def _overview_source_evidence(
        self,
        transactional_table: str,
        dimension: str,
        overview_source: str,
        candidate_columns: Optional[List[str]] = None,
    ) -> float:
        from services.overview_catalog_service import overview_catalog_service

        overview_catalog_service.ensure_loaded()
        df = overview_catalog_service.combined_df
        if df is None or df.empty or "overview_source" not in df.columns:
            return 0.0

        if "transactional_data_table_name" not in df.columns or "dimension" not in df.columns:
            return 0.0

        source_df = df[df["overview_source"] == overview_source]
        if source_df.empty:
            return 0.0

        tbl_norm = normalize(transactional_table)
        dim_norm = normalize(dimension)
        candidate_cols_norm = {normalize(column) for column in (candidate_columns or []) if column}

        exact_rows = source_df[
            (source_df["transactional_data_table_name"].fillna("").str.lower().str.strip() == tbl_norm)
            & (source_df["dimension"].fillna("").str.lower().str.strip() == dim_norm)
        ]
        if not exact_rows.empty:
            evidence = 0.97
            if "mapping_input_parameter" in exact_rows.columns and candidate_cols_norm:
                row_cols = set().union(*[
                    self._extract_mapping_input_columns(value)
                    for value in exact_rows["mapping_input_parameter"].tolist()
                ])
                if row_cols & candidate_cols_norm:
                    evidence = 1.0
            return evidence

        same_dim_rows = source_df[
            source_df["dimension"].fillna("").str.lower().str.strip() == dim_norm
        ]
        same_table_rows = source_df[
            source_df["transactional_data_table_name"].fillna("").str.lower().str.strip() == tbl_norm
        ]

        best_semantic_same_table = max(
            (
                self._semantic_dimension_match(dim_norm, {normalize(str(value))})
                for value in same_table_rows["dimension"].dropna().tolist()
                if str(value).strip()
            ),
            default=0.0,
        )
        best_semantic_global = max(
            (
                self._semantic_dimension_match(dim_norm, {normalize(str(value))})
                for value in source_df["dimension"].dropna().tolist()
                if str(value).strip()
            ),
            default=0.0,
        )

        evidence = 0.0
        if not same_dim_rows.empty:
            evidence = max(evidence, 0.76)
        if best_semantic_same_table >= 0.5:
            evidence = max(evidence, round(0.55 + 0.30 * best_semantic_same_table, 4))
        if best_semantic_global >= 0.5:
            evidence = max(evidence, round(0.35 + 0.30 * best_semantic_global, 4))
        return _clamp01(evidence)

    def _suggestion_type_confidence(
        self,
        suggestions: List[Dict],
        suggestion_kind: str,
        candidate_columns: Optional[List[str]] = None,
    ) -> float:
        if not suggestions:
            return 0.0

        top = suggestions[0]
        match_type = top.get("match_type") or ""
        raw_score = float(top.get("score") or 0.0)

        if match_type == "exact":
            confidence = 0.98
        elif match_type == "dimension_transfer":
            confidence = 0.78
        else:
            confidence = 0.38 + 0.42 * raw_score

        if suggestion_kind == "derivation":
            if top.get("derivation_logic") or top.get("derivation_logic_code"):
                confidence += 0.05
            candidate_cols_norm = {normalize(column) for column in (candidate_columns or []) if column}
            suggestion_cols = self._extract_mapping_input_columns(top.get("mapping_input_parameter"))
            if candidate_cols_norm and suggestion_cols & candidate_cols_norm:
                confidence += 0.05
        elif suggestion_kind == "defined_value":
            if top.get("defined_values"):
                confidence += 0.05

        return round(_clamp01(confidence), 4)

    def _build_type_recommendations(
        self,
        transactional_table: str,
        dimension: str,
        columns: List[Dict],
        deriv_suggestions: List[Dict],
        dv_suggestions: List[Dict],
        mt_candidate_confidence: float,
        best_mt_score: float = 0.0,
    ) -> tuple[List[Dict], str]:
        candidate_columns = [col.get("column_name") for col in columns if col.get("column_name")]

        mt_overview_evidence = self._overview_source_evidence(
            transactional_table,
            dimension,
            "mapping_table",
            candidate_columns=candidate_columns,
        )
        deriv_overview_evidence = self._overview_source_evidence(
            transactional_table,
            dimension,
            "derivation",
            candidate_columns=candidate_columns,
        )
        dv_overview_evidence = self._overview_source_evidence(
            transactional_table,
            dimension,
            "defined_value",
            candidate_columns=candidate_columns,
        )

        deriv_suggestion_confidence = self._suggestion_type_confidence(
            deriv_suggestions,
            "derivation",
            candidate_columns=candidate_columns,
        )
        dv_suggestion_confidence = self._suggestion_type_confidence(
            dv_suggestions,
            "defined_value",
            candidate_columns=candidate_columns,
        )

        mt_score = round(_clamp01(max(
            mt_overview_evidence,
            (0.10 + 0.60 * mt_overview_evidence + 0.20 * mt_candidate_confidence)
            if (mt_overview_evidence > 0.0 or mt_candidate_confidence > 0.0) else 0.0,
            0.55 * mt_candidate_confidence,
        )), 4)
        deriv_score = round(_clamp01(max(
            deriv_overview_evidence,
            (0.10 + 0.70 * deriv_overview_evidence + 0.15 * deriv_suggestion_confidence)
            if (deriv_overview_evidence > 0.0 or deriv_suggestion_confidence > 0.0) else 0.0,
            0.85 * deriv_suggestion_confidence,
        )), 4)
        dv_score = round(_clamp01(max(
            dv_overview_evidence,
            (0.10 + 0.70 * dv_overview_evidence + 0.15 * dv_suggestion_confidence)
            if (dv_overview_evidence > 0.0 or dv_suggestion_confidence > 0.0) else 0.0,
            0.85 * dv_suggestion_confidence,
        )), 4)

        logger.info(
            "Type scoring for %s / %s -> mt=%.4f (overview=%.4f, candidate=%.4f, best_mt=%.4f), deriv=%.4f (overview=%.4f, suggestion=%.4f), dv=%.4f (overview=%.4f, suggestion=%.4f)",
            transactional_table,
            dimension,
            mt_score,
            mt_overview_evidence,
            mt_candidate_confidence,
            best_mt_score,
            deriv_score,
            deriv_overview_evidence,
            deriv_suggestion_confidence,
            dv_score,
            dv_overview_evidence,
            dv_suggestion_confidence,
        )

        all_types = [
            {"mapping_type": "mapping_table", "type_score": mt_score,
             "derivation_suggestions": None, "defined_value_suggestions": None,
             "evidence": {
                 "overview_evidence": mt_overview_evidence,
                 "candidate_confidence": mt_candidate_confidence,
                 "best_mt_score": best_mt_score,
             }},
            {"mapping_type": "derivation", "type_score": deriv_score,
             "derivation_suggestions": deriv_suggestions[:3] if deriv_suggestions else None,
             "defined_value_suggestions": None,
             "evidence": {
                 "overview_evidence": deriv_overview_evidence,
                 "suggestion_confidence": deriv_suggestion_confidence,
             }},
            {"mapping_type": "defined_value", "type_score": dv_score,
             "derivation_suggestions": None,
             "defined_value_suggestions": dv_suggestions[:3] if dv_suggestions else None,
             "evidence": {
                 "overview_evidence": dv_overview_evidence,
                 "suggestion_confidence": dv_suggestion_confidence,
             }},
        ]
        all_types.sort(key=lambda x: x["type_score"], reverse=True)
        for i, t in enumerate(all_types, 1):
            t["type_rank"] = i

        return all_types, all_types[0]["mapping_type"]

    def _build_column_candidate(
        self,
        transactional_table: str,
        column_name: str,
        dim_norm: str,
        sample_values: Optional[List[str]] = None,
        include_value_alignment: bool = True,
        include_mt_value_hits: bool = True,
    ) -> Dict:
        effective_column_samples = self._get_query_sample_values(
            transactional_table,
            column_name,
            sample_values,
        )
        col_features = self._score_column_for_dimension(
            column_name,
            dim_norm,
            frozenset(normalize(v) for v in effective_column_samples if v),
        )
        if include_value_alignment:
            col_features.update(
                self._compute_column_value_alignment(
                    effective_column_samples,
                    dim_norm,
                    include_mt_value_hits=include_mt_value_hits,
                )
            )

        return {
            "column_name": column_name,
            "column_score": round(self._score_column(col_features), 4),
            "column_rank": 1,
            "column_features": col_features,
        }

    @staticmethod
    def _exact_mt_features() -> Dict[str, float]:
        return {
            "dimension_match": 1.0,
            "scope_dim_exact": 1.0,
            "system_match": 1.0,
            "col_name_sim": 1.0,
            "token_jaccard_col": 1.0,
            "value_overlap": 1.0,
            "fact_mt_value_hit_ratio": 1.0,
            "dim_embedding_sim": 1.0,
            "col_dim_embedding_sim": 1.0,
            "neighbor_dim_support": 1.0,
            "embedding_sim": 1.0,
        }

    def _build_exact_overview_result(
        self,
        transactional_table: str,
        dimension: str,
        column_name: Optional[str] = None,
        top_columns: int = 3,
        language: str = "de",
    ) -> Optional[Dict]:
        dim_norm = normalize(dimension)
        exact_rows = self._get_exact_overview_rows(transactional_table, dimension)
        if exact_rows is None:
            return None

        if exact_rows.empty:
            return None

        rows_by_source = {
            source_name: source_rows.reset_index(drop=True)
            for source_name, source_rows in exact_rows.groupby("_overview_source_key", sort=False)
        }

        column_recommendations: List[Dict] = []
        seen_columns: set[str] = set()

        mapping_rows = rows_by_source.get("mapping_table")
        if mapping_rows is not None and not mapping_rows.empty:
            per_column_entries: Dict[str, List[Dict]] = {}
            for _, row in mapping_rows.iterrows():
                mt_name = str(row.get("fabric_table_name_map") or row.get("cid_mapping_table") or "").strip()
                if not mt_name:
                    continue
                parsed_columns = self._parse_mapping_input_columns(row.get("mapping_input_parameter"))
                if not parsed_columns and column_name:
                    parsed_columns = [column_name]
                mt_entry = {
                    "mapping_table": mt_name,
                    "dimension": str(row.get("dimension") or dimension),
                    "score": 1.0,
                    "rank": 1,
                    "features": self._exact_mt_features(),
                }
                for parsed_column in parsed_columns:
                    per_column_entries.setdefault(parsed_column, []).append(dict(mt_entry))

            for idx, (display_column, mt_entries) in enumerate(per_column_entries.items(), start=1):
                ranked_entries = []
                for rank, entry in enumerate(mt_entries, start=1):
                    entry["rank"] = rank
                    ranked_entries.append(entry)
                column_recommendations.append({
                    "column_name": display_column,
                    "column_score": 1.0,
                    "column_rank": idx,
                    "column_features": {
                        "semantic_col_dim_sim": 1.0,
                        "name_pattern_sim": 1.0,
                        "scope_col_dim_match": 1.0,
                        "value_overlap_signal": 1.0,
                        "value_semantic_sim": 1.0,
                    },
                    "mapping_tables": ranked_entries,
                    "is_exact_match": True,
                })
                seen_columns.add(normalize(display_column))

        deriv_rows = rows_by_source.get("derivation")
        deriv_suggestions = None
        if deriv_rows is not None and not deriv_rows.empty:
            deriv_suggestions = []
            for _, row in deriv_rows.iterrows():
                deriv_suggestions.append({
                    "dimension": str(row.get("dimension") or dimension),
                    "transactional_data_table_name": str(row.get("transactional_data_table_name") or transactional_table),
                    "derivation_logic": str(row.get("derivation_logic") or "") if pd.notna(row.get("derivation_logic")) else None,
                    "derivation_logic_code": str(row.get("derivation_logic_code") or "") if pd.notna(row.get("derivation_logic_code")) else None,
                    "mapping_input_parameter": str(row.get("mapping_input_parameter") or "") if pd.notna(row.get("mapping_input_parameter")) else None,
                    "score": 1.0,
                    "match_type": "exact",
                })
                for derived_col in self._parse_mapping_input_columns(row.get("mapping_input_parameter")):
                    derived_col_norm = normalize(derived_col)
                    if derived_col_norm not in seen_columns:
                        column_recommendations.append({
                            "column_name": derived_col,
                            "column_score": 1.0,
                            "column_rank": len(column_recommendations) + 1,
                            "column_features": {
                                "semantic_col_dim_sim": 1.0,
                                "name_pattern_sim": 1.0,
                                "scope_col_dim_match": 1.0,
                                "value_overlap_signal": 1.0,
                                "value_semantic_sim": 1.0,
                            },
                            "mapping_tables": [],
                            "is_exact_match": True,
                        })
                        seen_columns.add(derived_col_norm)

        dv_rows = rows_by_source.get("defined_value")
        dv_suggestions = None
        if dv_rows is not None and not dv_rows.empty:
            dv_suggestions = []
            for _, row in dv_rows.iterrows():
                dv_suggestions.append({
                    "dimension": str(row.get("dimension") or dimension),
                    "transactional_data_table_name": str(row.get("transactional_data_table_name") or transactional_table),
                    "defined_values": str(row.get("defined_values") or "") if pd.notna(row.get("defined_values")) else None,
                    "score": 1.0,
                    "match_type": "exact",
                })

        if not column_recommendations and column_name:
            column_recommendations = [{
                "column_name": column_name,
                "column_score": 1.0,
                "column_rank": 1,
                "column_features": {
                    "semantic_col_dim_sim": 1.0,
                    "name_pattern_sim": 1.0,
                    "scope_col_dim_match": 1.0,
                    "value_overlap_signal": 1.0,
                    "value_semantic_sim": 1.0,
                },
                "mapping_tables": [],
                "is_exact_match": True,
            }]

        column_recommendations = column_recommendations[:top_columns]
        for rank, column in enumerate(column_recommendations, start=1):
            column["column_rank"] = rank

        type_recommendations = [
            {
                "mapping_type": "mapping_table",
                "type_score": 1.0 if mapping_rows is not None and not mapping_rows.empty else 0.0,
                "type_rank": 0,
                "derivation_suggestions": None,
                "defined_value_suggestions": None,
            },
            {
                "mapping_type": "derivation",
                "type_score": 1.0 if deriv_suggestions else 0.0,
                "type_rank": 0,
                "derivation_suggestions": deriv_suggestions[:3] if deriv_suggestions else None,
                "defined_value_suggestions": None,
            },
            {
                "mapping_type": "defined_value",
                "type_score": 1.0 if dv_suggestions else 0.0,
                "type_rank": 0,
                "derivation_suggestions": None,
                "defined_value_suggestions": dv_suggestions[:3] if dv_suggestions else None,
            },
        ]
        type_recommendations.sort(key=lambda item: item["type_score"], reverse=True)
        for rank, type_rec in enumerate(type_recommendations, start=1):
            type_rec["type_rank"] = rank

        explanation = (
            "BEGRUENDUNG: Die Kombination liegt bereits als exakter Overview-Eintrag vor; deshalb wird das Ergebnis direkt aus dem operativen Katalog uebernommen und nicht neu gerankt. "
            "KONTEXT: Fuer diese Tabellen-/Dimensionskombination existiert bereits ein bekannter Zuordnungspfad, daher wird der ML-Pfad bewusst uebersprungen."
            if language == "de"
            else "BEGRUENDUNG: This combination already exists as an exact overview entry, so the result is taken directly from the operational catalog instead of being ranked again. "
            "KONTEXT: A known assignment path already exists for this table-dimension combination, so the ML ranking path is intentionally skipped."
        )

        return {
            "column_recommendations": column_recommendations,
            "type_recommendations": type_recommendations,
            "dimension_is_new": dim_norm not in self._all_dimensions,
            "explanation": explanation,
            "primary_type": type_recommendations[0]["mapping_type"],
        }

    def _discover_columns(
        self,
        transactional_table: str,
        dimension: str,
        sample_values: Optional[List[str]] = None,
        top_n: int = 3,
        include_value_rerank: bool = True,
    ) -> List[Dict]:
        """
        Discover which columns of a transactional table best match a dimension.

        Two-pass scoring:
          Pass 1: Fast features (semantic name, name pattern, scope match) for all columns
          Pass 2: Re-rank top candidates using sampled column values and
              value overlap against semantically matching MT candidates
        """
        from services.overview_catalog_service import overview_catalog_service

        try:
            columns = overview_catalog_service.get_fact_table_columns(transactional_table)
        except Exception as exc:
            logger.warning(
                "Column discovery could not load live schema for table '%s': %s",
                transactional_table,
                exc,
            )
            columns = []

        filtered = [c for c in columns if not c.startswith("cid_")]
        if not filtered:
            logger.warning("No columns found for table '%s'.", transactional_table)
            return []

        dim_norm = dimension.lower().strip()
        sample_norm: frozenset = frozenset(
            normalize(v) for v in (sample_values or []) if v
        )

        # ── Pass 1: Fast features (no Fabric I/O) ──
        scored = []
        for col in filtered:
            feats = self._score_column_for_dimension(col, dim_norm, sample_norm)
            scored.append({
                "column_name": col,
                "column_score": round(self._score_column(feats), 4),
                "column_features": feats,
            })

        scored.sort(key=lambda r: r["column_score"], reverse=True)
        # Take more candidates than needed for re-ranking margin
        candidates = scored[:max(top_n, 10)]

        if not include_value_rerank:
            top = candidates[:top_n]
            for i, r in enumerate(top, 1):
                r["column_rank"] = i
            return top

        # ── Pass 2: value-aware reranking for the most promising candidates ──
        dim_emb = embedding_service.get_embedding(dim_norm)
        for candidate in candidates:
            column_samples = self._get_query_sample_values(
                transactional_table,
                candidate["column_name"],
                None,
                limit=50,
                timeout_sec=12,
            )
            value_features = self._compute_column_value_alignment(
                column_samples,
                dim_norm,
                dim_emb,
            )
            candidate["column_features"].update(value_features)
            candidate["column_score"] = round(
                self._score_column(candidate["column_features"]), 4
            )

        candidates.sort(key=lambda r: r["column_score"], reverse=True)
        top = candidates[:top_n]
        for i, r in enumerate(top, 1):
            r["column_rank"] = i
        return top

    # ── Value Feature Helpers ────────────────────────────────────────────

    def _get_column_samples(
        self,
        table_name: str,
        columns: List[str],
        limit: int = 50,
        timeout_sec: int = settings.FABRIC_SAMPLE_TIMEOUT_SEC,
    ) -> Dict[str, List[str]]:
        """Read sample values for columns from Fabric. Results cached per table.

        Uses a background thread with a hard timeout to prevent hanging and
        causing Kong 502s when the Engines Lakehouse is slow or unreachable.
        """
        if table_name not in self._table_samples_cache:
            def _read() -> Dict[str, List[str]]:
                from services.fabric_client import fabric_client
                df = fabric_client.read_delta_table(
                    table_name,
                    workspace=settings.FABRIC_ENGINES_WORKSPACE,
                    lakehouse=settings.FABRIC_ENGINES_LAKEHOUSE,
                )
                if len(df) > 5000:
                    df = df.head(5000)
                s: Dict[str, List[str]] = {}
                for col in df.columns:
                    vals = df[col].dropna().astype(str).unique().tolist()[:limit]
                    s[col] = vals
                return s

            # Use executor WITHOUT the `with` context manager to avoid
            # executor.shutdown(wait=True) blocking on __exit__ even after a
            # TimeoutError — that would negate the timeout entirely.
            _executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future = _executor.submit(_read)
                samples = future.result(timeout=timeout_sec)
                self._table_samples_cache[table_name] = samples
                logger.info("Cached %d column samples for table '%s'.", len(samples), table_name)
            except concurrent.futures.TimeoutError:
                logger.warning(
                    "Fabric read timeout (%ds) for table '%s' — value features skipped.",
                    timeout_sec, table_name,
                )
                self._table_samples_cache[table_name] = {}
            except Exception as exc:
                logger.warning("Failed to read samples for '%s': %s", table_name, exc)
                self._table_samples_cache[table_name] = {}
            finally:
                # Don't wait for the background thread — let it finish on its own.
                _executor.shutdown(wait=False)

        cached = self._table_samples_cache.get(table_name, {})
        return {col: cached.get(col, []) for col in columns}

    def _get_query_sample_values(
        self,
        transactional_table: str,
        column_name: str,
        sample_values: Optional[List[str]],
        limit: int = 50,
        timeout_sec: int = settings.FABRIC_SAMPLE_TIMEOUT_SEC,
    ) -> List[str]:
        """Return provided sample values or load the same fast fact-column sample used by the UI."""
        if sample_values:
            return list(sample_values[:limit])

        cache_key = (transactional_table, column_name)
        if cache_key in self._query_sample_cache:
            return list(self._query_sample_cache[cache_key])

        def _read() -> List[str]:
            from services.fabric_client import fabric_client

            return fabric_client.read_column_values_sampled(
                transactional_table,
                column_name,
                max_values=limit,
                workspace=settings.FABRIC_ENGINES_WORKSPACE,
                lakehouse=settings.FABRIC_ENGINES_LAKEHOUSE,
            )

        _executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            future = _executor.submit(_read)
            values = list(future.result(timeout=timeout_sec))
            self._query_sample_cache[cache_key] = values
            logger.info(
                "Loaded %d sampled fact values for %s.%s.",
                len(values),
                transactional_table,
                column_name,
            )
            return values
        except concurrent.futures.TimeoutError:
            logger.warning(
                "Timed out after %ds while loading sampled fact values for %s.%s.",
                timeout_sec,
                transactional_table,
                column_name,
            )
            self._query_sample_cache[cache_key] = []
            return []
        except Exception as exc:
            logger.warning(
                "Could not load sampled fact values for %s.%s: %s",
                transactional_table,
                column_name,
                exc,
            )
            self._query_sample_cache[cache_key] = []
            return []
        finally:
            _executor.shutdown(wait=False)

    def _get_mt_candidate_values(self, mt_name: str) -> frozenset:
        """Read all relevant values from the mapping table for hit-ratio comparison."""
        if mt_name in self._mt_candidate_values_cache:
            return self._mt_candidate_values_cache[mt_name]

        if mt_name not in self._mt_index:
            self._mt_candidate_values_cache[mt_name] = frozenset()
            return self._mt_candidate_values_cache[mt_name]

        try:
            from services.fabric_client import fabric_client

            df = fabric_client.read_delta_table(
                mt_name,
                workspace=settings.FABRIC_WORKSPACE_NAME,
                lakehouse=settings.FABRIC_LAKEHOUSE,
            )
            candidate_columns = [
                col for col in df.columns if any(token in col.lower() for token in ["source", "from", "input", "wert", "value", "key"])
            ]
            effective_columns = candidate_columns or list(df.columns)
            values = set()
            for column in effective_columns:
                values.update(
                    normalize(value)
                    for value in df[column].dropna().astype(str).tolist()
                    if str(value).strip()
                )
            result = frozenset(values)
            self._mt_candidate_values_cache[mt_name] = result
            logger.info(
                "Cached %d normalized MT candidate values for '%s' from %d columns.",
                len(result),
                mt_name,
                len(effective_columns),
            )
            return result
        except Exception as exc:
            logger.warning("Failed to read MT candidate values for '%s': %s", mt_name, exc)
            self._mt_candidate_values_cache[mt_name] = frozenset()
            return self._mt_candidate_values_cache[mt_name]

    @staticmethod
    def _compute_value_semantic_sim(
        sample_values: List[str],
        dim_emb: List[float],
    ) -> float:
        """Embed a representative sample of column values and compare to dimension.

        Joins the top-30 distinct values into a single string, embeds it,
        and computes cosine similarity against the dimension embedding.
        """
        if not sample_values:
            return 0.0
        representative = ", ".join(str(v) for v in sample_values[:30])
        value_emb = embedding_service.get_embedding(representative)
        return max(0.0, embedding_service.cosine_similarity(value_emb, dim_emb))

    def _compute_value_overlap(
        self,
        sample_values_norm: frozenset,
        dim_norm: str,
    ) -> float:
        """Compute max Jaccard overlap between sample values and MT observations."""
        from services.model_service import model_service
        if not sample_values_norm:
            return 0.0
        best = 0.0
        for mt, entry in self._mt_index.items():
            dim_sim = self._semantic_dimension_match(dim_norm, entry["dimensions"])
            if dim_sim < 0.5:
                continue
            mt_obs = model_service.mt_source_values.get(normalize(mt), frozenset())
            if mt_obs:
                overlap = float(_jaccard(sample_values_norm, mt_obs))
                best = max(best, overlap * dim_sim)
        return best

    # ── Scoring ──────────────────────────────────────────────────────────

    def _compute_features(
        self,
        mt: str,
        entry: Dict,
        dim_norm: str,
        col_norm: str,
        col_tokens: set,
        col_embedding: List[float],
        tbl_norm: str,
        tbl_tokens: set,
        sample_values_norm: frozenset,
        dim_emb: Optional[List[float]] = None,
        col_dim_emb: Optional[List[float]] = None,
        load_mt_candidate_values: bool = True,
    ) -> Dict[str, float]:
        """Compute all scope-selection features for a (query column, candidate MT) pair."""
        # 1. dimension_match: semantic similarity (exact catalog match = 1.0)
        dimension_match = entry.get("_dimension_match", 0.0)

        # 2. scope_dim_exact: scope catalog has an explicit (MT, dimension) entry
        scope_dim_exact = 1.0 if dim_norm in entry.get("dimensions", set()) else 0.0

        # 3. system_match: any system_hint is a substring of the transactional table name
        system_match = 1.0 if any(
            hint in tbl_norm for hint in entry["system_hints"] if hint
        ) else 0.0

        # 4. col_name_sim: max Levenshtein(query_col, source_column_names of this MT in scope catalog)
        col_name_sim = max(
            (_lev_sim(col_norm, sc) for sc in entry["col_norms"]),
            default=0.0,
        )

        # 5. token_jaccard_col
        token_jaccard_col = max(
            (_jaccard(col_tokens, st) for st in entry["col_tokens"] if st),
            default=0.0,
        )

        # 6. value_overlap: Jaccard(query sample_values, MT's observed source_values)
        from services.model_service import model_service
        mt_obs = model_service.mt_source_values.get(normalize(mt), frozenset())
        value_overlap = float(_jaccard(sample_values_norm, mt_obs)) if mt_obs else 0.0

        # 7. fact_mt_value_hit_ratio: share of sampled fact/query values found in candidate MT values.
        mt_candidate_values = (
            self._get_mt_candidate_values(mt)
            if load_mt_candidate_values and sample_values_norm
            else frozenset()
        )
        fact_mt_value_hit_ratio = _left_hit_ratio(sample_values_norm, mt_candidate_values)

        # 8. dim_embedding_sim: cosine sim(embed(dimension), embed(MT-name))
        mt_name_emb = entry.get("mt_name_emb")
        if mt_name_emb is not None and dim_emb is not None:
            dim_embedding_sim = max(0.0, embedding_service.cosine_similarity(dim_emb, mt_name_emb))
        else:
            dim_embedding_sim = 0.0

        # 9. col_dim_embedding_sim: cosine sim(embed("col:{col}\ndim:{dim}"), embed(MT-name))
        if mt_name_emb is not None and col_dim_emb is not None:
            col_dim_embedding_sim = max(0.0, embedding_service.cosine_similarity(col_dim_emb, mt_name_emb))
        else:
            col_dim_embedding_sim = 0.0

        # 10. neighbor_dim_support: fraction of OTHER columns in same transactional table
        # that have also been observed mapping to the same dimension as this MT candidate.
        # Signals: "do other columns in this table tend to need mappings for this dimension?"
        from services.model_service import model_service
        candidate_dim = normalize(entry.get("dimension", "")) or dim_norm
        tbl_data = model_service.tbl_dim_cols.get(tbl_norm, {})
        neighbor_cols = tbl_data.get(candidate_dim, frozenset()) - {col_norm}
        all_tbl_cols = frozenset(c for s in tbl_data.values() for c in s) - {col_norm}
        neighbor_dim_support = len(neighbor_cols) / len(all_tbl_cols) if all_tbl_cols else 0.0

        # embedding_sim: col name vs MT source col names (retained for diagnostics/fallback)
        embedding_sim = max(
            (embedding_service.cosine_similarity(col_embedding, ce) for ce in entry["col_embeddings"]),
            default=0.0,
        )

        return {
            "dimension_match": dimension_match,
            "scope_dim_exact": scope_dim_exact,
            "system_match": system_match,
            "col_name_sim": col_name_sim,
            "token_jaccard_col": token_jaccard_col,
            "value_overlap": value_overlap,
            "fact_mt_value_hit_ratio": round(fact_mt_value_hit_ratio, 4),
            "dim_embedding_sim": dim_embedding_sim,
            "col_dim_embedding_sim": col_dim_embedding_sim,
            "neighbor_dim_support": round(neighbor_dim_support, 4),
            "embedding_sim": max(0.0, embedding_sim),
        }

    def _score_features(self, features: Dict[str, float], dimension_similarity: float = 0.0) -> float:
        """
        Score features via GBT model or weighted sum fallback.

        GBT scope-selection model (trained on up to 10 features, Sec. 4.2):
          Uses model_service.mt_input_cols (from VectorAssembler metadata) to
          select and order features for the loaded model version — this ensures
          old 6-feature models and new 9-feature models both work correctly.
          final = GBT_score

        Fallback (no model loaded):
          final = weighted_sum as defined in _WEIGHTS
        """
        from services.model_service import model_service, _gbt_predict_proba

        if model_service.mt_inference_enabled():
            gbt_features = dict(features)
            # Override dimension_match with semantic threshold for GBT input
            gbt_features["dimension_match"] = 1.0 if dimension_similarity >= 0.8 else 0.0
            gbt_features["scope_dim_exact"] = 1.0 if dimension_similarity >= 1.0 else features.get("scope_dim_exact", 0.0)
            # Use feature columns from the loaded model (version-safe) —
            # falls back to first 6 GBT features for old models without mt_input_cols
            active_cols = model_service.mt_input_cols or MT_GBT_FEATURE_COLUMNS[:6]
            feature_vec = [gbt_features.get(c, 0.0) for c in active_cols]
            return _gbt_predict_proba(model_service.mt_trees, feature_vec)
        # Fallback: weighted sum
        return sum(_WEIGHTS.get(k, 0.0) * features.get(k, 0.0) for k in _WEIGHTS)

    @staticmethod
    def _interpretable_mt_support_score(features: Dict[str, float]) -> float:
        """Deterministic support score aligned with visible MT match evidence.

        This score is used as a blend component beside the trained GBT score so
        that value hits and direct name/dimension matches influence the final
        ranking more strongly and more transparently.
        """
        return _clamp01(
            sum(
                _INTERPRETABLE_MT_SUPPORT_WEIGHTS.get(name, 0.0) * float(features.get(name, 0.0))
                for name in _INTERPRETABLE_MT_SUPPORT_WEIGHTS
            )
        )

    # ── Public API ──────────────────────────────────────────────────────

    def recommend(
        self,
        transactional_table: str,
        column_name: str,
        dimension: str,
        sample_values: Optional[List[str]] = None,
        top_n: int = 5,
    ) -> List[Dict]:
        """
        Return top-N MT recommendations for the given (table, column, dimension).
        Each result dict has: mapping_table, dimension, score, rank, features.
        """
        if not self._is_initialized:
            logger.warning("ScopeRecommenderService not initialized — re-trying startup …")
            self.startup()
            if not self._is_initialized:
                return []

        # Pre-process query inputs
        col_norm = normalize(column_name)
        col_tokens = set(tokenize(col_norm))
        col_embedding = embedding_service.get_embedding(col_norm)
        tbl_norm = normalize(transactional_table)
        tbl_tokens = set(tokenize(tbl_norm))
        dim_norm = dimension.lower().strip()

        effective_sample_values = self._get_query_sample_values(
            transactional_table,
            column_name,
            sample_values,
        )
        sample_values_norm: frozenset = frozenset(
            normalize(v) for v in effective_sample_values if v
        )

        # Pre-compute shared embeddings once per query (used across all MT candidates)
        dim_emb = embedding_service.get_embedding(dim_norm)
        col_dim_text = f"col: {col_norm}\ndim: {dim_norm}"
        col_dim_emb = embedding_service.get_embedding(col_dim_text)

        preliminary_results = []
        for mt, entry in self._mt_index.items():
            # Semantic dimension match (replaces binary)
            dim_sim = self._semantic_dimension_match(dim_norm, entry["dimensions"])
            entry["_dimension_match"] = dim_sim

            features = self._compute_features(
                mt, entry, dim_norm, col_norm, col_tokens, col_embedding,
                tbl_norm, tbl_tokens, sample_values_norm, dim_emb, col_dim_emb,
                load_mt_candidate_values=False,
            )
            model_score = self._score_features(features, dimension_similarity=dim_sim)
            support_score = self._interpretable_mt_support_score(features)
            score = 0.80 * model_score + 0.20 * support_score
            preliminary_results.append({
                "mapping_table": mt,
                "dimension": next(iter(entry["dimensions"]), ""),
                "score": round(score, 4),
                "features": {**features, "support_score": round(support_score, 4), "model_score": round(model_score, 4)},
            })

        preliminary_results.sort(key=lambda r: r["score"], reverse=True)

        if not sample_values_norm:
            top = preliminary_results[:top_n]
            for i, r in enumerate(top, 1):
                r["rank"] = i
            return top

        shortlist_size = min(len(preliminary_results), max(top_n * 4, 12))
        refined_results = []
        for candidate in preliminary_results[:shortlist_size]:
            mt = candidate["mapping_table"]
            entry = self._mt_index[mt]
            dim_sim = entry.get("_dimension_match", 0.0)
            features = self._compute_features(
                mt, entry, dim_norm, col_norm, col_tokens, col_embedding,
                tbl_norm, tbl_tokens, sample_values_norm, dim_emb, col_dim_emb,
                load_mt_candidate_values=True,
            )
            model_score = self._score_features(features, dimension_similarity=dim_sim)
            support_score = self._interpretable_mt_support_score(features)
            score = 0.55 * model_score + 0.45 * support_score
            refined_results.append({
                "mapping_table": mt,
                "dimension": next(iter(entry["dimensions"]), ""),
                "score": round(score, 4),
                "features": {**features, "support_score": round(support_score, 4), "model_score": round(model_score, 4)},
            })

        refined_results.sort(key=lambda r: r["score"], reverse=True)
        top = refined_results[:top_n]
        for i, r in enumerate(top, 1):
            r["rank"] = i
        return top

    def generate_explanation(
        self,
        recommendation: Dict,
        column_name: str,
        dimension: str,
        language: str = "de",
    ) -> str:
        """Generate a short LLM explanation for the top recommendation in the requested language."""
        if not settings.NEXUS_ONEAPI_KEY:
            return ""

        try:
            from openai import AzureOpenAI
            client = AzureOpenAI(
                api_key=settings.NEXUS_ONEAPI_KEY,
                azure_endpoint=settings.NEXUS_OPENAI_ENDPOINT,
                api_version=settings.NEXUS_OPENAI_API_VERSION,
                timeout=settings.OPENAI_CLIENT_TIMEOUT_SEC,
                max_retries=1,
            )
        except Exception:
            return ""

        mt = recommendation["mapping_table"]
        score = recommendation["score"]
        feats = recommendation["features"]
        language = "en" if str(language or "de").lower().startswith("en") else "de"

        if language == "en":
            system_msg = (
                "You are an SAP data integration advisor. "
                "Your explanations are for ERP domain experts, not developers. "
                "Always answer in English. Do not mention numeric scores. "
                "Structure the answer as exactly 3 short bullet points:\n"
                "- Why this mapping table is the best functional fit\n"
                "- What role the source column plays in the recommendation\n"
                "- What should be checked during implementation (validation, exceptions, or edge cases)"
            )
            user_msg = (
                f"Mapping table: {mt}\n"
                f"Source column: {column_name}\n"
                f"Dimension: {dimension}\n"
                f"Dimension match: {'high' if feats.get('dimension_match', 0.0) >= 0.8 else 'medium' if feats.get('dimension_match', 0.0) >= 0.5 else 'low'}\n"
                f"Column similarity: {'high' if feats.get('col_name_sim', 0.0) >= 0.7 else 'medium' if feats.get('col_name_sim', 0.0) >= 0.4 else 'low'}\n"
                f"Overall assessment: {'very good' if score >= 0.8 else 'good' if score >= 0.5 else 'moderate'}\n"
                "Create the 3 bullet points now."
            )
        else:
            system_msg = (
                "Du bist ein Berater fuer SAP-Datenintegration. "
                "Deine Erklaerungen richten sich an Fachexperten mit ERP-Wissen, nicht an Entwickler. "
                "Antworte immer auf Deutsch. Nenne keine numerischen Scores. "
                "Strukturiere die Antwort als exakt 3 kurze Stichpunkte (Bullet-Liste mit -):\n"
                "- Warum diese Mapping-Tabelle fachlich passt\n"
                "- Welche Rolle die Quellspalte dabei spielt\n"
                "- Was bei der Umsetzung zu beachten ist (Validierung, Ausnahmen o.ae.)"
            )
            user_msg = (
                f"Mapping-Tabelle: {mt}\n"
                f"Quellspalte: {column_name}\n"
                f"Dimension: {dimension}\n"
                f"Dimensionsuebereinstimmung: {'hoch' if feats.get('dimension_match', 0.0) >= 0.8 else 'mittel' if feats.get('dimension_match', 0.0) >= 0.5 else 'gering'}\n"
                f"Spaltenaehnlichkeit: {'hoch' if feats.get('col_name_sim', 0.0) >= 0.7 else 'mittel' if feats.get('col_name_sim', 0.0) >= 0.4 else 'gering'}\n"
                f"Gesamtbewertung: {'sehr gut' if score >= 0.8 else 'gut' if score >= 0.5 else 'maessig'}\n"
                "Erstelle jetzt die 3 Stichpunkte."
            )

        try:
            resp = client.chat.completions.create(
                model=settings.OPENAI_CHAT_MODEL,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
            )
            finish = getattr(resp.choices[0], "finish_reason", None) if resp.choices else None
            content = (resp.choices[0].message.content or "") if resp.choices else ""
            reasoning = getattr(resp.choices[0].message, "reasoning_content", None) or "" if resp.choices else ""
            result_text = content or reasoning
            if result_text:
                return result_text.strip()
            if finish in ("stop", "length"):
                return ""
            return ""
        except Exception as exc:
            logger.warning("LLM explanation failed: %s", exc, exc_info=True)
            return ""

    # ── Dual-Level Mapping Recommendation (Sec. 4.2) ─────────────────

    def recommend_mapping(
        self,
        transactional_table: str,
        dimension: str,
        column_name: Optional[str] = None,
        sample_values: Optional[List[str]] = None,
        top_columns: int = 3,
        top_tables: int = 5,
        language: str = "de",
    ) -> Dict:
        """
        Unified recommendation:
          Level 1 — discover best source columns (if column_name not provided)
                    with 2-pass scoring (fast features + value embeddings)
          Level 2 — recommend best MTs for each column
                                        Type    — compare mapping_table, derivation, defined_value using overview evidence

        Returns dict with: column_recommendations, type_recommendations,
                           dimension_is_new, explanation.
        """
        if not self._is_initialized:
            self.startup()
            if not self._is_initialized:
                return {
                    "column_recommendations": [],
                    "type_recommendations": [],
                    "dimension_is_new": False,
                }

        dim_norm = dimension.lower().strip()
        dimension_is_new = dim_norm not in self._all_dimensions

        exact_overview_result = self._build_exact_overview_result(
            transactional_table,
            dimension,
            column_name=column_name,
            top_columns=top_columns,
            language=language,
        )
        if exact_overview_result is not None:
            logger.info(
                "Exact overview match found for %s / %s -> primary_type=%s. Skipping ML recommendation path.",
                transactional_table,
                dimension,
                exact_overview_result.get("primary_type"),
            )
            return exact_overview_result

        from services.model_service import model_service

        deriv_suggestions = self._merge_ranked_suggestions(
            self._suggest_overview_logic(transactional_table, dimension, "derivation"),
            model_service.suggest_derivation(transactional_table, dimension),
            key_fields=["transactional_data_table_name", "dimension", "derivation_logic", "derivation_logic_code", "mapping_input_parameter"],
        )
        dv_suggestions = self._merge_ranked_suggestions(
            self._suggest_overview_logic(transactional_table, dimension, "defined_value"),
            model_service.suggest_defined_value(transactional_table, dimension),
            key_fields=["transactional_data_table_name", "dimension", "defined_values"],
        )

        if column_name:
            columns = [self._build_column_candidate(
                transactional_table,
                column_name,
                dim_norm,
                sample_values=sample_values,
                include_value_alignment=True,
                include_mt_value_hits=False,
            )]
        else:
            known = self._lookup_known_columns(transactional_table, dim_norm, max_cols=top_columns)
            if known is not None:
                columns = known
            else:
                columns = self._discover_columns(
                    transactional_table,
                    dimension,
                    sample_values,
                    top_n=top_columns,
                    include_value_rerank=False,
                )

        type_recommendations, primary_type = self._build_type_recommendations(
            transactional_table,
            dimension,
            columns,
            deriv_suggestions,
            dv_suggestions,
            mt_candidate_confidence=self._mapping_table_proxy_confidence(columns),
            best_mt_score=0.0,
        )

        if primary_type != "mapping_table":
            explanation = self._generate_type_aware_mapping_explanation(
                transactional_table,
                columns,
                dimension,
                dimension_is_new,
                type_recommendations,
                primary_type,
                language=language,
            )
            return {
                "column_recommendations": columns,
                "type_recommendations": type_recommendations,
                "dimension_is_new": dimension_is_new,
                "explanation": explanation,
                "primary_type": primary_type,
            }

        if column_name:
            columns = [self._build_column_candidate(
                transactional_table,
                column_name,
                dim_norm,
                sample_values=sample_values,
                include_value_alignment=True,
                include_mt_value_hits=True,
            )]
        elif not any(col.get("is_exact_match") for col in columns):
            columns = self._discover_columns(
                transactional_table,
                dimension,
                sample_values,
                top_n=top_columns,
                include_value_rerank=True,
            )

        for col_rec in columns:
            mt_results = self.recommend(
                transactional_table=transactional_table,
                column_name=col_rec["column_name"],
                dimension=dimension,
                sample_values=sample_values,
                top_n=top_tables,
            )
            col_rec["mapping_tables"] = mt_results

        best_mt_score = max(
            (mt["score"] for col in columns for mt in col.get("mapping_tables", [])),
            default=0.0,
        )
        type_recommendations, primary_type = self._build_type_recommendations(
            transactional_table,
            dimension,
            columns,
            deriv_suggestions,
            dv_suggestions,
            mt_candidate_confidence=self._mapping_table_type_confidence(columns),
            best_mt_score=best_mt_score,
        )

        # ── Explanation for the overall top-1 result ──
        explanation = self._generate_type_aware_mapping_explanation(
            transactional_table,
            columns,
            dimension,
            dimension_is_new,
            type_recommendations,
            primary_type,
            language=language,
        )

        return {
            "column_recommendations": columns,
            "type_recommendations": type_recommendations,
            "dimension_is_new": dimension_is_new,
            "explanation": explanation,
            "primary_type": primary_type,
        }

    def _top_non_mt_explanation_item(
        self,
        primary_type: str,
        type_recommendations: List[Dict],
    ) -> Dict:
        for recommendation in sorted(type_recommendations or [], key=lambda item: item.get("type_rank", 99)):
            if recommendation.get("mapping_type") != primary_type:
                continue
            if primary_type == "derivation":
                items = recommendation.get("derivation_suggestions") or []
                return items[0] if items else {}
            if primary_type == "defined_value":
                items = recommendation.get("defined_value_suggestions") or []
                return items[0] if items else {}
        return {}

    def _has_useful_mapping_explanation_evidence(
        self,
        columns: List[Dict],
        type_recommendations: List[Dict],
        primary_type: str,
    ) -> bool:
        if not type_recommendations:
            return False

        top_type = next(
            (rec for rec in type_recommendations if rec.get("mapping_type") == primary_type),
            {},
        )
        top_type_score = float(top_type.get("type_score", 0.0) or 0.0)
        top_type_evidence = top_type.get("evidence") or {}
        has_type_evidence = any(float(top_type_evidence.get(key, 0.0) or 0.0) > 0.0 for key in top_type_evidence)

        if primary_type == "mapping_table":
            if not columns:
                return False
            top_col = columns[0] or {}
            top_mt_list = top_col.get("mapping_tables") or []
            if not top_mt_list:
                return False
            top_mt = top_mt_list[0] or {}
            return bool(top_col.get("column_features") or top_mt.get("features") or has_type_evidence or top_type_score > 0.0)

        top_item = self._top_non_mt_explanation_item(primary_type, type_recommendations)
        if not top_item:
            return bool(has_type_evidence or top_type_score > 0.0)

        if primary_type == "derivation":
            return bool(
                top_item.get("derivation_logic")
                or top_item.get("derivation_logic_code")
                or top_item.get("match_type")
                or top_item.get("transactional_data_table_name")
                or has_type_evidence
                or top_type_score > 0.0
            )

        return bool(
            top_item.get("defined_values")
            or top_item.get("match_type")
            or top_item.get("transactional_data_table_name")
            or has_type_evidence
            or top_type_score > 0.0
        )

    def _build_non_mt_mapping_explanation_fallback(
        self,
        transactional_table: str,
        columns: List[Dict],
        dimension: str,
        type_recommendations: List[Dict],
        primary_type: str,
        language: str = "de",
    ) -> str:
        ranked_types = sorted(type_recommendations or [], key=lambda item: item.get("type_rank", 99))
        primary_type_rec = next((rec for rec in ranked_types if rec.get("mapping_type") == primary_type), {})
        runner_up = next((rec for rec in ranked_types if rec.get("mapping_type") != primary_type), {})
        top_item = self._top_non_mt_explanation_item(primary_type, type_recommendations)
        top_col = columns[0] if columns else {}
        source_column = str(top_col.get("column_name") or "")
        column_exact = bool(top_col.get("is_exact_match"))
        match_type = str(top_item.get("match_type") or "semantic")
        runner_up_type = str(runner_up.get("mapping_type") or "")
        runner_up_phrase = f" gegen {runner_up_type}" if runner_up_type and language != "en" else f" against {runner_up_type}" if runner_up_type else ""

        if primary_type == "derivation":
            logic_label = str(top_item.get("derivation_logic") or top_item.get("derivation_logic_code") or "eine passende Ableitungslogik")
            if language == "en":
                reason = (
                    f"BEGRUENDUNG: For table {transactional_table} and dimension {dimension}, the type decision favored derivation{runner_up_phrase}; the strongest available artifact was {logic_label} with match type {match_type}."
                )
                context = (
                    f"KONTEXT: The explanation is based on available type evidence and the ranked derivation suggestion"
                    + (f" for source column {source_column}" if source_column else "")
                    + ("; the source column was treated as an exact dimension match." if column_exact else ".")
                )
                return f"{reason} {context}"

            reason = (
                f"BEGRUENDUNG: Fuer Tabelle {transactional_table} und Dimension {dimension} wurde der Typ Derivation{runner_up_phrase} bevorzugt; als staerkstes verfuegbares Artefakt lag {logic_label} mit Match-Typ {match_type} vorne."
            )
            context = (
                f"KONTEXT: Die Erklaerung stuetzt sich auf die vorhandene Typ-Evidenz und den bestplatzierten Derivation-Vorschlag"
                + (f" fuer die Quellspalte {source_column}" if source_column else "")
                + ("; die Quellspalte wurde dabei als exakter Dimensions-Treffer erkannt." if column_exact else ".")
            )
            return f"{reason} {context}"

        defined_values = str(top_item.get("defined_values") or "einen passenden Fixed-Value-Eintrag")
        if language == "en":
            reason = (
                f"BEGRUENDUNG: For table {transactional_table} and dimension {dimension}, the type decision favored defined value{runner_up_phrase}; the strongest available artifact was {defined_values} with match type {match_type}."
            )
            context = (
                f"KONTEXT: The explanation is based on available type evidence and the ranked fixed-value suggestion"
                + (f" for source column {source_column}" if source_column else "")
                + ("; the source column was treated as an exact dimension match." if column_exact else ".")
            )
            return f"{reason} {context}"

        reason = (
            f"BEGRUENDUNG: Fuer Tabelle {transactional_table} und Dimension {dimension} wurde der Typ Defined Value{runner_up_phrase} bevorzugt; als staerkstes verfuegbares Artefakt lag {defined_values} mit Match-Typ {match_type} vorne."
        )
        context = (
            f"KONTEXT: Die Erklaerung stuetzt sich auf die vorhandene Typ-Evidenz und den bestplatzierten Fixed-Value-Vorschlag"
            + (f" fuer die Quellspalte {source_column}" if source_column else "")
            + ("; die Quellspalte wurde dabei als exakter Dimensions-Treffer erkannt." if column_exact else ".")
        )
        return f"{reason} {context}"

    def _generate_non_mt_mapping_explanation(
        self,
        transactional_table: str,
        columns: List[Dict],
        dimension: str,
        type_recommendations: List[Dict],
        primary_type: str,
        language: str = "de",
    ) -> str:
        fallback = self._build_non_mt_mapping_explanation_fallback(
            transactional_table,
            columns,
            dimension,
            type_recommendations,
            primary_type,
            language=language,
        )

        if not settings.NEXUS_ONEAPI_KEY:
            return fallback

        ranked_types = sorted(type_recommendations or [], key=lambda item: item.get("type_rank", 99))
        primary_type_rec = next((rec for rec in ranked_types if rec.get("mapping_type") == primary_type), {})
        runner_up = next((rec for rec in ranked_types if rec.get("mapping_type") != primary_type), {})
        top_item = self._top_non_mt_explanation_item(primary_type, type_recommendations)
        top_col = columns[0] if columns else {}
        top_col_features = top_col.get("column_features") or {}

        context_lines = [
            f"transactional_table={transactional_table}",
            f"dimension={dimension}",
            f"source_column={top_col.get('column_name') or 'n/a'}",
            f"column_rank={int(top_col.get('column_rank', 1) or 1)}",
            f"column_exact_match={'yes' if top_col.get('is_exact_match') else 'no'}",
            f"column_score={float(top_col.get('column_score', 0.0) or 0.0):.4f}",
            f"column_signals={'; '.join(f'{name}={float(value):.4f}' for name, value in top_col_features.items()) or 'n/a'}",
            f"primary_type={primary_type}",
            f"primary_type_score={float(primary_type_rec.get('type_score', 0.0) or 0.0):.4f}",
            f"primary_type_evidence={primary_type_rec.get('evidence') or {}}",
            f"runner_up_type={runner_up.get('mapping_type', 'none')}",
            f"runner_up_score={float(runner_up.get('type_score', 0.0) or 0.0):.4f}",
            f"runner_up_evidence={runner_up.get('evidence') or {}}",
            f"artifact_table={top_item.get('transactional_data_table_name') or 'n/a'}",
            f"match_type={top_item.get('match_type') or 'n/a'}",
            f"derivation_logic={top_item.get('derivation_logic') or top_item.get('derivation_logic_code') or 'n/a'}",
            f"defined_values={top_item.get('defined_values') or 'n/a'}",
        ]

        try:
            from openai import AzureOpenAI

            client = AzureOpenAI(
                api_key=settings.NEXUS_ONEAPI_KEY,
                azure_endpoint=settings.NEXUS_OPENAI_ENDPOINT,
                api_version=settings.NEXUS_OPENAI_API_VERSION,
                timeout=settings.OPENAI_CLIENT_TIMEOUT_SEC,
                max_retries=1,
            )

            if language == "en":
                system_msg = (
                    "You explain a type-aware MT matching recommendation to ERP domain experts. "
                    "Use exactly these two sections and no Markdown: BEGRUENDUNG and KONTEXT. "
                    "Only explain evidence the expert cannot infer without system internals: decisive type evidence, column evidence, ranked alternatives, and any uncertainty. "
                    "If the winning type is not mapping_table, explain why the shown derivation or defined-value artifact is more useful than a mapping-table path here. "
                    "Do not explain basic business concepts and do not show raw scores."
                )
                user_msg = "Use the following recommendation context and answer in English with the required section markers.\n" + "\n".join(context_lines)
            else:
                system_msg = (
                    "Du erklaerst eine typbewusste MT-Matching-Empfehlung an ERP-Fachexperten. "
                    "Nutze exakt diese zwei Abschnitte und kein Markdown: BEGRUENDUNG und KONTEXT. "
                    "Erklaere nur Evidenz, die ohne Systeminternas nicht sichtbar ist: ausschlaggebende Typ-Evidenz, Spalten-Evidenz, gerankte Alternativen und Unsicherheit. "
                    "Wenn der Gewinner-Typ nicht mapping_table ist, erklaere, warum der angezeigte Derivation- oder Defined-Value-Pfad hier mehr Mehrwert liefert als ein Mapping-Table-Pfad. "
                    "Keine fachlichen Grunderklaerungen und keine rohen Scores."
                )
                user_msg = "Nutze den folgenden Empfehlungskontext und antworte mit den geforderten Abschnittsmarkern.\n" + "\n".join(context_lines)

            response = client.chat.completions.create(
                model=settings.OPENAI_CHAT_MODEL,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
            )
            content = (response.choices[0].message.content or "") if response.choices else ""
            reasoning = getattr(response.choices[0].message, "reasoning_content", None) or "" if response.choices else ""
            result_text = (content or reasoning).strip()
            if result_text and "BEGRUENDUNG:" in result_text and "KONTEXT:" in result_text:
                return result_text
        except Exception as exc:
            logger.warning("Non-MT mapping explanation failed: %s", exc, exc_info=True)

        return fallback

    def _generate_non_mt_mapping_explanation_with_timeout(
        self,
        transactional_table: str,
        columns: List[Dict],
        dimension: str,
        type_recommendations: List[Dict],
        primary_type: str,
        language: str = "de",
        timeout_sec: int = settings.LLM_EXPLANATION_TIMEOUT_SEC,
    ) -> str:
        _executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            future = _executor.submit(
                self._generate_non_mt_mapping_explanation,
                transactional_table,
                columns,
                dimension,
                type_recommendations,
                primary_type,
                language,
            )
            return str(future.result(timeout=timeout_sec) or "")
        except concurrent.futures.TimeoutError:
            logger.warning(
                "Timed out after %ds while generating non-MT mapping explanation for %s / %s.",
                timeout_sec,
                transactional_table,
                dimension,
            )
            return self._build_non_mt_mapping_explanation_fallback(
                transactional_table,
                columns,
                dimension,
                type_recommendations,
                primary_type,
                language=language,
            )
        except Exception as exc:
            logger.warning(
                "Non-MT mapping explanation failed for %s / %s: %s",
                transactional_table,
                dimension,
                exc,
            )
            return self._build_non_mt_mapping_explanation_fallback(
                transactional_table,
                columns,
                dimension,
                type_recommendations,
                primary_type,
                language=language,
            )
        finally:
            _executor.shutdown(wait=False)

    def _generate_type_aware_mapping_explanation(
        self,
        transactional_table: str,
        columns: List[Dict],
        dimension: str,
        dimension_is_new: bool,
        type_recommendations: List[Dict],
        primary_type: str,
        language: str = "de",
    ) -> str:
        if not self._has_useful_mapping_explanation_evidence(columns, type_recommendations, primary_type):
            return ""

        if primary_type == "mapping_table" and columns and columns[0].get("mapping_tables"):
            top_col = columns[0]
            top_mt = top_col["mapping_tables"][0]
            return self._generate_mapping_explanation_with_timeout(
                transactional_table,
                top_col,
                top_col.get("column_name") or "",
                top_mt,
                dimension,
                dimension_is_new,
                type_recommendations,
                primary_type,
                language=language,
            )

        if primary_type in {"derivation", "defined_value"}:
            return self._generate_non_mt_mapping_explanation_with_timeout(
                transactional_table,
                columns,
                dimension,
                type_recommendations,
                primary_type,
                language=language,
            )

        return ""

    def _build_mapping_explanation_timeout_fallback(
        self,
        transactional_table: str,
        top_col: Dict,
        column_name: str,
        top_mt: Dict,
        dimension: str,
        type_recommendations: List[Dict],
        language: str = "de",
    ) -> str:
        top_mt_name = str(top_mt.get("mapping_table") or top_mt.get("mt_name") or "unbekannt")
        runner_up_mt = ""
        mapping_tables = top_col.get("mapping_tables") or []
        if len(mapping_tables) > 1:
            runner_up_mt = str(mapping_tables[1].get("mapping_table") or mapping_tables[1].get("mt_name") or "")

        runner_up_type = ""
        sorted_types = sorted(
            [rec for rec in (type_recommendations or []) if rec.get("mapping_type")],
            key=lambda rec: (int(rec.get("type_rank", 999)), -float(rec.get("type_score", 0.0))),
        )
        if len(sorted_types) > 1:
            runner_up_type = str(sorted_types[1].get("mapping_type") or "")

        if language == "en":
            reason = (
                f"BEGRUENDUNG: For table {transactional_table}, column {column_name}, and dimension {dimension}, the mapping-table path still resolved to {top_mt_name}; "
                f"the recommendation itself is available, but the detailed LLM explanation could not be completed in time."
            )
            context = (
                f"KONTEXT: The UI therefore receives a deterministic fallback explanation instead of an empty field."
            )
            if runner_up_mt or runner_up_type:
                details = []
                if runner_up_mt:
                    details.append(f"next MT candidate {runner_up_mt}")
                if runner_up_type:
                    details.append(f"runner-up type {runner_up_type}")
                context = f"{context} Nearby alternatives were {', '.join(details)}."
            return f"{reason} {context}"

        reason = (
            f"BEGRUENDUNG: Fuer Tabelle {transactional_table}, Spalte {column_name} und Dimension {dimension} wurde weiterhin der Mapping-Table-Pfad mit {top_mt_name} als bestes Artefakt ermittelt; "
            f"die eigentliche LLM-Erklaerung konnte jedoch nicht rechtzeitig fertiggestellt werden."
        )
        context = (
            "KONTEXT: An die UI wird deshalb ein deterministischer Fallbacktext statt eines leeren Erklaerungsfelds zurueckgegeben."
        )
        if runner_up_mt or runner_up_type:
            details = []
            if runner_up_mt:
                details.append(f"naechster MT-Kandidat {runner_up_mt}")
            if runner_up_type:
                details.append(f"Runner-up-Typ {runner_up_type}")
            context = f"{context} Nahe Alternativen waren {', '.join(details)}."
        return f"{reason} {context}"

    def _generate_mapping_explanation_with_timeout(
        self,
        transactional_table: str,
        top_col: Dict,
        column_name: str,
        top_mt: Dict,
        dimension: str,
        dimension_is_new: bool,
        type_recommendations: List[Dict],
        primary_type: str = "mapping_table",
        language: str = "de",
        timeout_sec: int = settings.LLM_EXPLANATION_TIMEOUT_SEC,
    ) -> str:
        """Generate the mapping explanation with a hard timeout.

        If the LLM call is slow or hangs, return no explanation instead of
        letting the whole recommend-mapping request run into the ingress timeout.
        """
        _executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            future = _executor.submit(
                self._generate_mapping_explanation,
                transactional_table,
                top_col,
                column_name,
                top_mt,
                dimension,
                dimension_is_new,
                type_recommendations,
                primary_type,
                language,
            )
            return str(future.result(timeout=timeout_sec) or "")
        except concurrent.futures.TimeoutError:
            logger.warning(
                "Timed out after %ds while generating mapping explanation for %s / %s.",
                timeout_sec,
                column_name,
                dimension,
            )
            return self._build_mapping_explanation_timeout_fallback(
                transactional_table,
                top_col,
                column_name,
                top_mt,
                dimension,
                type_recommendations,
                language=language,
            )
        except Exception as exc:
            logger.warning(
                "Mapping explanation failed for %s / %s: %s",
                column_name,
                dimension,
                exc,
            )
            return self._build_mapping_explanation_timeout_fallback(
                transactional_table,
                top_col,
                column_name,
                top_mt,
                dimension,
                type_recommendations,
                language=language,
            )
        finally:
            _executor.shutdown(wait=False)

    def _generate_mapping_explanation(
        self,
        transactional_table: str,
        top_col: Dict,
        column_name: str,
        top_mt: Dict,
        dimension: str,
        dimension_is_new: bool,
        type_recommendations: List[Dict],
        primary_type: str = "mapping_table",
        language: str = "de",
    ) -> str:
        """Generate an LLM explanation for the overall mapping recommendation.
        Language is controlled by the `language` parameter (de/en).
        The structural markers BEGRUENDUNG:/KONTEXT: are always used regardless
        of language — they are internal parse markers, not shown to the user."""
        fallback_explanation = None

        try:
            mt = top_mt["mapping_table"]
            mt_features = top_mt.get("features") or {}
            column_features = top_col.get("column_features") or {}
            mt_entry = self._mt_index.get(mt, {})

            def _feature_strength(value: float) -> str:
                if language == "en":
                    if value >= 0.85:
                        return "very strong"
                    if value >= 0.65:
                        return "strong"
                    if value >= 0.45:
                        return "moderate"
                    if value >= 0.2:
                        return "weak"
                    return "not relevant"
                if value >= 0.85:
                    return "sehr stark"
                if value >= 0.65:
                    return "stark"
                if value >= 0.45:
                    return "mittel"
                if value >= 0.2:
                    return "schwach"
                return "nicht relevant"

            def _top_feature_lines(features: Dict[str, float], labels: Dict[str, Dict[str, str]], max_items: int = 3) -> str:
                ranked = sorted(
                    (
                        (
                            name,
                            float(features.get(name, 0.0)),
                            float(features.get(name, 0.0)) * _EXPLANATION_FEATURE_IMPORTANCE.get(name, 0.3),
                        )
                        for name in labels
                        if float(features.get(name, 0.0)) > 0.0
                    ),
                    key=lambda item: item[2],
                    reverse=True,
                )
                if not ranked:
                    return "n/a"
                return "; ".join(
                    f"{labels[name][language]}={_feature_strength(value)}"
                    for name, value, _ in ranked[:max_items]
                )

            def _weak_feature_lines(features: Dict[str, float], labels: Dict[str, Dict[str, str]], max_items: int = 2) -> str:
                weak = sorted(
                    (
                        (
                            name,
                            float(features.get(name, 0.0)),
                            _EXPLANATION_FEATURE_IMPORTANCE.get(name, 0.3),
                        )
                        for name in labels
                        if 0.0 <= float(features.get(name, 0.0)) < 0.35
                    ),
                    key=lambda item: item[2],
                    reverse=True,
                )
                if not weak:
                    return "n/a"
                return "; ".join(
                    f"{labels[name][language]}={_feature_strength(value)}"
                    for name, value, _ in weak[:max_items]
                )

            def _missing_feature_lines(features: Dict[str, float], labels: Dict[str, Dict[str, str]], max_items: int = 2) -> str:
                missing = [
                    labels[name][language]
                    for name in sorted(
                        labels,
                        key=lambda item: _EXPLANATION_FEATURE_IMPORTANCE.get(item, 0.3),
                        reverse=True,
                    )
                    if float(features.get(name, 0.0)) <= 0.0
                ]
                if not missing:
                    return "n/a"
                return "; ".join(missing[:max_items])

            def _delta_feature_lines(
                winner_features: Dict[str, float],
                runner_features: Dict[str, float],
                labels: Dict[str, Dict[str, str]],
                max_items: int = 3,
            ) -> str:
                if not runner_features:
                    return "n/a"
                ranked = sorted(
                    (
                        (
                            name,
                            float(winner_features.get(name, 0.0)) - float(runner_features.get(name, 0.0)),
                            float(winner_features.get(name, 0.0)),
                        )
                        for name in labels
                    ),
                    key=lambda item: (item[1], _EXPLANATION_FEATURE_IMPORTANCE.get(item[0], 0.3)),
                    reverse=True,
                )
                decisive = [
                    f"{labels[name][language]}={_feature_strength(winner_value)}"
                    for name, delta, winner_value in ranked
                    if delta > 0.08 and winner_value > 0.0
                ]
                if not decisive:
                    return "n/a"
                return "; ".join(decisive[:max_items])

            def _gap_label(gap: float) -> str:
                if language == "en":
                    if gap >= 0.2:
                        return "clear lead"
                    if gap >= 0.08:
                        return "visible lead"
                    if gap >= 0.03:
                        return "narrow lead"
                    return "almost tied"
                if gap >= 0.2:
                    return "klarer Vorsprung"
                if gap >= 0.08:
                    return "sichtbarer Vorsprung"
                if gap >= 0.03:
                    return "knapper Vorsprung"
                return "nahezu Gleichstand"

            _type_labels = {
                "mapping_table": "Mapping-Tabelle" if language != "en" else "Mapping table",
                "derivation": "Derivation" if language != "en" else "derivation",
                "defined_value": "Defined Value" if language != "en" else "defined value",
            }

            ranked_types = sorted(type_recommendations, key=lambda item: item.get("type_rank", 99))
            type_lines = []
            for type_rec in ranked_types:
                label = _type_labels.get(type_rec["mapping_type"], type_rec["mapping_type"])
                type_lines.append(f"{label}={_feature_strength(float(type_rec.get('type_score', 0.0)))}")
            primary_type_rec = ranked_types[0] if ranked_types else {"mapping_type": primary_type, "type_score": 0.0}
            secondary_type_rec = ranked_types[1] if len(ranked_types) > 1 else None
            type_gap = max(
                float(primary_type_rec.get("type_score", 0.0)) - float(secondary_type_rec.get("type_score", 0.0)),
                0.0,
            ) if secondary_type_rec else 1.0
            primary_type_evidence = primary_type_rec.get("evidence") or {}
            secondary_type_evidence = (secondary_type_rec.get("evidence") or {}) if secondary_type_rec else {}

            column_rank = int(top_col.get("column_rank", 1) or 1)
            column_score = float(top_col.get("column_score", 0.0) or 0.0)
            column_exact = bool(top_col.get("is_exact_match"))
            mapping_tables = top_col.get("mapping_tables") or []
            second_mt = mapping_tables[1] if len(mapping_tables) > 1 else None
            second_mt_features = second_mt.get("features") or {} if second_mt else {}
            mt_gap = max(float(top_mt.get("score", 0.0)) - float(second_mt.get("score", 0.0)), 0.0) if second_mt else 1.0

            known_mt_columns = []
            for candidate_column in mt_entry.get("col_norms", []):
                if candidate_column and candidate_column not in known_mt_columns:
                    known_mt_columns.append(candidate_column)
                if len(known_mt_columns) >= 4:
                    break
            system_hints = sorted(str(hint) for hint in mt_entry.get("system_hints", set()) if str(hint).strip())[:3]

            type_evidence_lines = [
                f"primary_type_overview={_feature_strength(float(primary_type_evidence.get('overview_evidence', 0.0)))}",
                f"primary_type_candidate={_feature_strength(float(primary_type_evidence.get('candidate_confidence', primary_type_evidence.get('suggestion_confidence', 0.0))))}",
            ]
            if primary_type_evidence.get("best_mt_score") is not None:
                type_evidence_lines.append(
                    f"primary_type_top_candidate={_feature_strength(float(primary_type_evidence.get('best_mt_score', 0.0)))}"
                )
            if secondary_type_rec:
                type_evidence_lines.extend([
                    f"runner_up_type={_type_labels.get(secondary_type_rec['mapping_type'], secondary_type_rec['mapping_type'])}",
                    f"runner_up_overview={_feature_strength(float(secondary_type_evidence.get('overview_evidence', 0.0)))}",
                    f"runner_up_candidate={_feature_strength(float(secondary_type_evidence.get('candidate_confidence', secondary_type_evidence.get('suggestion_confidence', 0.0))))}",
                ])

            decisive_mt_deltas = _delta_feature_lines(mt_features, second_mt_features, _MT_EXPLANATION_FEATURE_LABELS)
            missing_mt_signals = _missing_feature_lines(mt_features, _MT_EXPLANATION_FEATURE_LABELS)
            missing_column_signals = _missing_feature_lines(column_features, _COLUMN_EXPLANATION_FEATURE_LABELS)

            def _fallback_explanation() -> str:
                top_mt_label = str(top_mt.get("mapping_table") or mt)
                runner_up_label = str(second_mt.get("mapping_table") or "") if second_mt else ""

                if column_exact:
                    reason_text = (
                        f"BEGRUENDUNG: Fuer {top_mt_label} waren vor allem der exakte Dimensionsbezug der Quellspalte {column_name} und die staerksten internen Ranking-Signale ausschlaggebend."
                        if language != "en"
                        else f"BEGRUENDUNG: {top_mt_label} was selected mainly because source column {column_name} showed an exact dimension match together with the strongest internal ranking signals."
                    )
                elif decisive_mt_deltas != "n/a":
                    reason_text = (
                        f"BEGRUENDUNG: Fuer {top_mt_label} waren vor allem {decisive_mt_deltas} sowie das konsistente MT-Ranking ausschlaggebend."
                        if language != "en"
                        else f"BEGRUENDUNG: {top_mt_label} was selected mainly because of {decisive_mt_deltas} together with a consistent mapping-table ranking."
                    )
                else:
                    reason_text = (
                        f"BEGRUENDUNG: Die Empfehlung fuer {top_mt_label} stuetzt sich vor allem auf { _top_feature_lines(column_features, _COLUMN_EXPLANATION_FEATURE_LABELS, max_items=1) } und { _top_feature_lines(mt_features, _MT_EXPLANATION_FEATURE_LABELS, max_items=1) }."
                        if language != "en"
                        else f"BEGRUENDUNG: The recommendation for {top_mt_label} is mainly driven by { _top_feature_lines(column_features, _COLUMN_EXPLANATION_FEATURE_LABELS, max_items=1) } together with { _top_feature_lines(mt_features, _MT_EXPLANATION_FEATURE_LABELS, max_items=1) }."
                    )

                if runner_up_label:
                    context_text = (
                        f"KONTEXT: Im direkten Vergleich blieb {top_mt_label} vor {runner_up_label}; der Vorsprung entstand aus mehreren positiven Signalen im Spalten- und MT-Ranking."
                        if language != "en"
                        else f"KONTEXT: In the direct comparison, {top_mt_label} stayed ahead of {runner_up_label}; the lead came from multiple positive column and mapping-table signals."
                    )
                elif system_hints or known_mt_columns:
                    catalog_bits = []
                    if system_hints:
                        catalog_bits.append(", ".join(system_hints))
                    if known_mt_columns:
                        catalog_bits.append(", ".join(known_mt_columns[:2]))
                    context_text = (
                        f"KONTEXT: Zusatzkontext aus dem Katalog stuetzt die Empfehlung fuer {top_mt_label} ({'; '.join(catalog_bits)})."
                        if language != "en"
                        else f"KONTEXT: Additional catalog context also supports {top_mt_label} ({'; '.join(catalog_bits)})."
                    )
                else:
                    context_text = (
                        f"KONTEXT: Typ- und MT-Ranking stuetzen die Empfehlung fuer {top_mt_label} konsistent."
                        if language != "en"
                        else f"KONTEXT: Type ranking and mapping-table ranking support {top_mt_label} consistently."
                    )

                return f"{reason_text} {context_text}"

            fallback_explanation = _fallback_explanation

            if not settings.NEXUS_ONEAPI_KEY:
                logger.warning("_generate_mapping_explanation: NEXUS_ONEAPI_KEY not set")
                return fallback_explanation()

            from openai import AzureOpenAI
            client = AzureOpenAI(
                api_key=settings.NEXUS_ONEAPI_KEY,
                azure_endpoint=settings.NEXUS_OPENAI_ENDPOINT,
                api_version=settings.NEXUS_OPENAI_API_VERSION,
                timeout=settings.OPENAI_CLIENT_TIMEOUT_SEC,
                max_retries=1,
            )

            prompt_lines = [
                f"transactional_table={transactional_table}",
                f"dimension={dimension}",
                f"source_column={column_name}",
                f"mapping_table={mt}",
                f"dimension_is_new={'yes' if dimension_is_new else 'no'}",
                f"column_rank={column_rank}",
                f"column_score={column_score:.4f}",
                f"column_exact_match={'yes' if column_exact else 'no'}",
                f"column_signals={_top_feature_lines(column_features, _COLUMN_EXPLANATION_FEATURE_LABELS, max_items=2)}",
                f"mt_signals={_top_feature_lines(mt_features, _MT_EXPLANATION_FEATURE_LABELS, max_items=2)}",
                f"decisive_mt_deltas={decisive_mt_deltas}",
                f"type_ranking={' ; '.join(type_lines)}",
                f"type_gap={_gap_label(type_gap)}",
                f"type_evidence={'; '.join(type_evidence_lines)}",
                f"mt_runner_up={(second_mt.get('mapping_table') if second_mt else 'none')}",
                f"mt_gap={_gap_label(mt_gap)}",
            ]

            if known_mt_columns:
                prompt_lines.append(f"catalog_source_columns={', '.join(known_mt_columns)}")
            if system_hints:
                prompt_lines.append(f"system_hints={', '.join(system_hints)}")

            if language == "en":
                system_msg = (
                    "You explain a technical recommender result to ERP domain experts who already know the business meaning of the fields. "
                    "Do not teach SAP concepts, do not explain harmonization, and do not repeat the functional purpose of mapping tables. "
                    "Only explain positive evidence that is explicitly present in the context block: decisive model signals, catalog evidence, ranking context, or a close runner-up. "
                    "Do not mention anything that was missing, unavailable, weak, unsupported, or not provided. "
                    "Each section must be short and concrete. "
                    "In BEGRUENDUNG, mention one or two decisive technical drivers. "
                    "In KONTEXT, mention either the closest positive alternative, the ranking lead, or an additional positive catalog hint. "
                    "Do not use raw scores or percentages in the final answer. Use qualitative wording only. "
                    "Avoid generic phrases such as 'harmonization across sources', 'single governed mapping', or definitions of the dimension/column. "
                    "Reply with exactly these two sections and no Markdown:\n"
                    "BEGRUENDUNG: exactly 1 short sentence on the decisive technical reasons for this recommendation.\n"
                    "KONTEXT: exactly 1 short sentence on positive ranking context or positive catalog context."
                )
                user_msg = (
                    "Use the following technical recommendation context. Mention only the positive signals that materially influenced the result. "
                    "If there is a close runner-up, mention it briefly without negative wording. "
                    "Do not explain the business meaning of the field names.\n"
                    + "\n".join(prompt_lines)
                )
            else:
                system_msg = (
                    "Du erklaerst das Ergebnis eines technischen Recommender- bzw. ML-Systems an Fachexperten mit ERP-Wissen. "
                    "Erklaere deshalb nicht die fachliche Bedeutung von Dimension, Spalte oder Mapping-Tabelle und vermeide allgemeine Aussagen ueber Harmonisierung oder Governance. "
                    "Nenne nur positive Evidenz, die im Kontextblock explizit vorhanden ist: ausschlaggebende Modellsignale, Katalogbezug, Ranking-Kontext oder einen knappen positiven Runner-up. "
                    "Erwaehne nichts, was fehlte, nicht verfuegbar war, schwach war oder nicht vorlag. "
                    "Jeder Abschnitt muss kurz, konkret und technisch nuetzlich sein. "
                    "In BEGRUENDUNG nenne ein oder zwei entscheidende technische Treiber. "
                    "In KONTEXT nenne entweder die naechste positive Alternative, den Ranking-Vorsprung oder einen zusaetzlichen positiven Kataloghinweis. "
                    "Keine rohen Scores oder Prozentwerte in der finalen Antwort, sondern nur qualitative Einordnung. "
                    "Vermeide generische Formulierungen wie 'Harmonisierung ueber Quellen hinweg', 'single governed mapping' oder fachliche Definitionen. "
                    "Antworte mit exakt diesen zwei Abschnitten und ohne Markdown:\n"
                    "BEGRUENDUNG: genau 1 kurzer Satz zu den technisch ausschlaggebenden Gruenden fuer diese Empfehlung.\n"
                    "KONTEXT: genau 1 kurzer Satz zu positivem Ranking-Kontext oder positivem Katalogkontext."
                )
                user_msg = (
                    "Nutze den folgenden technischen Empfehlungskontext. Erwaehne nur positive Signale, die das Ergebnis materiell beeinflusst haben. "
                    "Wenn es einen knappen Runner-up gibt, erwaehne ihn kurz und neutral, aber ohne negative Formulierungen. "
                    "Erklaere nicht die fachliche Bedeutung der Feldnamen.\n"
                    + "\n".join(prompt_lines)
                )

            logger.info(
                "_generate_mapping_explanation: calling LLM for col=%s mt=%s dim=%s",
                column_name, mt, dimension,
            )
            resp = client.chat.completions.create(
                model=settings.OPENAI_CHAT_MODEL,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
            )
            finish = getattr(resp.choices[0], "finish_reason", None) if resp.choices else None
            content = (resp.choices[0].message.content or "") if resp.choices else ""
            # For reasoning models (o-series / gpt-5) the reply may be in
            # reasoning_content instead of message.content
            reasoning = ""
            if not content and resp.choices:
                reasoning = getattr(resp.choices[0].message, "reasoning_content", None) or ""
            result_text = content or reasoning
            logger.info(
                "_generate_mapping_explanation: finish_reason=%s content_len=%d reasoning_len=%d",
                finish, len(content), len(reasoning),
            )
            if result_text:
                result_text = result_text.strip()
                normalized_result = result_text.lower()
                forbidden_phrases = (
                    "harmonization across sources",
                    "single governed mapping",
                    "harmonisierung",
                    "governed mapping",
                    "not available",
                    "were not available",
                    "missing",
                    "unsupported",
                    "not provided",
                    "nicht verfuegbar",
                    "nicht verfügbar",
                    "fehlte",
                    "fehlten",
                    "nicht vorlag",
                )
                if (
                    "BEGRUENDUNG:" not in result_text
                    or "KONTEXT:" not in result_text
                    or any(phrase in normalized_result for phrase in forbidden_phrases)
                ):
                    return _fallback_explanation()
                return result_text
            if finish in ("stop", "length"):
                # Model returned stop but empty body — nothing to show
                logger.warning(
                    "_generate_mapping_explanation: finish=%s but both content and reasoning are empty",
                    finish,
                )
                return _fallback_explanation()
            else:
                logger.warning(
                    "_generate_mapping_explanation: unexpected finish_reason=%s, content=%r",
                    finish, content,
                )
            return _fallback_explanation()
        except Exception as exc:
            logger.warning("_generate_mapping_explanation failed: %s", exc, exc_info=True)
            return fallback_explanation() if callable(fallback_explanation) else ""

    # ── MT Table Values (for UI display) ────────────────────────────────

    def _resolve_mt_storage_name(self, mt_name: str) -> str:
        normalized_name = str(mt_name or "").strip()
        if normalized_name.endswith("_blueprint"):
            return normalized_name
        return f"{normalized_name}_blueprint"

    def _collect_mt_distinct_comparison_values(self, df: pd.DataFrame) -> List[str]:
        comparison_columns = [
            column_name
            for column_name in df.columns
            if _MT_COMPARISON_COLUMN_PATTERN.search(str(column_name))
        ]
        if not comparison_columns:
            comparison_columns = list(df.columns)

        distinct_values: set[str] = set()
        for column_name in comparison_columns:
            series = df[column_name].dropna().astype(str)
            distinct_values.update(
                value.strip().lower()
                for value in series.tolist()
                if value is not None and value.strip()
            )

        return sorted(distinct_values)

    def get_mt_values(self, mt_name: str, limit: int = 50) -> Optional[Dict]:
        """Read the first `limit` rows of a Mapping Table from Fabric for UI display.

        Only MTs known in the scope catalog are allowed (security check).
        Results are cached in-memory for the lifetime of the process.
        Returns None if the MT is unknown or the Fabric read fails.
        """
        allowed = mt_name in self._mt_index
        if not allowed:
            from services.overview_catalog_service import overview_catalog_service

            overview_catalog_service.ensure_loaded()
            df = overview_catalog_service.combined_df
            if df is not None and not df.empty:
                mapping_rows = df[df.get("overview_source") == "mapping_table"] if "overview_source" in df.columns else pd.DataFrame()
                if not mapping_rows.empty:
                    allowed_names = {
                        str(value).strip()
                        for column_name in ("fabric_table_name_map", "cid_mapping_table")
                        if column_name in mapping_rows.columns
                        for value in mapping_rows[column_name].dropna().tolist()
                        if str(value).strip()
                    }
                    allowed = mt_name in allowed_names

        if not allowed:
            return None  # only allow known MTs

        if mt_name in self._mt_values_cache:
            return self._mt_values_cache[mt_name]

        try:
            from services.fabric_client import fabric_client
            storage_mt_name = self._resolve_mt_storage_name(mt_name)
            df = fabric_client.read_delta_table(
                storage_mt_name,
                workspace=settings.FABRIC_WORKSPACE_NAME,
                lakehouse=settings.FABRIC_LAKEHOUSE,
            )
            rows = df.head(limit).fillna("").to_dict(orient="records")
            result: Dict = {
                "columns": list(df.columns),
                "rows": rows,
                "total_rows": len(df),
                "distinct_comparison_values": self._collect_mt_distinct_comparison_values(df),
            }
            self._mt_values_cache[mt_name] = result
            logger.info(
                "Cached MT values for '%s' via storage table '%s': %d rows.",
                mt_name,
                storage_mt_name,
                len(df),
            )
            return result
        except Exception as exc:
            logger.warning(
                "Failed to read MT values for '%s' via storage table '%s': %s",
                mt_name,
                self._resolve_mt_storage_name(mt_name),
                exc,
            )
            self._mt_values_cache[mt_name] = None
            return None


scope_recommender_service = ScopeRecommenderService()
