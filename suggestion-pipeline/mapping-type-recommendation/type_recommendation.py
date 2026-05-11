"""Mapping-type decision — ranking of mapping table, derivation, and defined value (Sec. 4.2).

Determines which mapping strategy best fits the given transactional table and
dimension by scoring evidence from scope-selection results, derivation
references, and defined-value catalogs.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class TypeScore:
    mapping_type: str
    type_score: float
    evidence_count: int
    reason: str

    def as_response(self, rank: int) -> Dict[str, Any]:
        return {
            "mapping_type": self.mapping_type,
            "type_score": round(self.type_score, 4),
            "type_rank": rank,
            "evidence_count": self.evidence_count,
            "reason": self.reason,
        }


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _best_column_score(columns: Iterable[Dict[str, Any]]) -> float:
    scores: List[float] = []
    for column in columns:
        for key in ("confidence", "score", "combined_score"):
            if column.get(key) is not None:
                scores.append(float(column[key]))
        for table in column.get("mapping_tables") or []:
            if table.get("score") is not None:
                scores.append(float(table["score"]))
    return _bounded(max(scores, default=0.0))


def _best_suggestion_score(suggestions: Iterable[Dict[str, Any]]) -> float:
    values = [
        float(item.get("score") or item.get("confidence") or item.get("combined_score") or 0.0)
        for item in suggestions
    ]
    return _bounded(max(values, default=0.0))


def build_type_recommendations(
    columns: List[Dict[str, Any]],
    derivation_suggestions: List[Dict[str, Any]],
    defined_value_suggestions: List[Dict[str, Any]],
    mt_candidate_confidence: float = 0.0,
    best_mt_score: float = 0.0,
) -> Tuple[List[Dict[str, Any]], str]:
    """Rank the mapping strategy candidates for a given table and dimension."""
    mapping_table_score = _bounded(
        max(mt_candidate_confidence, best_mt_score, _best_column_score(columns))
    )
    derivation_score = _best_suggestion_score(derivation_suggestions)
    defined_value_score = _best_suggestion_score(defined_value_suggestions)

    scored = [
        TypeScore(
            "mapping_table",
            mapping_table_score,
            len(columns),
            "A source column and matching mapping-table candidates were found.",
        ),
        TypeScore(
            "derivation",
            derivation_score,
            len(derivation_suggestions),
            "Existing derivation logic matches the requested table and dimension.",
        ),
        TypeScore(
            "defined_value",
            defined_value_score,
            len(defined_value_suggestions),
            "A fixed value assignment is plausible for the requested dimension.",
        ),
    ]

    ranked = sorted(
        scored,
        key=lambda item: (item.type_score, item.evidence_count),
        reverse=True,
    )
    recommendations = [
        item.as_response(rank)
        for rank, item in enumerate(ranked, start=1)
    ]
    return recommendations, ranked[0].mapping_type
