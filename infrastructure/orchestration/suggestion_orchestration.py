"""End-to-end orchestration for the value-mapping suggestion pipeline.

Coordinates the two-stage flow described in the thesis (Sec. 4.2–4.3):
  1. Scope selection — determine the mapping context (table + type)
  2. Value mapping  — candidate generation, feature engineering, GBT
     re-ranking, and business-rule boost

Returns a combined response with ranked suggestions and an optional
LLM-generated explanation for the expert UI.
"""

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from models.schemas import SuggestionRequest, SuggestionResponse


def _first_mapping_table(columns: List[Dict[str, Any]]) -> Optional[str]:
    for column in columns:
        for candidate in column.get("mapping_tables") or []:
            table = candidate.get("mapping_table")
            if table:
                return str(table)
    return None


def _first_column_name(columns: List[Dict[str, Any]]) -> Optional[str]:
    for column in columns:
        name = column.get("column_name")
        if name:
            return str(name)
    return None


async def get_suggestions(req: SuggestionRequest) -> SuggestionResponse:
    """Run the two-level recommendation flow for one UI request."""
    from services.model_service import model_service
    from services.scope_recommender_service import scope_recommender_service

    if not req.source_values or not req.dimension or not req.transactional_table_name:
        raise HTTPException(
            status_code=422,
            detail="Source values, dimension and transactional table are required.",
        )

    recommendation_result = await asyncio.to_thread(
        scope_recommender_service.recommend_mapping,
        req.transactional_table_name,
        req.dimension,
        req.source_column_name,
        req.source_values,
        3,
        5,
        req.language,
    )

    primary_type = recommendation_result.get("primary_type") or "mapping_table"
    type_recommendations = recommendation_result.get("type_recommendations") or []
    columns = recommendation_result.get("column_recommendations") or []
    suggestions: List[Dict[str, Any]] = []

    if primary_type == "mapping_table":
        resolved_mapping_table = req.mapping_table_name or _first_mapping_table(columns)
        resolved_source_column = req.source_column_name or _first_column_name(columns)

        if resolved_mapping_table:
            prediction_scope = {
                "mapping_table_name": resolved_mapping_table,
                "dimension": req.dimension,
                "source_column_name": resolved_source_column,
                "target_column_name": req.target_column_name,
                "source_system_hint": req.source_system_hint,
                "transactional_table_name": req.transactional_table_name,
            }
            suggestions = await asyncio.to_thread(
                model_service.predict,
                req.source_values,
                prediction_scope,
            )
            suggestions = [entry for entry in suggestions if entry.get("candidates")]

    return SuggestionResponse(
        suggestions=suggestions,
        explanation=recommendation_result.get("explanation") or "",
        type_recommendations=type_recommendations,
        primary_type=primary_type,
    )
