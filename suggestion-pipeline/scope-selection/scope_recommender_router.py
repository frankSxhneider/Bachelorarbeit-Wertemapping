from fastapi import APIRouter, HTTPException, Query
from typing import List, Optional
import asyncio
import logging

from config import settings
from models.schemas import (
    AiStatusResponse,
    ScopeRecommendationRequest,
    ScopeRecommendationResponse,
    ScopeRecommendation,
    ScopeRecommendationFeatures,
    AvailableTablesResponse,
    AvailableDimensionsResponse,
    TableSampleResponse,
    TableColumnsListResponse,
    MappingRecommendationRequest,
    MappingRecommendationResponse,
    ColumnRecommendation,
    ColumnFeatures,
    TypeRecommendation,
    DerivationSuggestion,
    DefinedValueSuggestion,
    MtValuesResponse,
)

router = APIRouter(tags=["scope-recommender"])

logger = logging.getLogger(__name__)


def _build_scope_recommendation_features(features: dict) -> ScopeRecommendationFeatures:
    return ScopeRecommendationFeatures(
        dimension_match=features["dimension_match"],
        scope_dim_exact=features["scope_dim_exact"],
        system_match=features["system_match"],
        col_name_sim=features["col_name_sim"],
        token_jaccard_col=features["token_jaccard_col"],
        value_overlap=features["value_overlap"],
        dim_embedding_sim=features["dim_embedding_sim"],
        col_dim_embedding_sim=features["col_dim_embedding_sim"],
        neighbor_dim_support=features["neighbor_dim_support"],
        embedding_sim=features["embedding_sim"],
    )


def _get_live_fact_table_columns(table_name: str) -> List[str]:
    from services.fabric_client import fabric_client
    from services.model_service import model_service
    from services.overview_catalog_service import overview_catalog_service

    normalized_table = str(table_name or "").strip()
    if not normalized_table:
        return []

    allowed_tables = set(overview_catalog_service.get_available_transactional_tables())
    allowed_tables.update(model_service.table_columns.keys())
    if normalized_table not in allowed_tables:
        raise KeyError(f"Table '{normalized_table}' is not part of the allowed fact-table catalog.")

    try:
        fabric_client.connect()
        live_columns = fabric_client.read_table_columns(
            normalized_table,
            workspace=settings.FABRIC_ENGINES_WORKSPACE,
            lakehouse=settings.FABRIC_ENGINES_LAKEHOUSE,
        )
        filtered_live = sorted(
            {
                str(column).strip()
                for column in live_columns
                if str(column).strip() and not str(column).strip().startswith("cid_")
            }
        )
        if filtered_live:
            return filtered_live
    except Exception as exc:
        logger.warning(
            "Live Fabric schema read failed for fact table '%s': %s. Falling back to cached schema.",
            normalized_table,
            exc,
        )

    fallback_columns = sorted(
        {
            str(column).strip()
            for column in model_service.table_columns.get(normalized_table, [])
            if str(column).strip() and not str(column).strip().startswith("cid_")
        }
    )
    if fallback_columns:
        return fallback_columns

    raise RuntimeError(
        f"No column metadata available for '{normalized_table}' from Fabric or fallback cache."
    )


@router.post("/recommend-scope", response_model=ScopeRecommendationResponse)
async def recommend_scope(req: ScopeRecommendationRequest):
    """
    Scope selection (Sec. 4.2): given a transactional table, column, and
    dimension, recommend the best-fitting mapping tables ranked by the
    scope-selection GBT model (or weighted-sum fallback).
    """
    from services.scope_recommender_service import scope_recommender_service
    from services.model_service import model_service

    if not scope_recommender_service._is_initialized:
        scope_recommender_service.startup()

    results = scope_recommender_service.recommend(
        transactional_table=req.transactional_table,
        column_name=req.column_name,
        dimension=req.dimension,
        sample_values=req.sample_values,
        top_n=5,
    )

    if not results:
        raise HTTPException(
            status_code=503,
            detail="Scope recommender not ready — reference data may still be loading.",
        )

    # Generate explanation only for top-1 (keep latency low)
    top = results[0]
    explanation = scope_recommender_service.generate_explanation(
        top,
        req.column_name,
        req.dimension,
        req.language,
    )

    recommendations = []
    for r in results:
        f = r["features"]
        recommendations.append(
            ScopeRecommendation(
                mapping_table=r["mapping_table"],
                dimension=r["dimension"],
                score=r["score"],
                rank=r["rank"],
                features=_build_scope_recommendation_features(f),
                explanation=explanation if r["rank"] == 1 else None,
            )
        )

    scoring_mode = "gbt" if model_service.mt_inference_enabled() else "weighted_sum"
    return ScopeRecommendationResponse(
        recommendations=recommendations,
        model_version=model_service.mt_model_uuid or "not_loaded",
        scoring_mode=scoring_mode,
    )


@router.post("/recommend-mapping", response_model=MappingRecommendationResponse)
async def recommend_mapping(req: MappingRecommendationRequest):
    """
    Dual-level recommendation (Sec. 4.2):
      Level 1 — discover which source columns best fit the given dimension
      Level 2 — recommend the best mapping tables for each column

    If column_name is provided, Level 1 is skipped (backward-compatible).
    Dimension can be free-text (new dimensions are supported via semantic matching).
    """
    from services.scope_recommender_service import scope_recommender_service
    from services.model_service import model_service

    if not scope_recommender_service._is_initialized:
        scope_recommender_service.startup()

    # Run the blocking sync work (embeddings + GBT + LLM) in a thread
    # so it doesn't hold the event loop hostage the whole time.
    result = await asyncio.to_thread(
        scope_recommender_service.recommend_mapping,
        req.transactional_table,
        req.dimension,
        req.column_name,
        req.sample_values,
        req.top_columns,
        req.top_tables,
        req.language,
    )

    if not result.get("column_recommendations") and not result.get("type_recommendations"):
        raise HTTPException(
            status_code=503,
            detail="Scope recommender not ready or no recommendations available for this table.",
        )

    # Build response
    column_recs = []
    for col in result["column_recommendations"]:
        mt_list = []
        for mt in col.get("mapping_tables", []):
            f = mt["features"]
            mt_list.append(ScopeRecommendation(
                mapping_table=mt["mapping_table"],
                dimension=mt["dimension"],
                score=mt["score"],
                rank=mt["rank"],
                features=_build_scope_recommendation_features(f),
            ))

        cf = col.get("column_features", {})
        column_recs.append(ColumnRecommendation(
            column_name=col["column_name"],
            column_score=col["column_score"],
            column_rank=col["column_rank"],
            is_exact_match=col.get("is_exact_match", False),
            column_features=ColumnFeatures(
                semantic_col_dim_sim=cf.get("semantic_col_dim_sim", 0.0),
                name_pattern_sim=cf.get("name_pattern_sim", 0.0),
                scope_col_dim_match=cf.get("scope_col_dim_match", 0.0),
                value_overlap_signal=cf.get("value_overlap_signal", 0.0),
                value_semantic_sim=cf.get("value_semantic_sim", 0.0),
            ),
            mapping_tables=mt_list,
        ))

    type_recs = []
    for tr in result.get("type_recommendations", []):
        deriv_list = None
        dv_list = None
        if tr.get("derivation_suggestions"):
            deriv_list = [
                DerivationSuggestion(
                    dimension=d["dimension"],
                    transactional_data_table_name=d["transactional_data_table_name"],
                    derivation_logic=d.get("derivation_logic"),
                    derivation_logic_code=d.get("derivation_logic_code"),
                    mapping_input_parameter=d.get("mapping_input_parameter"),
                    score=d["score"],
                    match_type=d["match_type"],
                )
                for d in tr["derivation_suggestions"]
            ]
        if tr.get("defined_value_suggestions"):
            dv_list = [
                DefinedValueSuggestion(
                    dimension=d["dimension"],
                    transactional_data_table_name=d["transactional_data_table_name"],
                    defined_values=d.get("defined_values"),
                    score=d["score"],
                    match_type=d["match_type"],
                )
                for d in tr["defined_value_suggestions"]
            ]
        type_recs.append(TypeRecommendation(
            mapping_type=tr["mapping_type"],
            type_score=tr["type_score"],
            type_rank=tr["type_rank"],
            derivation_suggestions=deriv_list,
            defined_value_suggestions=dv_list,
        ))

    scoring_mode = "gbt" if model_service.mt_inference_enabled() else "weighted_sum"
    return MappingRecommendationResponse(
        column_recommendations=column_recs,
        type_recommendations=type_recs,
        explanation=result.get("explanation"),
        primary_type=result.get("primary_type"),
        model_version=model_service.mt_model_uuid or "not_loaded",
        scoring_mode=scoring_mode,
        dimension_is_new=result.get("dimension_is_new", False),
    )


@router.get("/mt-values", response_model=MtValuesResponse)
async def get_mt_values(
    mt_name: str = Query(..., description="Mapping Table name (e.g. mt_company_code)"),
    limit: int = Query(50, ge=1, le=200),
):
    """
    Return the first `limit` rows of a mapping table from Fabric for UI display.
    Only mapping tables in the scope catalog are accessible.
    Results are cached in-memory after the first read.
    """
    from services.scope_recommender_service import scope_recommender_service

    if not scope_recommender_service._is_initialized:
        raise HTTPException(status_code=503, detail="Service not initialized.")

    # Run the blocking Fabric read in a thread to avoid blocking the event loop
    result = await asyncio.to_thread(scope_recommender_service.get_mt_values, mt_name, limit)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"MT '{mt_name}' not found in scope catalog or could not be read from Fabric.",
        )

    return MtValuesResponse(
        mt_name=mt_name,
        columns=result["columns"],
        rows=result["rows"],
        total_rows=result["total_rows"],
        distinct_comparison_values=result.get("distinct_comparison_values", []),
    )


@router.get("/available-tables", response_model=AvailableTablesResponse)
async def get_available_tables():
    """Return distinct transactional tables from the overview catalog."""
    from services.overview_catalog_service import overview_catalog_service

    tables = overview_catalog_service.get_available_transactional_tables()
    return AvailableTablesResponse(tables=tables)


@router.get("/available-dimensions", response_model=AvailableDimensionsResponse)
async def get_available_dimensions():
    """Return distinct dimensions from the overview catalog."""
    from services.overview_catalog_service import overview_catalog_service

    dims = overview_catalog_service.get_available_dimensions()
    return AvailableDimensionsResponse(dimensions=dims)


@router.get("/table-columns/{table_name}", response_model=TableColumnsListResponse)
async def get_table_columns_for_mt(table_name: str):
    """Return source columns for the selected fact table via direct Fabric schema access."""
    try:
        cols = _get_live_fact_table_columns(table_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return TableColumnsListResponse(table=table_name, columns=cols)


@router.get("/table-sample", response_model=TableSampleResponse)
async def get_table_sample(
    table: str = Query(..., description="Transactional table name"),
    column: str = Query(..., description="Column name"),
    limit: Optional[int] = Query(None, ge=1, le=5000, description="Optional max distinct values to return after the full distinct scan"),
    fast: bool = Query(True, description="If True, read the top SQL rows from the Fabric SQL endpoint for fast sampling"),
):
    """
    Return distinct values from a transactional table column.
    Used to compute werte_overlap on the fly when sample_values are not provided by the client.
    With fast=True (default) reads the full DISTINCT set via the Fabric SQL endpoint before falling back to parquet files.
    """
    from services.fabric_client import fabric_client

    try:
        allowed_cols = set(_get_live_fact_table_columns(table))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if column not in allowed_cols:
        raise HTTPException(status_code=404, detail=f"Column '{column}' not found in table '{table}'.")

    if not fabric_client.is_connected():
        raise HTTPException(status_code=503, detail="Fabric not connected.")

    ws = settings.FABRIC_ENGINES_WORKSPACE
    lh = settings.FABRIC_ENGINES_LAKEHOUSE

    if fast:
        try:
            all_vals = fabric_client.read_column_values_sampled(
                table,
                column,
                max_values=None,
                workspace=ws,
                lakehouse=lh,
                full_scan=True,
            )
            vals = all_vals[:limit] if limit is not None else all_vals
            return TableSampleResponse(
                table=table,
                column=column,
                sample_values=vals,
                total_distinct=len(all_vals),
            )
        except Exception as exc:
            logger.warning("Fast column sampling failed for '%s.%s', falling back to full read: %s", table, column, exc)

    # Full-table fallback (or fast=False requested explicitly)
    try:
        df = fabric_client.read_delta_table(table, workspace=ws, lakehouse=lh)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read table: {exc}") from exc

    if column not in df.columns:
        raise HTTPException(status_code=404, detail=f"Column '{column}' not in table.")

    all_vals = df[column].dropna().astype(str).unique().tolist()
    vals = all_vals[:limit] if limit is not None else all_vals
    return TableSampleResponse(
        table=table,
        column=column,
        sample_values=vals,
        total_distinct=len(all_vals),
    )


@router.get("/debug-chat")
async def debug_chat():
    """Temporary: return the raw GPT-5 response so we can inspect content/reasoning_content."""
    from config import settings
    from openai import AzureOpenAI

    if not settings.NEXUS_ONEAPI_KEY:
        raise HTTPException(status_code=503, detail="NEXUS_ONEAPI_KEY not configured")

    client = AzureOpenAI(
        api_key=settings.NEXUS_ONEAPI_KEY,
        azure_endpoint=settings.NEXUS_OPENAI_ENDPOINT,
        api_version=settings.NEXUS_OPENAI_API_VERSION,
    )
    resp = client.chat.completions.create(
        model=settings.OPENAI_CHAT_MODEL,
        messages=[
            {"role": "system", "content": "Du bist ein Experte fuer SAP-Datenintegration. Antworte immer auf Deutsch in 2-3 praegnanten Saetzen ohne Aufzaehlung."},
            {"role": "user", "content": "Erklaere, warum die Mapping-Tabelle 'mt_sales_level' fuer die Quellspalte 'sales_level' (Dimension: 'Sales Level') empfohlen wird. Score: 0.87. Merkmale: Dimensionsuebereinstimmung=0.95, Spaltenaehnlichkeit=0.82, Semantische Aehnlichkeit=0.91."},
        ],
    )
    choice = resp.choices[0] if resp.choices else None
    return {
        "finish_reason": choice.finish_reason if choice else None,
        "content": choice.message.content if choice else None,
        "reasoning_content": getattr(choice.message, "reasoning_content", "ATTR_NOT_PRESENT") if choice else None,
        "message_fields": list(vars(choice.message).keys()) if choice else [],
        "model": resp.model,
        "usage": resp.usage.model_dump() if resp.usage else None,
    }


@router.get("/ai-status", response_model=AiStatusResponse)
async def get_ai_status():
    """
    Return a cheap local readiness snapshot without triggering live upstream
    requests against Nexus, Fabric, or other external services.
    """
    from config import settings
    from services.model_service import model_service

    result = AiStatusResponse(
        embedding_ok=False,
        chat_ok=False,
        fabric_ok=False,
        embedding_model=settings.EMBEDDING_MODEL,
        chat_model=settings.OPENAI_CHAT_MODEL,
        endpoint=settings.NEXUS_OPENAI_ENDPOINT,
    )

    embedding_configured = bool(
        settings.NEXUS_ONEAPI_KEY
        and settings.NEXUS_OPENAI_ENDPOINT
        and settings.EMBEDDING_MODEL
    )
    if embedding_configured:
        result.embedding_ok = True
    else:
        result.embedding_error = "Embedding runtime not fully configured"

    chat_configured = bool(
        settings.NEXUS_ONEAPI_KEY
        and settings.NEXUS_OPENAI_ENDPOINT
        and settings.OPENAI_CHAT_MODEL
    )
    if chat_configured:
        result.chat_ok = True
    else:
        result.chat_error = "Chat runtime not fully configured"

    fabric_configured = bool(
        settings.AZURE_TENANT_ID
        and settings.AZURE_CLIENT_ID
        and settings.AZURE_CLIENT_SECRET
    )
    fabric_data_loaded = (
        model_service.targets_df is not None
        and model_service.scopes_df is not None
        and bool(model_service.table_columns)
    )
    if fabric_configured and fabric_data_loaded:
        result.fabric_ok = True
    elif not fabric_configured:
        result.fabric_error = "Fabric credentials not configured"
    else:
        result.fabric_error = "Fabric-backed reference data not loaded"

    result.mt_model_ready = model_service.mt_inference_enabled()
    result.mapping_model_ready = bool(model_service.trees)
    result.chat_finish_reason = "not_probed"
    result.chat_content_preview = "local readiness only"

    return result
