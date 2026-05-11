import asyncio
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException

from config import settings
from models.schemas import SuggestionRequest, SuggestionResponse

router = APIRouter(tags=["suggestions"])

logger = logging.getLogger(__name__)


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def _has_candidates(entry: Dict[str, Any]) -> bool:
    return bool((entry or {}).get("candidates"))


def _top_mapping_table(column_recommendations: List[Dict[str, Any]]) -> str:
    for column in column_recommendations or []:
        mapping_tables = column.get("mapping_tables") or []
        if mapping_tables:
            return _clean_text(mapping_tables[0].get("mapping_table"))
    return ""


def _top_non_mt_item(primary_type: str, type_recommendations: List[Dict[str, Any]]) -> Dict[str, Any]:
    for recommendation in type_recommendations or []:
        if recommendation.get("mapping_type") != primary_type:
            continue
        if primary_type == "derivation":
            items = recommendation.get("derivation_suggestions") or []
            return items[0] if items else {}
        if primary_type == "defined_value":
            items = recommendation.get("defined_value_suggestions") or []
            return items[0] if items else {}
    return {}


def _build_value_mapping_fallback_explanation(
    req: SuggestionRequest,
    primary_type: str,
    type_recommendations: List[Dict[str, Any]],
    resolved_mapping_table_name: str,
) -> str:
    runner_up = next(
        (tr for tr in sorted(type_recommendations or [], key=lambda item: item.get("type_rank", 99)) if tr.get("mapping_type") != primary_type),
        None,
    )
    runner_up_label = runner_up.get("mapping_type") if runner_up else ""

    if primary_type == "mapping_table":
        top_mt = resolved_mapping_table_name or req.mapping_table_name or "die bestplatzierte Mapping-Tabelle"
        return (
            f"BEGRUENDUNG: Fuer die Kombination aus Tabelle {req.transactional_table_name} und Dimension {req.dimension} wurde der Mapping-Table-Pfad bevorzugt; als bester Kandidat wurde {top_mt} fuer die Wertezuordnung ausgewaehlt. "
            f"KONTEXT: Die Typentscheidung fiel zugunsten von Mapping Table{' gegen ' + runner_up_label if runner_up_label else ''}; die eigentlichen Zielwertvorschlaege werden deshalb aus der ausgewaehlten Mapping-Tabelle abgeleitet."
        )

    top_item = _top_non_mt_item(primary_type, type_recommendations)
    match_type = _clean_text(top_item.get("match_type")) or "semantic"
    if primary_type == "derivation":
        logic_label = _clean_text(top_item.get("derivation_logic")) or _clean_text(top_item.get("derivation_logic_code")) or "eine passende Ableitungslogik"
        return (
            f"BEGRUENDUNG: Fuer die Kombination aus Tabelle {req.transactional_table_name} und Dimension {req.dimension} wurde der Typ Derivation Logic bevorzugt; als bester Vorschlag wurde {logic_label} mit Match-Typ {match_type} identifiziert. "
            f"KONTEXT: Die Typentscheidung fiel zugunsten von Derivation Logic{' gegen ' + runner_up_label if runner_up_label else ''}; statt einzelner Zielwerte wird deshalb die fachlich naechste Ableitungslogik aus dem Overview-Katalog vorgeschlagen."
        )

    defined_values = _clean_text(top_item.get("defined_values")) or "einen passenden Fixed-Value-Eintrag"
    return (
        f"BEGRUENDUNG: Fuer die Kombination aus Tabelle {req.transactional_table_name} und Dimension {req.dimension} wurde der Typ Defined Value bevorzugt; als bester Vorschlag wurde {defined_values} mit Match-Typ {match_type} identifiziert. "
        f"KONTEXT: Die Typentscheidung fiel zugunsten von Defined Value{' gegen ' + runner_up_label if runner_up_label else ''}; statt eines Mapping-Table-Lookups wird deshalb der naechste bekannte Fixed-Value-Eintrag aus dem Overview-Katalog angezeigt."
    )


def _generate_value_mapping_explanation(
    req: SuggestionRequest,
    primary_type: str,
    type_recommendations: List[Dict[str, Any]],
    resolved_mapping_table_name: str,
) -> str:
    fallback = _build_value_mapping_fallback_explanation(
        req,
        primary_type,
        type_recommendations,
        resolved_mapping_table_name,
    )

    if not settings.NEXUS_ONEAPI_KEY:
        return fallback

    top_type = next(
        (tr for tr in sorted(type_recommendations or [], key=lambda item: item.get("type_rank", 99)) if tr.get("mapping_type") == primary_type),
        {},
    )
    runner_up = next(
        (tr for tr in sorted(type_recommendations or [], key=lambda item: item.get("type_rank", 99)) if tr.get("mapping_type") != primary_type),
        {},
    )
    top_logic = _top_non_mt_item(primary_type, type_recommendations)

    context_lines = [
        f"transactional_table={req.transactional_table_name or 'n/a'}",
        f"dimension={req.dimension or 'n/a'}",
        f"source_column={req.source_column_name or 'n/a'}",
        f"source_system={req.source_system_hint or 'n/a'}",
        f"primary_type={primary_type}",
        f"primary_type_score={float(top_type.get('type_score', 0.0)):.4f}",
        f"runner_up_type={runner_up.get('mapping_type', 'none')}",
        f"runner_up_score={float(runner_up.get('type_score', 0.0)):.4f}",
        f"resolved_mapping_table={resolved_mapping_table_name or 'n/a'}",
        f"derivation_logic={_clean_text(top_logic.get('derivation_logic') or top_logic.get('derivation_logic_code')) or 'n/a'}",
        f"defined_values={_clean_text(top_logic.get('defined_values')) or 'n/a'}",
        f"match_type={_clean_text(top_logic.get('match_type')) or 'n/a'}",
    ]

    try:
        from openai import AzureOpenAI

        client = AzureOpenAI(
            api_key=settings.NEXUS_ONEAPI_KEY,
            azure_endpoint=settings.NEXUS_OPENAI_ENDPOINT,
            api_version=settings.NEXUS_OPENAI_API_VERSION,
        )
        if req.language == "en":
            system_msg = (
                "You explain a type-aware value-mapping recommendation to ERP domain experts. "
                "Use exactly these two sections and no Markdown: BEGRUENDUNG and KONTEXT. "
                "BEGRUENDUNG must explain why the winning type and concrete artifact fit best. "
                "KONTEXT must mention runner-up type, limitation, or why the chosen artifact is shown instead of another path. "
                "Do not explain basic business concepts or show raw scores."
            )
            user_msg = "Use the following context and answer in English with the required section markers.\n" + "\n".join(context_lines)
        else:
            system_msg = (
                "Du erklaerst eine typbewusste Value-Mapping-Empfehlung an ERP-Fachexperten. "
                "Nutze exakt diese zwei Abschnitte und kein Markdown: BEGRUENDUNG und KONTEXT. "
                "BEGRUENDUNG muss erklaeren, warum der Gewinner-Typ und das konkrete Artefakt am besten passen. "
                "KONTEXT muss einen Runner-up, eine Einschraenkung oder den Grund nennen, warum genau dieser Pfad angezeigt wird. "
                "Keine fachlichen Grunderklaerungen und keine rohen Scores."
            )
            user_msg = "Nutze den folgenden Kontext und antworte mit den geforderten Abschnittsmarkern.\n" + "\n".join(context_lines)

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
        logger.warning("Value mapping explanation failed: %s", exc, exc_info=True)

    return fallback


@router.post("/suggestions", response_model=SuggestionResponse)
async def get_suggestions(req: SuggestionRequest):
    """Compute value-mapping suggestions plus mapping-type recommendations."""
    from services.model_service import model_service
    from services.scope_recommender_service import scope_recommender_service

    if not req.source_values:
        raise HTTPException(status_code=422, detail="At least one source value is required.")

    if not req.dimension:
        raise HTTPException(status_code=422, detail="Provide 'dimension' for value mapping.")

    if not req.transactional_table_name:
        raise HTTPException(status_code=422, detail="Provide 'transactional_table_name' for value mapping.")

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

    type_recommendations = recommendation_result.get("type_recommendations") or []
    primary_type = _clean_text(recommendation_result.get("primary_type")) or "mapping_table"
    column_recommendations = recommendation_result.get("column_recommendations") or []

    resolved_mapping_table_name = _clean_text(req.mapping_table_name) or _top_mapping_table(column_recommendations)
    resolved_transactional_table_name = _clean_text(req.transactional_table_name)
    resolved_dimension = _clean_text(req.dimension)
    resolved_source_column_name = _clean_text(req.source_column_name)
    if not resolved_source_column_name and column_recommendations:
        resolved_source_column_name = _clean_text(column_recommendations[0].get("column_name"))

    suggestions: List[Dict[str, Any]] = []
    if primary_type == "mapping_table":
        prediction_scope = {
            "mapping_table_name": resolved_mapping_table_name or None,
            "dimension": resolved_dimension or None,
            "source_column_name": resolved_source_column_name or None,
            "target_column_name": req.target_column_name,
            "source_system_hint": req.source_system_hint,
            "transactional_table_name": resolved_transactional_table_name or None,
        }
        suggestions = await asyncio.to_thread(model_service.predict, req.source_values, prediction_scope)
        suggestions = [entry for entry in suggestions if _has_candidates(entry)]

    explanation = _clean_text(recommendation_result.get("explanation"))
    if not explanation:
        explanation = await asyncio.to_thread(
            _generate_value_mapping_explanation,
            req,
            primary_type,
            type_recommendations,
            resolved_mapping_table_name,
        )

    scoring_mode = "gbt" if primary_type == "mapping_table" and model_service.model_uuid else ""
    return SuggestionResponse(
        suggestions=suggestions,
        model_version=model_service.model_uuid if primary_type == "mapping_table" else "",
        explanation=explanation,
        type_recommendations=type_recommendations,
        primary_type=primary_type,
        resolved_mapping_table_name=resolved_mapping_table_name or None,
        resolved_transactional_table_name=resolved_transactional_table_name or None,
        resolved_dimension=resolved_dimension or None,
        resolved_source_column_name=resolved_source_column_name or None,
        dimension_is_new=bool(recommendation_result.get("dimension_is_new", False)),
        scoring_mode=scoring_mode,
    )
