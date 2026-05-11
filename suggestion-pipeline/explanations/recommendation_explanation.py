"""Explanation component — LLM-backed justification with deterministic fallback (Sec. 4.3).

The explanation model (gpt-5.1 via an enterprise-internal OpenAI-compatible
endpoint) transforms pre-computed scoring signals into a human-readable
rationale.  When the LLM is unavailable, a deterministic template is used.
"""

from typing import Any, Dict, List

from config import settings


def fallback_explanation(
    primary_type: str,
    type_recommendations: List[Dict[str, Any]],
    resolved_mapping_table_name: str = "",
) -> str:
    top_type = next(
        (
            item
            for item in sorted(type_recommendations or [], key=lambda row: row.get("type_rank", 99))
            if item.get("mapping_type") == primary_type
        ),
        {},
    )
    score = float(top_type.get("type_score") or 0.0)
    artifact = resolved_mapping_table_name or primary_type
    return (
        "BEGRUENDUNG: Die Empfehlung priorisiert "
        f"{primary_type} mit Score {score:.2f}. Das konkret ausgewaehlte Artefakt ist {artifact}. "
        "KONTEXT: Die Bewertung kombiniert Tabellen-, Dimensions-, Spalten- und Wertsignale."
    )


def generate_value_mapping_explanation(
    request: Any,
    primary_type: str,
    type_recommendations: List[Dict[str, Any]],
    resolved_mapping_table_name: str,
) -> str:
    """Create a concise expert-facing explanation for a type-aware recommendation."""
    fallback = fallback_explanation(
        primary_type,
        type_recommendations,
        resolved_mapping_table_name,
    )
    if not settings.NEXUS_ONEAPI_KEY:
        return fallback

    top_type = next(
        (
            item
            for item in sorted(type_recommendations or [], key=lambda row: row.get("type_rank", 99))
            if item.get("mapping_type") == primary_type
        ),
        {},
    )
    runner_up = next(
        (
            item
            for item in sorted(type_recommendations or [], key=lambda row: row.get("type_rank", 99))
            if item.get("mapping_type") != primary_type
        ),
        {},
    )
    context_lines = [
        f"transactional_table={request.transactional_table_name or 'n/a'}",
        f"dimension={request.dimension or 'n/a'}",
        f"source_column={request.source_column_name or 'n/a'}",
        f"primary_type={primary_type}",
        f"primary_type_score={float(top_type.get('type_score', 0.0)):.4f}",
        f"runner_up_type={runner_up.get('mapping_type', 'none')}",
        f"runner_up_score={float(runner_up.get('type_score', 0.0)):.4f}",
        f"resolved_mapping_table={resolved_mapping_table_name or 'n/a'}",
    ]

    try:
        from openai import AzureOpenAI

        client = AzureOpenAI(
            api_key=settings.NEXUS_ONEAPI_KEY,
            azure_endpoint=settings.NEXUS_OPENAI_ENDPOINT,
            api_version=settings.NEXUS_OPENAI_API_VERSION,
        )
        system_msg = (
            "Du erklaerst eine typbewusste Value-Mapping-Empfehlung an ERP-Fachexperten. "
            "Nutze exakt diese zwei Abschnitte und kein Markdown: BEGRUENDUNG und KONTEXT. "
            "Nenne keine rohen Scores im finalen Text."
        )
        user_msg = (
            "Nutze den folgenden Kontext und antworte mit den geforderten Abschnittsmarkern.\n"
            + "\n".join(context_lines)
        )
        response = client.chat.completions.create(
            model=settings.OPENAI_CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        )
        content = (response.choices[0].message.content or "") if response.choices else ""
        if content and "BEGRUENDUNG:" in content and "KONTEXT:" in content:
            return content.strip()
    except Exception:
        return fallback

    return fallback
