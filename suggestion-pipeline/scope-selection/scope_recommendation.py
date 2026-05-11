"""Scope selection and mapping-type decision flow (Sec. 4.2).

Orchestrates the first pipeline stage: given a transactional table and
dimension, the module discovers relevant source columns, recommends the
best-fitting mapping context (table + type), and delegates to the
scope-recommender service for scoring and ranking.
"""

from typing import Dict, List, Optional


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
    """Recommend a mapping strategy and, when needed, concrete mapping tables."""
    if not self._is_initialized:
        self.startup()
        if not self._is_initialized:
            return {"column_recommendations": [], "type_recommendations": []}

    exact_overview_result = self._build_exact_overview_result(
        transactional_table,
        dimension,
        column_name=column_name,
        top_columns=top_columns,
        language=language,
    )
    if exact_overview_result is not None:
        return exact_overview_result

    from services.model_service import model_service

    deriv_suggestions = self._merge_ranked_suggestions(
        self._suggest_overview_logic(transactional_table, dimension, "derivation"),
        model_service.suggest_derivation(transactional_table, dimension),
        key_fields=[
            "transactional_data_table_name",
            "dimension",
            "derivation_logic",
            "derivation_logic_code",
            "mapping_input_parameter",
        ],
    )
    dv_suggestions = self._merge_ranked_suggestions(
        self._suggest_overview_logic(transactional_table, dimension, "defined_value"),
        model_service.suggest_defined_value(transactional_table, dimension),
        key_fields=[
            "transactional_data_table_name",
            "dimension",
            "defined_values",
        ],
    )

    if column_name:
        columns = [
            self._build_column_candidate(
                transactional_table,
                column_name,
                dimension.lower().strip(),
                sample_values=sample_values,
            )
        ]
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

    if primary_type == "mapping_table":
        for col_rec in columns:
            col_rec["mapping_tables"] = self.recommend(
                transactional_table=transactional_table,
                column_name=col_rec["column_name"],
                dimension=dimension,
                sample_values=sample_values,
                top_n=top_tables,
            )

    return {
        "column_recommendations": columns,
        "type_recommendations": type_recommendations,
        "primary_type": primary_type,
    }
