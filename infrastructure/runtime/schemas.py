from pydantic import BaseModel, Field, field_validator
from typing import Dict, List, Optional


def _normalize_language_code(value: str | None) -> str:
    normalized = str(value or "de").strip().lower()
    return "en" if normalized.startswith("en") else "de"


# ── AI / Genai-Nexus Status ──────────────────────────────────

class AiStatusResponse(BaseModel):
    embedding_ok: bool
    chat_ok: bool
    fabric_ok: bool = False
    embedding_model: str
    chat_model: str
    endpoint: str
    embedding_error: Optional[str] = None
    chat_error: Optional[str] = None
    fabric_error: Optional[str] = None
    chat_content_preview: Optional[str] = None  # first 200 chars of the reply (diagnostic)
    chat_finish_reason: Optional[str] = None    # finish_reason returned by the model
    mt_model_ready: bool = False                # scope-selection GBT model loaded
    mapping_model_ready: bool = False            # value-mapping GBT model loaded


# ── Suggestions ──────────────────────────────────────────────

class SuggestionRequest(BaseModel):
    source_values: List[str] = Field(..., min_length=1)
    mapping_table_name: Optional[str] = None
    dimension: Optional[str] = None
    source_column_name: Optional[str] = None
    target_column_name: Optional[str] = None
    source_system_hint: Optional[str] = None
    transactional_table_name: Optional[str] = None
    language: str = Field("de", pattern=r"^(de|en)$")

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, value: str | None) -> str:
        return _normalize_language_code(value)


class CandidateResult(BaseModel):
    target_value: str
    score: float
    rank: int


class SourceSuggestion(BaseModel):
    source_value: str
    candidates: List[CandidateResult]


# ── Feedback ─────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    source_value: str
    suggested_target: str
    action: str = Field(..., pattern=r"^(accept|reject|correct)$")
    corrected_value: Optional[str] = None
    user_id: str
    # Session context — used to enrich training data
    mapping_table: Optional[str] = None
    dimension: Optional[str] = None
    source_column: Optional[str] = None
    note: Optional[str] = None      # optional free-text comment from the expert


class FeedbackEntry(BaseModel):
    id: str
    source_value: str
    suggested_target: str
    action: str
    corrected_value: Optional[str] = None
    user_id: str
    timestamp: str
    mapping_table: Optional[str] = None
    dimension: Optional[str] = None
    source_column: Optional[str] = None


class FeedbackResponse(BaseModel):
    success: bool
    feedback_id: str


class FeedbackListResponse(BaseModel):
    feedback: List[FeedbackEntry]
    total: int


# ── Scope-Level Feedback ─────────────────────────────────────

class MTFeedbackRequest(BaseModel):
    transactional_table: str
    dimension: str
    column_name: Optional[str] = None
    recommended_mapping_table: str
    recommended_type: str
    action: str = Field(..., pattern=r"^(accept|reject|correct)$")
    corrected_mapping_table: Optional[str] = None  # set when action == "correct"
    user_id: str
    note: Optional[str] = None      # optional free-text comment from the expert


class MTFeedbackEntry(BaseModel):
    id: str
    transactional_table: str
    dimension: str
    column_name: Optional[str] = None
    recommended_mapping_table: str
    recommended_type: str
    action: str
    corrected_mapping_table: Optional[str] = None
    corrected_mapping_table_normalized: Optional[str] = None
    user_id: str
    timestamp: str


class MTFeedbackResponse(BaseModel):
    success: bool
    feedback_id: str


class MTFeedbackListResponse(BaseModel):
    feedback: List[MTFeedbackEntry]
    total: int


class MTTypeFeedbackRequest(BaseModel):
    """Feedback that the recommended mapping type was wrong."""
    transactional_table: str
    dimension: str
    column_name: Optional[str] = None
    recommended_type: str   # the mapping type the system suggested
    correct_type: str       # what the expert identifies as correct
    user_id: str


class MTColumnFeedbackRequest(BaseModel):
    """Feedback confirming or correcting which source column was used for the recommendation."""
    transactional_table: str
    dimension: str
    column_name: str        # the source column that was confirmed / corrected
    was_correct: bool       # True = column recommendation was correct
    user_id: str


# ── Model Status ─────────────────────────────────────────────

class ModelStatusResponse(BaseModel):
    model_name: str
    model_uuid: str
    loaded_at: str
    num_targets: int
    num_scopes: int
    model_feature_count: int = 0
    model_feature_compatible: bool = False
    overview_loaded: bool = False
    table_columns_loaded: int = 0
    mt_model_loaded: bool = False
    mt_model_name: str = ""
    mt_model_uuid: str = ""
    mt_model_feature_count: int = 0


# ── Scopes ───────────────────────────────────────────────────

class ScopeEntry(BaseModel):
    mapping_table_name: str
    dimension: str
    source_system_hint: Optional[str] = None
    source_column_name: Optional[str] = None
    target_column_name: Optional[str] = None
    transactional_table_name: Optional[str] = None
    observation_count: Optional[int] = None
    request_count: Optional[int] = None
    target_count: Optional[int] = None


class ScopeListResponse(BaseModel):
    scopes: List[ScopeEntry]


# ── Columns (from overview table) ────────────────────────────

class ColumnEntry(BaseModel):
    transactional_data_table_name: str
    dimension: str
    mapping_input_parameter: str
    fabric_table_name_map: Optional[str] = None


class ColumnsListResponse(BaseModel):
    columns: List[ColumnEntry]


# ── Table Columns (transactional table schemas) ─────────────

class TableColumnsResponse(BaseModel):
    """Maps transactional table name → list of column names."""
    table_columns: dict[str, list[str]]


# ── Scope Selection (Mapping-Table Recommendation) ─────────

class ScopeRecommendationRequest(BaseModel):
    transactional_table: str
    column_name: str
    dimension: str
    sample_values: Optional[List[str]] = None
    language: str = Field("de", pattern=r"^(de|en)$")

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, value: str | None) -> str:
        return _normalize_language_code(value)


class ScopeRecommendationFeatures(BaseModel):
    dimension_match: float
    scope_dim_exact: float
    system_match: float
    col_name_sim: float
    token_jaccard_col: float
    value_overlap: float
    dim_embedding_sim: float
    col_dim_embedding_sim: float
    neighbor_dim_support: float
    embedding_sim: float


class ScopeRecommendation(BaseModel):
    mapping_table: str
    dimension: str
    score: float
    rank: int
    features: ScopeRecommendationFeatures
    explanation: Optional[str] = None


class ScopeRecommendationResponse(BaseModel):
    recommendations: List[ScopeRecommendation]
    model_version: str
    scoring_mode: str  # "gbt" | "weighted_sum"


class AvailableTablesResponse(BaseModel):
    tables: List[str]


class AvailableDimensionsResponse(BaseModel):
    dimensions: List[str]


class TableSampleResponse(BaseModel):
    table: str
    column: str
    sample_values: List[str]
    total_distinct: int


class TableColumnsListResponse(BaseModel):
    table: str
    columns: List[str]


# ── Dual-Level Mapping Recommendation ───────────────────────

class MappingRecommendationRequest(BaseModel):
    transactional_table: str
    dimension: str
    column_name: Optional[str] = None
    sample_values: Optional[List[str]] = None
    top_columns: int = Field(3, ge=1, le=10)
    top_tables: int = Field(3, ge=1, le=20)
    language: str = Field("de", pattern=r"^(de|en)$")

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, value: str | None) -> str:
        return _normalize_language_code(value)


class ColumnFeatures(BaseModel):
    semantic_col_dim_sim: float
    name_pattern_sim: float
    scope_col_dim_match: float
    value_overlap_signal: float
    value_semantic_sim: float


class DerivationSuggestion(BaseModel):
    dimension: str
    transactional_data_table_name: str
    derivation_logic: Optional[str] = None
    derivation_logic_code: Optional[str] = None
    mapping_input_parameter: Optional[str] = None
    score: float
    match_type: str


class DefinedValueSuggestion(BaseModel):
    dimension: str
    transactional_data_table_name: str
    defined_values: Optional[str] = None
    score: float
    match_type: str


class TypeRecommendation(BaseModel):
    mapping_type: str
    type_score: float
    type_rank: int
    derivation_suggestions: Optional[List[DerivationSuggestion]] = None
    defined_value_suggestions: Optional[List[DefinedValueSuggestion]] = None


class ColumnRecommendation(BaseModel):
    column_name: str
    column_score: float
    column_rank: int
    column_features: ColumnFeatures
    mapping_tables: List[ScopeRecommendation]
    is_exact_match: bool = False  # True when column comes from overview / scope catalog


class MappingRecommendationResponse(BaseModel):
    column_recommendations: List[ColumnRecommendation]
    type_recommendations: List[TypeRecommendation]
    explanation: Optional[str] = None
    primary_type: Optional[str] = None
    model_version: str
    scoring_mode: str
    dimension_is_new: bool


class SuggestionResponse(BaseModel):
    suggestions: List[SourceSuggestion]
    model_version: str
    explanation: Optional[str] = None
    type_recommendations: List[TypeRecommendation] = Field(default_factory=list)
    primary_type: Optional[str] = None
    resolved_mapping_table_name: Optional[str] = None
    resolved_transactional_table_name: Optional[str] = None
    resolved_dimension: Optional[str] = None
    resolved_source_column_name: Optional[str] = None
    dimension_is_new: bool = False
    scoring_mode: str = ""


# ── SQL Endpoint Diagnostics ─────────────────────────────────

class SqlEndpointDistinctTestRequest(BaseModel):
    server: str
    database: str
    schema: str = "dbo"
    table: str
    column: str
    top: Optional[int] = None
    driver: str = "ODBC Driver 18 for SQL Server"


class SqlEndpointDistinctTestResponse(BaseModel):
    success: bool
    server: str
    database: str
    schema: str
    table: str
    column: str
    top: Optional[int] = None
    driver: str
    query: Optional[str] = None
    auth_seconds: Optional[float] = None
    connect_seconds: Optional[float] = None
    query_seconds: Optional[float] = None
    row_count: int = 0
    values: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class SqlEndpointTableEntry(BaseModel):
    schema: str
    table: str
    full_name: str


class SqlEndpointTableCatalogResponse(BaseModel):
    server: str
    database: str
    driver: str
    default_schema: str
    default_table: str
    tables: List[SqlEndpointTableEntry]


class SqlEndpointColumnsResponse(BaseModel):
    server: str
    database: str
    schema: str
    table: str
    default_column: Optional[str] = None
    columns: List[str] = Field(default_factory=list)


class MtValuesResponse(BaseModel):
    mt_name: str
    columns: List[str]
    rows: List[dict]
    total_rows: int
    distinct_comparison_values: List[str] = Field(default_factory=list)
