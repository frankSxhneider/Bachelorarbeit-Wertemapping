"""Runtime configuration — environment variables for the prototype (Sec. 5.1)."""

import os
from pathlib import Path

_BASE = Path(__file__).resolve().parent


def _parse_csv_env(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "")
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(",") if part.strip())


class Settings:
    MODEL_PATH: str = os.getenv("MODEL_PATH", str(_BASE / "resources" / "model.json"))
    DATA_DIR: str = os.getenv("DATA_DIR", str(_BASE / "resources" / "data"))
    FEEDBACK_FILE: str = os.getenv("FEEDBACK_FILE", str(_BASE / "resources" / "data" / "feedback.json"))
    TOP_N_SUGGESTIONS: int = int(os.getenv("TOP_N_SUGGESTIONS", "5"))

    AZURE_TENANT_ID: str = os.getenv("AZURE_TENANT_ID", "")
    AZURE_CLIENT_ID: str = os.getenv("AZURE_CLIENT_ID", "")
    AZURE_CLIENT_SECRET: str = os.getenv("AZURE_CLIENT_SECRET", "")

    ONELAKE_ACCOUNT_URL: str = "https://onelake.dfs.fabric.microsoft.com"
    FABRIC_WORKSPACE_NAME: str = os.getenv("FABRIC_WORKSPACE_NAME", "")
    FABRIC_LAKEHOUSE: str = os.getenv("FABRIC_LAKEHOUSE", "")
    FABRIC_MLMODEL_ITEM: str = os.getenv("FABRIC_MLMODEL_ITEM", "MOD_value_mapping.MLModel")
    FABRIC_MLMODEL_ITEM_FALLBACKS: tuple[str, ...] = _parse_csv_env("FABRIC_MLMODEL_ITEM_FALLBACKS")

    FABRIC_TARGETS_TABLE: str = os.getenv("FABRIC_TARGETS_TABLE", "ml_value_mapping_targets")
    FABRIC_SCOPES_TABLE: str = os.getenv("FABRIC_SCOPES_TABLE", "ml_value_mapping_scope_catalog")
    FABRIC_OBSERVATIONS_TABLE: str = os.getenv("FABRIC_OBSERVATIONS_TABLE", "ml_value_mapping_observations")
    FABRIC_COMBINED_OVERVIEW_TABLE: str = os.getenv("FABRIC_COMBINED_OVERVIEW_TABLE", "overview_testing_combined_logic")
    FABRIC_OVERVIEW_TABLE: str = os.getenv("FABRIC_OVERVIEW_TABLE", "overview_mapping_table_logic")
    FABRIC_DERIVATION_TABLE: str = os.getenv("FABRIC_DERIVATION_TABLE", "overview_derivation_logic")
    FABRIC_DEFINED_VALUE_TABLE: str = os.getenv("FABRIC_DEFINED_VALUE_TABLE", "overview_defined_value_logic")

    FABRIC_ENGINES_WORKSPACE: str = os.getenv("FABRIC_ENGINES_WORKSPACE", "")
    FABRIC_ENGINES_LAKEHOUSE: str = os.getenv("FABRIC_ENGINES_LAKEHOUSE", "")
    FAST_SAMPLE_PARQUET_FILES: int = int(os.getenv("FAST_SAMPLE_PARQUET_FILES", "4"))
    FABRIC_SQL_SERVER: str = os.getenv("FABRIC_SQL_SERVER", "")
    FABRIC_SQL_DATABASE: str = os.getenv("FABRIC_SQL_DATABASE", "")
    FABRIC_SQL_SCHEMA: str = os.getenv("FABRIC_SQL_SCHEMA", "dbo")
    FABRIC_SQL_TABLE: str = os.getenv("FABRIC_SQL_TABLE", "")
    FABRIC_SQL_COLUMN: str = os.getenv("FABRIC_SQL_COLUMN", "")
    FABRIC_SQL_TOP_N: int = int(os.getenv("FABRIC_SQL_TOP_N", "50"))
    FABRIC_SQL_SAMPLE_ROWS: int = int(os.getenv("FABRIC_SQL_SAMPLE_ROWS", "2000"))
    FABRIC_SQL_DRIVER: str = os.getenv("FABRIC_SQL_DRIVER", "ODBC Driver 18 for SQL Server")

    BLUEPRINT_TABLE_MAP: dict = {
        "Account Standard": ("account_standard", "text"),
        "Business Category": ("business_category", "text"),
        "Consolidated": ("consolidation", "text"),
        "Consolidation Unit": ("consolidation_unit", "text"),
        "Country": ("country", "text"),
        "Currency": ("currency", "text"),
        "Currency Type": ("currency_type", "text"),
        "Distribution Channel": ("distribution_channel", "text"),
        "FX Rate Type": ("fx_rate_type", "text"),
        "Info Month": ("info_month", "text"),
        "Info Year": ("info_year", "text"),
        "Legal Entity": ("legal_entity", "text"),
        "Partner": ("partner", "text"),
        "Planning Phase": ("planning_phase", "text"),
        "Plant": ("plant", "plant_text"),
        "Process": ("process", "text"),
        "Product": ("product", "text"),
        "Rep. Item": ("report_item", "text"),
        "Ressort": ("ressort", "text"),
        "Sales Level": ("sales_level", "text"),
        "Segment": ("segment", "text"),
        "Steering Market": ("steering_market", "text"),
        "Value Type": ("value_type", "text"),
        "Var/Fix Costs": ("var_fix_costs", "text"),
    }
    BLUEPRINT_TABLE_PREFIX: str = "il_eng_200_dim_tb_cid_"
    BLUEPRINT_TABLE_SUFFIX: str = "_text_blueprint"

    FABRIC_MT_MATCHING_MODEL_ITEM: str = os.getenv("FABRIC_MT_MATCHING_MODEL_ITEM", "MOD_mapping_table_match.MLModel")
    FABRIC_MT_MATCHING_MODEL_ITEM_FALLBACKS: tuple[str, ...] = _parse_csv_env("FABRIC_MT_MATCHING_MODEL_ITEM_FALLBACKS")
    MT_MODEL_PATH: str = os.getenv("MT_MODEL_PATH", str(_BASE / "resources" / "mt_model.json"))
    FABRIC_MT_FEEDBACK_TABLE: str = os.getenv("FABRIC_MT_FEEDBACK_TABLE", "ml_mapping_table_match_feedback")
    FABRIC_VALUE_FEEDBACK_TABLE: str = os.getenv("FABRIC_VALUE_FEEDBACK_TABLE", "ml_value_feedback_global")
    FABRIC_MT_NOTE_TRAINING_TABLE: str = os.getenv("FABRIC_MT_NOTE_TRAINING_TABLE", "ml_mapping_table_match_note_training_pairs")

    NEXUS_ONEAPI_KEY: str = os.getenv("NEXUS_ONEAPI_KEY", "")
    NEXUS_OPENAI_ENDPOINT: str = os.getenv("NEXUS_OPENAI_ENDPOINT", "")
    NEXUS_OPENAI_API_VERSION: str = os.getenv("NEXUS_OPENAI_API_VERSION", "2024-10-21")
    OPENAI_CHAT_MODEL: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-5.1")
    OPENAI_CLIENT_TIMEOUT_SEC: float = float(os.getenv("OPENAI_CLIENT_TIMEOUT_SEC", "45"))
    LLM_EXPLANATION_TIMEOUT_SEC: int = int(os.getenv("LLM_EXPLANATION_TIMEOUT_SEC", "45"))
    FABRIC_SAMPLE_TIMEOUT_SEC: int = int(os.getenv("FABRIC_SAMPLE_TIMEOUT_SEC", "45"))
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")


settings = Settings()
