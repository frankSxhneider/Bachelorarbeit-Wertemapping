import json
import logging
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional

import pandas as pd

from config import settings

logger = logging.getLogger(__name__)


class OverviewCatalogService:
    SOURCE_DEFINITIONS = {
        "mapping_table": {
            "fabric_table": settings.FABRIC_OVERVIEW_TABLE,
            "parquet": "overview_mapping_table.parquet",
            "csv": "overview_mapping_table.csv",
        },
        "derivation": {
            "fabric_table": settings.FABRIC_DERIVATION_TABLE,
            "parquet": "overview_derivation.parquet",
            "csv": "overview_derivation.csv",
        },
        "defined_value": {
            "fabric_table": settings.FABRIC_DEFINED_VALUE_TABLE,
            "parquet": "overview_defined_value.parquet",
            "csv": "overview_defined_value.csv",
        },
    }

    COMBINED_PARQUET = "overview_dropdown_catalog.parquet"
    COMBINED_CSV = "overview_dropdown_catalog.csv"
    TABLES_JSON = "overview_dropdown_tables.json"
    TABLES_CSV = "overview_dropdown_tables.csv"
    DIMENSIONS_JSON = "overview_dropdown_dimensions.json"
    DIMENSIONS_CSV = "overview_dropdown_dimensions.csv"

    def __init__(self) -> None:
        self.data_dir = Path(settings.DATA_DIR)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._fact_table_columns_cache: Dict[str, List[str]] = {}
        self.combined_df: Optional[pd.DataFrame] = None
        self.available_tables: List[str] = []
        self.available_dimensions: List[str] = []
        self.last_refresh_source: str = "uninitialized"

    @staticmethod
    def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            "transactional_table_name": "transactional_data_table_name",
            "table_name": "transactional_data_table_name",
            "input_parameter": "mapping_input_parameter",
        }
        available = {
            source: target
            for source, target in rename_map.items()
            if source in df.columns and target not in df.columns
        }
        if available:
            df = df.rename(columns=available)
        if "overview_source" not in df.columns and "mapping_type" in df.columns:
            source_map = {
                "mapping table": "mapping_table",
                "mapping": "mapping_table",
                "derivation": "derivation",
                "derivation logic": "derivation",
                "defined value": "defined_value",
                "defined values": "defined_value",
            }
            df["overview_source"] = (
                df["mapping_type"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                .map(lambda value: source_map.get(value, value.replace(" ", "_")))
            )
        return df

    @staticmethod
    def _clean_text(value: object) -> str:
        if pd.isna(value):
            return ""
        return str(value).strip()

    def _parquet_path(self, source_name: str) -> Path:
        return self.data_dir / self.SOURCE_DEFINITIONS[source_name]["parquet"]

    def _csv_path(self, source_name: str) -> Path:
        return self.data_dir / self.SOURCE_DEFINITIONS[source_name]["csv"]

    def _persist_frame(self, frame: pd.DataFrame, parquet_path: Path, csv_path: Path) -> None:
        frame.to_parquet(parquet_path, index=False)
        frame.to_csv(csv_path, index=False, encoding="utf-8")

    def _persist_distinct_values(self, values: List[str], json_path: Path, csv_path: Path, column_name: str) -> None:
        json_path.write_text(json.dumps(values, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame({column_name: values}).to_csv(csv_path, index=False, encoding="utf-8")

    def _load_local_frame(self, source_name: str) -> Optional[pd.DataFrame]:
        parquet_path = self._parquet_path(source_name)
        if not parquet_path.exists():
            logger.warning("Overview source '%s' local parquet missing: %s", source_name, parquet_path)
            return None

        frame = pd.read_parquet(parquet_path)
        logger.info("Overview source '%s' loaded from local parquet: %d rows.", source_name, len(frame))
        return frame

    def _load_local_combined_frame(self) -> Optional[pd.DataFrame]:
        parquet_path = self.data_dir / self.COMBINED_PARQUET
        if parquet_path.exists():
            frame = pd.read_parquet(parquet_path)
            logger.info("Combined overview catalog loaded from local parquet: %d rows.", len(frame))
            return frame

        csv_path = self.data_dir / self.COMBINED_CSV
        if csv_path.exists():
            frame = pd.read_csv(csv_path)
            logger.info("Combined overview catalog loaded from local csv: %d rows.", len(frame))
            return frame

        logger.warning("Local combined overview catalog missing: %s / %s", parquet_path, csv_path)
        return None

    def _load_fabric_frame(self, fabric_client, source_name: str) -> Optional[pd.DataFrame]:
        definition = self.SOURCE_DEFINITIONS[source_name]
        fabric_table = definition["fabric_table"]
        try:
            frame = fabric_client.read_delta_table(fabric_table)
            logger.info("Overview source '%s' loaded from Fabric table '%s': %d rows.", source_name, fabric_table, len(frame))
            return frame
        except Exception as exc:
            logger.warning("Overview source '%s' Fabric load failed (%s). Falling back to local artifact if available.", source_name, exc)
            return None

    def _load_fabric_combined_frame(self, fabric_client) -> Optional[pd.DataFrame]:
        fabric_table = settings.FABRIC_COMBINED_OVERVIEW_TABLE
        try:
            frame = fabric_client.read_delta_table(fabric_table)
            logger.info("Combined overview catalog loaded from Fabric table '%s': %d rows.", fabric_table, len(frame))
            return frame
        except Exception as exc:
            logger.warning(
                "Combined overview catalog Fabric load failed for '%s' (%s). Falling back to local combined artifact or legacy sources.",
                fabric_table,
                exc,
            )
            return None

    def _build_combined_catalog(self, frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        normalized_frames: List[pd.DataFrame] = []
        for source_name, frame in frames.items():
            normalized = self._standardize_columns(frame.copy())
            normalized["overview_source"] = source_name
            normalized_frames.append(normalized)

        combined = pd.concat(normalized_frames, ignore_index=True, sort=False)
        combined = combined.drop_duplicates().reset_index(drop=True)
        return combined

    def _distinct_values(self, df: pd.DataFrame, column_name: str) -> List[str]:
        if column_name not in df.columns:
            return []
        return sorted(
            {
                self._clean_text(value)
                for value in df[column_name].tolist()
                if self._clean_text(value)
            }
        )

    def _filter_fact_table_columns(self, columns: List[str]) -> List[str]:
        return sorted(
            {
                self._clean_text(column)
                for column in columns
                if self._clean_text(column) and not self._clean_text(column).startswith("cid_")
            }
        )

    def refresh(self, prefer_fabric: bool = True) -> None:
        from services.fabric_client import fabric_client

        with self._lock:
            combined: Optional[pd.DataFrame] = None
            refresh_source = "empty"

            if prefer_fabric:
                try:
                    fabric_client.connect()
                    combined = self._load_fabric_combined_frame(fabric_client)
                    if combined is not None and not combined.empty:
                        refresh_source = "fabric-combined"
                except Exception as exc:
                    logger.warning("Overview catalog combined Fabric refresh unavailable: %s", exc)

            if combined is None or combined.empty:
                combined = self._load_local_combined_frame()
                if combined is not None and not combined.empty:
                    refresh_source = "local-combined"

            if combined is None or combined.empty:
                frames: Dict[str, pd.DataFrame] = {}
                if prefer_fabric:
                    try:
                        fabric_client.connect()
                        for source_name in self.SOURCE_DEFINITIONS:
                            frame = self._load_fabric_frame(fabric_client, source_name)
                            if frame is None:
                                frame = self._load_local_frame(source_name)
                            if frame is not None and not frame.empty:
                                frames[source_name] = frame
                    except Exception as exc:
                        logger.warning("Overview catalog legacy Fabric refresh unavailable: %s", exc)

                if not frames:
                    for source_name in self.SOURCE_DEFINITIONS:
                        frame = self._load_local_frame(source_name)
                        if frame is not None and not frame.empty:
                            frames[source_name] = frame

                if frames:
                    combined = self._build_combined_catalog(frames)
                    refresh_source = "legacy-sources"

            if combined is None or combined.empty:
                self.combined_df = pd.DataFrame()
                self.available_tables = []
                self.available_dimensions = []
                self.last_refresh_source = "empty"
                logger.error("Overview catalog refresh failed: no combined or legacy source frames available from Fabric or local artifacts.")
                return

            combined = self._standardize_columns(combined.copy()).drop_duplicates().reset_index(drop=True)
            self.combined_df = combined
            self.available_tables = self._distinct_values(combined, "transactional_data_table_name")
            self.available_dimensions = self._distinct_values(combined, "dimension")
            self.last_refresh_source = refresh_source

            self._persist_frame(
                combined,
                self.data_dir / self.COMBINED_PARQUET,
                self.data_dir / self.COMBINED_CSV,
            )
            self._persist_distinct_values(
                self.available_tables,
                self.data_dir / self.TABLES_JSON,
                self.data_dir / self.TABLES_CSV,
                "transactional_data_table_name",
            )
            self._persist_distinct_values(
                self.available_dimensions,
                self.data_dir / self.DIMENSIONS_JSON,
                self.data_dir / self.DIMENSIONS_CSV,
                "dimension",
            )

            logger.info(
                "Overview dropdown catalog ready: %d rows, %d tables, %d dimensions (%s).",
                len(combined),
                len(self.available_tables),
                len(self.available_dimensions),
                self.last_refresh_source,
            )

    def startup(self) -> None:
        self.refresh(prefer_fabric=True)

    def ensure_loaded(self) -> None:
        if self.combined_df is None or not self.available_tables or not self.available_dimensions:
            self.refresh(prefer_fabric=True)

    def get_available_transactional_tables(self) -> List[str]:
        self.ensure_loaded()
        return list(self.available_tables)

    def get_available_dimensions(self) -> List[str]:
        self.ensure_loaded()
        return list(self.available_dimensions)

    def get_fact_table_columns(self, table_name: str) -> List[str]:
        from services.fabric_client import fabric_client
        from services.model_service import model_service

        normalized_table = self._clean_text(table_name)
        if not normalized_table:
            return []

        self.ensure_loaded()
        allowed_tables = set(self.available_tables)
        allowed_tables.update(model_service.table_columns.keys())
        if normalized_table not in allowed_tables:
            raise KeyError(f"Table '{normalized_table}' is not part of the allowed fact-table catalog.")

        with self._lock:
            cached = self._fact_table_columns_cache.get(normalized_table)
            if cached:
                return list(cached)

        try:
            fabric_client.connect()
            columns = fabric_client.read_table_columns(
                normalized_table,
                workspace=settings.FABRIC_ENGINES_WORKSPACE,
                lakehouse=settings.FABRIC_ENGINES_LAKEHOUSE,
            )
            filtered = self._filter_fact_table_columns(columns)
            with self._lock:
                self._fact_table_columns_cache[normalized_table] = filtered
            logger.info(
                "Fact-table columns loaded live from Fabric for '%s': %d columns.",
                normalized_table,
                len(filtered),
            )
            return list(filtered)
        except Exception as exc:
            logger.warning(
                "Live Fabric schema read failed for fact table '%s': %s. Falling back to model_service schema cache.",
                normalized_table,
                exc,
            )

        fallback = self._filter_fact_table_columns(model_service.table_columns.get(normalized_table, []))
        if fallback:
            with self._lock:
                self._fact_table_columns_cache[normalized_table] = fallback
            return list(fallback)

        raise RuntimeError(
            f"No column metadata available for '{normalized_table}' from Fabric or fallback cache."
        )


overview_catalog_service = OverviewCatalogService()