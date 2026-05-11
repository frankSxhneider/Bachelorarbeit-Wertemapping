"""
Microsoft Fabric / OneLake client — Service Principal authentication.

Provides Delta-table access, model-artefact download, and file upload for
the Fabric Lakehouse that serves as the prototype's data and model environment
(Sec. 5.1).  Authentication uses a Service Principal with the environment
variables AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET.
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Optional

import pandas as pd
from azure.identity import ClientSecretCredential
from azure.storage.filedatalake import DataLakeServiceClient

from config import settings

logger = logging.getLogger(__name__)


def _as_model_item_candidates(model_item, default_item, fallback_items) -> list[str]:
    if model_item is None:
        return [default_item, *fallback_items]
    if isinstance(model_item, str):
        return [model_item]
    return list(model_item)


def _should_use_parquet_fallback(error: Exception) -> bool:
    error_text = str(error).lower()
    fallback_markers = (
        "last_checkpoint",
        "privileges",
        "non-2xx",
        "no files in log segment",
    )
    return any(marker in error_text for marker in fallback_markers)


# ── Client ───────────────────────────────────────────────────────────────────

class FabricClient:
    """Read Delta tables and download ML model artifacts from OneLake."""

    def __init__(self) -> None:
        self._dls_client: Optional[DataLakeServiceClient] = None
        self._storage_options: Optional[dict] = None  # for deltalake lib

    # ── Connection ───────────────────────────────────────────────────────

    def is_connected(self) -> bool:
        return self._dls_client is not None

    def connect(self) -> None:
        """
        Authenticate via Service Principal and connect to OneLake.
        Raises RuntimeError if credentials are missing or auth fails.
        """
        if self._dls_client is not None:
            return

        if not (settings.AZURE_TENANT_ID and settings.AZURE_CLIENT_ID and settings.AZURE_CLIENT_SECRET):
            raise RuntimeError(
                "Missing Fabric credentials. "
                "Set AZURE_TENANT_ID, AZURE_CLIENT_ID, and AZURE_CLIENT_SECRET."
            )

        cred = ClientSecretCredential(
            tenant_id=settings.AZURE_TENANT_ID,
            client_id=settings.AZURE_CLIENT_ID,
            client_secret=settings.AZURE_CLIENT_SECRET,
        )
        self._dls_client = DataLakeServiceClient(
            account_url=settings.ONELAKE_ACCOUNT_URL,
            credential=cred,
        )
        self._storage_options = {
            "azure_storage_tenant_id": settings.AZURE_TENANT_ID,
            "azure_storage_client_id": settings.AZURE_CLIENT_ID,
            "azure_storage_client_secret": settings.AZURE_CLIENT_SECRET,
            "use_fabric_endpoint": "true",
        }
        logger.info("OneLake connected via Service Principal (workspace: %s).", settings.FABRIC_WORKSPACE_NAME)

    # ── Delta Tables ─────────────────────────────────────────────────────

    def _dls_uri(self, workspace: str, lakehouse: str, table_name: str) -> str:
        return (
            f"abfss://{workspace}@onelake.dfs.fabric.microsoft.com/"
            f"{lakehouse}/Tables/{table_name}"
        )

    @staticmethod
    def _is_data_parquet_path(path_name: str) -> bool:
        normalized = str(path_name).replace("\\", "/").lower()
        if not normalized.endswith(".parquet"):
            return False
        excluded_segments = (
            "/_delta_log/",
            "/_temporary/",
            "/_committed_",
            "/_started_",
            "/_symlink_format_manifest/",
        )
        return not any(segment in normalized for segment in excluded_segments)

    def _read_via_parquet_fallback(self, workspace: str, lakehouse: str, table_name: str) -> pd.DataFrame:
        """
        Fallback for tables where delta-rs fails reading _last_checkpoint.
        Reads all Parquet part-files directly via DLS.
        Handles brand-new OneLake tables that have never been checkpointed.

        Some OneLake tables expose Parquet part-files with drifting schemas
        across partitions, so we normalize by converting each file to pandas
        and concatenating with column union semantics.
        """
        import pyarrow.parquet as pq
        import io

        fs = self._dls_client.get_file_system_client(workspace)
        base = f"{lakehouse}/Tables/{table_name}"
        all_paths = list(fs.get_paths(path=base, recursive=True))
        parquet_files = [
            p.name for p in all_paths
            if not p.is_directory and self._is_data_parquet_path(p.name)
        ]
        if not parquet_files:
            raise RuntimeError(
                f"No data Parquet files found in {base} — table may be empty, a shortcut, or only contain Delta log files."
            )

        frames = []
        for pf in parquet_files:
            data = fs.get_file_client(pf).download_file().readall()
            table = pq.read_table(io.BytesIO(data))
            frames.append(table.to_pandas())

        df = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
        logger.info(
            "Read '%s' via Parquet fallback (%d files): %d rows, %d cols.",
            table_name, len(parquet_files), *df.shape,
        )
        return df

    def _columns_via_parquet_fallback(self, workspace: str, lakehouse: str, table_name: str) -> list[str]:
        """
        Fallback: read schema only from the first Parquet file in the table directory.
        Much cheaper than reading data — just fetches metadata.
        """
        import pyarrow.parquet as pq
        import io

        fs = self._dls_client.get_file_system_client(workspace)
        base = f"{lakehouse}/Tables/{table_name}"
        all_paths = list(fs.get_paths(path=base, recursive=True))
        parquet_files = [
            p.name for p in all_paths
            if not p.is_directory and self._is_data_parquet_path(p.name)
        ]
        if not parquet_files:
            raise RuntimeError(
                f"No data Parquet files found in {base} — table may be empty, a shortcut, or only contain Delta log files."
            )

        data = fs.get_file_client(parquet_files[0]).download_file().readall()
        schema = pq.read_schema(io.BytesIO(data))
        columns = schema.names
        logger.info(
            "Schema for '%s' via Parquet fallback: %d columns.",
            table_name, len(columns),
        )
        return columns

    def read_delta_table(self, table_name: str, workspace: str = None, lakehouse: str = None) -> pd.DataFrame:
        """
        Read a Delta table from the Lakehouse and return a pandas DataFrame.

        Falls back to direct Parquet reads if delta-rs fails reading _last_checkpoint
        (known OneLake behaviour for brand-new / un-checkpointed tables).
        """
        from deltalake import DeltaTable

        if self._storage_options is None:
            raise RuntimeError("FabricClient not connected — call connect() first.")

        ws = workspace or settings.FABRIC_WORKSPACE_NAME
        lh = lakehouse or settings.FABRIC_LAKEHOUSE
        uri = self._dls_uri(ws, lh, table_name)
        try:
            dt = DeltaTable(uri, storage_options=self._storage_options)
            df = dt.to_pandas()
            logger.info("Read Delta table '%s': %d rows, %d cols.", table_name, *df.shape)
            return df
        except Exception as delta_err:
            err_str = str(delta_err)
            if _should_use_parquet_fallback(delta_err):
                logger.warning(
                    "delta-rs failed for '%s' (%s) — falling back to Parquet reads.",
                    table_name, err_str[:120],
                )
                return self._read_via_parquet_fallback(ws, lh, table_name)
            raise

    def read_column_values_sampled(
        self,
        table_name: str,
        column_name: str,
        max_values: Optional[int] = 50,
        max_parquet_files: Optional[int] = None,
        workspace: str = None,
        lakehouse: str = None,
        full_scan: bool = False,
    ) -> list[str]:
        """
        Return distinct string values from *column_name* by sampling Parquet
        part-files from the Fabric Lakehouse Delta table.
        """
        import pyarrow.parquet as pq
        import io

        if self._dls_client is None:
            raise RuntimeError("FabricClient not connected — call connect() first.")

        ws = workspace or settings.FABRIC_WORKSPACE_NAME
        lh = lakehouse or settings.FABRIC_LAKEHOUSE
        base = f"{lh}/Tables/{table_name}"
        fs = self._dls_client.get_file_system_client(ws)

        all_paths = list(fs.get_paths(path=base, recursive=True))
        parquet_files = sorted(
            p.name for p in all_paths if not p.is_directory and self._is_data_parquet_path(p.name)
        )
        if not parquet_files:
            raise RuntimeError(f"No data Parquet files found in {base}.")

        selected_parquet_files = (
            parquet_files
            if full_scan
            else parquet_files[: max(1, max_parquet_files or settings.FAST_SAMPLE_PARQUET_FILES)]
        )
        unique_values_set: set[str] = set()
        files_read = 0

        for parquet_file in selected_parquet_files:
            data = fs.get_file_client(parquet_file).download_file().readall()
            table = pq.read_table(io.BytesIO(data), columns=[column_name])
            column = table[column_name]
            files_read += 1
            unique_values_set.update(
                value for value in column.drop_null().cast("string").to_pylist() if value is not None
            )

            if max_values is not None and len(unique_values_set) >= max_values and not full_scan:
                break

        unique_vals = sorted(unique_values_set)
        logger.info(
            "Column sample '%s.%s': %d distinct values from %d parquet files.",
            table_name, column_name, len(unique_vals), files_read,
        )
        return unique_vals if max_values is None else unique_vals[:max_values]

    def read_table_columns(self, table_name: str, workspace: str = None, lakehouse: str = None) -> list[str]:
        """
        Read only the column names (schema) of a Delta table — no data transfer.

        Falls back to Parquet schema read if delta-rs fails on _last_checkpoint.
        """
        from deltalake import DeltaTable

        if self._storage_options is None:
            raise RuntimeError("FabricClient not connected — call connect() first.")

        ws = workspace or settings.FABRIC_WORKSPACE_NAME
        lh = lakehouse or settings.FABRIC_LAKEHOUSE
        uri = self._dls_uri(ws, lh, table_name)
        try:
            dt = DeltaTable(uri, storage_options=self._storage_options)
            columns = [field.name for field in dt.schema().fields]
            logger.info("Schema for '%s': %d columns.", table_name, len(columns))
            return columns
        except Exception as delta_err:
            err_str = str(delta_err)
            if _should_use_parquet_fallback(delta_err):
                logger.warning(
                    "delta-rs schema failed for '%s' (%s) — falling back to Parquet schema read.",
                    table_name, err_str[:120],
                )
                return self._columns_via_parquet_fallback(ws, lh, table_name)
            raise

    # ── ML Model ─────────────────────────────────────────────────────────

    def _get_latest_version_dir(self, model_item=None) -> str:
        """Return the OneLake path of the latest MLModel version directory."""
        if self._dls_client is None:
            raise RuntimeError("FabricClient not connected — call connect() first.")
        fs = self._dls_client.get_file_system_client(settings.FABRIC_WORKSPACE_NAME)
        model_items = _as_model_item_candidates(
            model_item,
            settings.FABRIC_MLMODEL_ITEM,
            settings.FABRIC_MLMODEL_ITEM_FALLBACKS,
        )
        errors = []
        for effective_item in model_items:
            versions_base = f"{effective_item}/Data"
            try:
                all_paths = list(fs.get_paths(path=versions_base, max_results=500, recursive=False))
            except Exception as exc:
                errors.append(f"{effective_item}: {exc}")
                continue
            version_dirs = [p for p in all_paths if p.is_directory]
            if not version_dirs:
                errors.append(f"{effective_item}: no model versions found")
                continue
            best = max(version_dirs, key=lambda p: p.last_modified)
            logger.info(
                "Latest model version for %s: %s (modified %s)",
                effective_item,
                best.name.split("/")[-1],
                best.last_modified,
            )
            return best.name
        raise RuntimeError("; ".join(errors))

    def get_remote_model_uuid(self, model_item=None) -> str:
        """
        Read only the MLmodel manifest from OneLake and return the model_uuid.
        Much faster than downloading the full model — used to check if a new
        version exists before deciding whether to re-download.
        """
        import yaml

        if self._dls_client is None:
            raise RuntimeError("FabricClient not connected — call connect() first.")
        fs = self._dls_client.get_file_system_client(settings.FABRIC_WORKSPACE_NAME)
        version_dir = self._get_latest_version_dir(model_item=model_item)
        data = fs.get_file_client(f"{version_dir}/artifacts/MLmodel").download_file().readall()
        mlmodel = yaml.safe_load(data.decode("utf-8"))
        return mlmodel.get("model_uuid", "unknown")

    def download_latest_model(self, local_dir: Path, model_item=None) -> Path:
        """
        Download the latest SparkML model artifact from OneLake.
        Returns the local sparkml directory path.
        """
        if self._dls_client is None:
            raise RuntimeError("FabricClient not connected — call connect() first.")

        fs = self._dls_client.get_file_system_client(settings.FABRIC_WORKSPACE_NAME)
        best_name = self._get_latest_version_dir(model_item=model_item)

        # Download sparkml artifact
        sparkml_remote = f"{best_name}/artifacts/sparkml"
        remote_files = [
            p for p in fs.get_paths(path=sparkml_remote, recursive=True)
            if not p.is_directory
        ]
        if not remote_files:
            raise RuntimeError(f"No sparkml files found at {sparkml_remote}")

        local_sparkml = local_dir / "sparkml"
        if local_sparkml.exists():
            shutil.rmtree(local_sparkml)
        local_sparkml.mkdir(parents=True)

        for rf in remote_files:
            rel = rf.name.removeprefix(sparkml_remote).lstrip("/")
            local_path = local_sparkml / rel
            local_path.parent.mkdir(parents=True, exist_ok=True)
            data = fs.get_file_client(rf.name).download_file().readall()
            local_path.write_bytes(data)

        logger.info("Downloaded %d sparkml files to %s", len(remote_files), local_sparkml)

        # Download MLmodel manifest (needed for model_uuid)
        mlmodel_remote = f"{best_name}/artifacts/MLmodel"
        try:
            data = fs.get_file_client(mlmodel_remote).download_file().readall()
            (local_dir / "MLmodel").write_bytes(data)
            logger.info("Downloaded MLmodel manifest.")
        except Exception:
            logger.warning("MLmodel manifest not found — model_uuid will be 'unknown'.")

        # Download feature column metadata — written by the training notebook via
        # mlflow.log_dict({"feature_columns": feature_columns}, "metadata/training_metadata.json")
        # and used by model_service at startup to validate that FEATURE_COLUMNS in
        # feature_engineering.py is still in sync with what the model was trained on.
        feature_meta_remote = f"{best_name}/artifacts/metadata/training_metadata.json"
        try:
            data = fs.get_file_client(feature_meta_remote).download_file().readall()
            (local_dir / "feature_config.json").write_bytes(data)
            logger.info("Downloaded feature_config.json (%d bytes).", len(data))
        except Exception:
            logger.warning("training_metadata.json not found in MLflow artifact — feature sync check skipped.")

        return local_sparkml

    def append_to_delta_table(self, table_name: str, df: "pd.DataFrame", workspace: str = None, lakehouse: str = None) -> None:
        """
        Append rows from a pandas DataFrame to a Delta table in the Lakehouse.
        Creates the table if it does not yet exist.
        """
        import pyarrow as pa
        from deltalake.writer import write_deltalake

        if self._storage_options is None:
            raise RuntimeError("FabricClient not connected — call connect() first.")

        ws = workspace or settings.FABRIC_WORKSPACE_NAME
        lh = lakehouse or settings.FABRIC_LAKEHOUSE
        uri = self._dls_uri(ws, lh, table_name)

        arrow_table = pa.Table.from_pandas(df, preserve_index=False)
        write_deltalake(uri, arrow_table, mode="append", storage_options=self._storage_options)
        logger.info("Appended %d rows to Delta table '%s'.", len(df), table_name)

    # ── Raw file access (upload / download) ──────────────────────────────

    def download_file(self, remote_path: str) -> bytes:
        if self._dls_client is None:
            raise RuntimeError("FabricClient not connected.")
        fs = self._dls_client.get_file_system_client(settings.FABRIC_WORKSPACE_NAME)
        return fs.get_file_client(remote_path).download_file().readall()

    def upload_bytes(self, remote_path: str, data: bytes) -> None:
        if self._dls_client is None:
            raise RuntimeError("FabricClient not connected.")
        fs = self._dls_client.get_file_system_client(settings.FABRIC_WORKSPACE_NAME)
        fs.get_file_client(remote_path).upload_data(data, overwrite=True)
        logger.debug("Uploaded %d bytes → '%s'", len(data), remote_path)


# Module-level singleton
fabric_client = FabricClient()
