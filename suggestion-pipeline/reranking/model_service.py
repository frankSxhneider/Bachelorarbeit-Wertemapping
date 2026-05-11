"""
Model service — loads GBT model artefacts and reference data from Fabric,
coordinates value-mapping inference (Sec. 4.3) and scope-selection inference
(Sec. 4.2), and manages nightly model refresh cycles.
"""

import json
import logging
import math
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import settings
from services.feature_engineering import FEATURE_COLUMNS, compute_features_batch, normalize

logger = logging.getLogger(__name__)


# ── Pure-Python GBT Inference ────────────────────────────────────────────

def _traverse(nodes: Dict, node_id: int, features: List[float]) -> float:
    """Walk one decision tree and return the leaf prediction (iterative, no recursion limit)."""
    current_id = node_id
    while True:
        node = nodes[str(current_id)]
        if node["leftChild"] == -1:
            return node["prediction"]
        split = node["split"]
        feat_val = features[split["featureIndex"]]
        if "threshold" in split:
            go_left = feat_val <= split["threshold"]
        else:
            go_left = feat_val in split["leftCategories"]
        current_id = node["leftChild"] if go_left else node["rightChild"]


def _gbt_predict_proba(trees: List[Dict], features: List[float]) -> float:
    """
    Match probability via logistic transformation of the GBT model margin.

    m(x) = sum_i  w_i * leaf_i(x)
    P(match | x) = 1 / (1 + exp(-2 * m(x)))
    """
    raw = sum(
        t["weight"] * _traverse(t["nodes"], 0, features)
        for t in trees
    )
    return 1.0 / (1.0 + math.exp(-2.0 * raw))


# ── Service ──────────────────────────────────────────────────────────────

class ModelService:
    def __init__(self) -> None:
        self.trees: List[Dict] = []
        self.model_uuid: str = ""
        self.input_cols: List[str] = []
        self.model_compatible: bool = False
        self.loaded_at: str = ""
        self.targets_df: Optional[pd.DataFrame] = None
        self.scopes_df: Optional[pd.DataFrame] = None
        self.overview_df: Optional[pd.DataFrame] = None
        # Derivation & Defined Value reference data
        self.derivation_df: Optional[pd.DataFrame] = None
        self.defined_value_df: Optional[pd.DataFrame] = None
        # Unified selection source for transactional tables + dimensions
        self.combined_overview_df: Optional[pd.DataFrame] = None
        # {table_name: [col1, col2, ...]} — schemas of transactional tables
        self.table_columns: Dict[str, List[str]] = {}
        # {(scope_key_norm, source_value_norm): frozenset_of_verified_target_norms}
        # scope_key = mapping_table_name if set, else dimension
        self._verified_mappings: Dict[tuple, frozenset] = {}
        # {(dimension_norm, target_value_norm): [desc1, desc2, …]}
        # From *_text_blueprint Fabric tables — semantic target value descriptions
        self.blueprint_descriptions: Dict[tuple, list] = {}
        # ── Scope-Selection Model (second GBT model, Sec. 4.2) ────────────────────
        self.mt_trees: List[Dict] = []      # GBT trees for scope selection (Sec. 4.2)
        self.mt_model_uuid: str = ""
        self.mt_input_cols: List[str] = []  # VectorAssembler inputCols from trained scope-selection model
        self.mt_model_compatible: bool = False
        # {mt_name_norm: frozenset_of_source_value_norms} — for value_overlap feature
        self.mt_source_values: Dict[str, frozenset] = {}
        # {tbl_norm: {dim_norm: frozenset(col_norms)}} — for neighbor_dim_support feature
        self.tbl_dim_cols: Dict[str, Dict[str, frozenset]] = {}

    # ── Lifecycle ────────────────────────────────────────────

    def startup(self) -> None:
        """
        Startup sequence (fault-tolerant):
          - Connects to Fabric via Service Principal.
          - Model: only downloaded + converted if the remote model_uuid differs
            from the locally cached model.json. Otherwise loads local cache.
            Falls back to local cache when Fabric is unreachable / Forbidden.
          - Reference tables: loaded fresh from Fabric Delta tables.
            Logs a warning on failure but does not crash.
        """
        from services.fabric_client import fabric_client

        try:
            fabric_client.connect()
        except Exception as exc:
            logger.warning("Fabric connect failed — app will start without live data: %s", exc)
            self._try_load_model_local_fallback()
            self._try_load_mt_model_local_fallback()
            self.loaded_at = datetime.now(timezone.utc).isoformat()
            return

        try:
            self._load_model_smart(fabric_client)
        except Exception as exc:
            logger.warning(
                "Fabric model load failed (Forbidden or network error) — "
                "falling back to local model cache if available. Error: %s",
                exc,
            )
            self._try_load_model_local_fallback()

        try:
            self._load_mt_model_smart(fabric_client)
        except Exception as exc:
            logger.warning(
                "Scope-selection model load skipped (not yet trained or unavailable): %s",
                exc,
            )
            self._try_load_mt_model_local_fallback()

        try:
            self._load_reference_data_from_fabric(fabric_client)
        except Exception as exc:
            logger.warning(
                "Fabric reference data load failed — suggestions may be unavailable. Error: %s",
                exc,
            )

        self.loaded_at = datetime.now(timezone.utc).isoformat()

    def _try_load_model_local_fallback(self) -> None:
        """Load model from local cache if available; log warning if not."""
        local_path = Path(settings.MODEL_PATH)
        if local_path.exists():
            logger.warning("Loading model from local cache (Fabric unavailable).")
            self._load_model_local()
        else:
            logger.warning(
                "No local model cache found and Fabric is unavailable — "
                "inference endpoints will return errors until the model is loaded."
            )

    def _try_load_mt_model_local_fallback(self) -> None:
        """Load MT model from local cache if available; log warning if not."""
        local_path = Path(settings.MT_MODEL_PATH)
        if local_path.exists():
            logger.warning("Loading MT model from local cache (Fabric unavailable).")
            self._load_mt_model_local()
        else:
            logger.warning(
                "No local MT model cache found and Fabric is unavailable — "
                "Scope-selection model will stay on weighted-sum fallback until the model is downloaded."
            )

    def refresh(self) -> None:
        """
        Nightly refresh (called from background task, not at startup).
        Checks if a new model version is available in Fabric and reloads
        reference tables. Skips silently if Fabric is unreachable.
        """
        from services.fabric_client import fabric_client

        logger.info("Nightly refresh: connecting to Fabric …")
        try:
            fabric_client.connect()
        except Exception as exc:
            logger.warning("Nightly refresh skipped — Fabric connect failed: %s", exc)
            return

        try:
            self._load_model_smart(fabric_client)
        except Exception as exc:
            logger.warning("Nightly refresh: model check/reload failed: %s", exc)
        try:
            self._load_mt_model_smart(fabric_client)
        except Exception as exc:
            logger.warning("Nightly refresh: MT model check/reload failed: %s", exc)
        try:
            self._load_reference_data_from_fabric(fabric_client)
        except Exception as exc:
            logger.warning("Nightly refresh: reference data reload failed: %s", exc)

        self.loaded_at = datetime.now(timezone.utc).isoformat()
        logger.info("Nightly refresh complete.")

    def _load_model_smart(self, fabric_client) -> None:
        """
        Load model efficiently:
          - Fetch remote model_uuid (lightweight; just reads the MLmodel manifest).
          - If it matches the locally cached model.json: load from disk.
          - Otherwise: download SparkML, convert, overwrite local cache.
        """
        local_path = Path(settings.MODEL_PATH)

        remote_uuid = fabric_client.get_remote_model_uuid(
            model_item=self._value_model_item_candidates()
        )
        local_uuid = self._read_local_model_uuid(local_path)

        if local_uuid and local_uuid == remote_uuid:
            logger.info("Model up-to-date (uuid=%s) — loading from local cache.", local_uuid)
            self._load_model_local()
        else:
            if local_uuid:
                logger.info(
                    "New model version detected (local=%s, remote=%s) — downloading …",
                    local_uuid,
                    remote_uuid,
                )
            else:
                logger.info("No local model cache found — downloading from Fabric …")
            self._load_model_from_fabric(fabric_client)

    @staticmethod
    def _value_model_item_candidates() -> tuple[str, ...]:
        return (
            settings.FABRIC_MLMODEL_ITEM,
            *settings.FABRIC_MLMODEL_ITEM_FALLBACKS,
        )

    @staticmethod
    def _mt_model_item_candidates() -> tuple[str, ...]:
        return (
            settings.FABRIC_MT_MATCHING_MODEL_ITEM,
            *settings.FABRIC_MT_MATCHING_MODEL_ITEM_FALLBACKS,
        )

    @staticmethod
    def _read_local_model_uuid(path: Path) -> str:
        """Return model_uuid from local model.json, or empty string if file absent."""
        if not path.exists():
            return ""
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            return data.get("model_uuid", "")
        except Exception:
            return ""

    def _load_model_from_fabric(self, fabric_client) -> None:
        """Download SparkML model from OneLake and convert in-memory."""
        model_dir = Path(settings.MODEL_PATH).parent / "_fabric_model"
        model_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Downloading latest SparkML model from OneLake …")
        sparkml_dir = fabric_client.download_latest_model(
            model_dir,
            model_item=self._value_model_item_candidates(),
        )

        logger.info("Converting SparkML to lightweight JSON …")
        data = self._convert_sparkml_to_json(sparkml_dir, model_dir)
        self._apply_model_json(data)

        self._validate_feature_columns(model_dir)

        out_path = Path(settings.MODEL_PATH)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, separators=(",", ":"))
        logger.info("Saved converted model to %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)

    def _apply_model_json(self, data: dict) -> None:
        self.trees = data["trees"]
        self.model_uuid = data.get("model_uuid", "unknown")
        self.input_cols = data.get("input_cols", [])
        self.model_compatible = self._validate_value_feature_columns(self.input_cols)
        logger.info(
            "Model loaded: %d trees, %d features, uuid=%s, compatible=%s",
            len(self.trees),
            len(self.input_cols),
            self.model_uuid,
            self.model_compatible,
        )

    @staticmethod
    def _validate_value_feature_columns(model_cols: List[str]) -> bool:
        if not model_cols:
            logger.warning(
                "Loaded value-model artifact does not expose input_cols — cannot verify feature alignment."
            )
            return False

        backend_cols = list(FEATURE_COLUMNS)
        only_model = [col for col in model_cols if col not in backend_cols]
        only_backend = [col for col in backend_cols if col not in model_cols]
        order_mismatch = model_cols != backend_cols and not only_model and not only_backend

        if only_model or only_backend or order_mismatch:
            logger.warning(
                "VALUE FEATURE MISMATCH in loaded model artifact! Model input_cols=%s. Only in model=%s. "
                "Only in backend=%s. Order mismatch=%s. "
                "Current backend can still serve by zero-filling missing model features, "
                "but ranking quality may degrade until model and backend are aligned.",
                model_cols,
                only_model,
                only_backend,
                order_mismatch,
            )
            return False

        logger.info("Value model feature columns in sync ✓ (%d features).", len(model_cols))
        return True

    def _load_mt_model_smart(self, fabric_client) -> None:
        """Smart-load the scope-selection model (UUID-based, same pattern as main model)."""
        local_path = Path(settings.MT_MODEL_PATH)
        remote_uuid = fabric_client.get_remote_model_uuid(
            model_item=self._mt_model_item_candidates()
        )
        local_uuid = self._read_local_model_uuid(local_path)

        if local_uuid and local_uuid == remote_uuid:
            logger.info("MT model up-to-date (uuid=%s) — loading from local cache.", local_uuid)
            self._load_mt_model_local()
        else:
            logger.info(
                "MT model: %s (remote=%s) — downloading …",
                "new version detected" if local_uuid else "no local cache",
                remote_uuid,
            )
            self._load_mt_model_from_fabric(fabric_client)

    def _load_mt_model_from_fabric(self, fabric_client) -> None:
        model_dir = Path(settings.MT_MODEL_PATH).parent / "_fabric_mt_model"
        model_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading scope-selection SparkML model from OneLake …")
        sparkml_dir = fabric_client.download_latest_model(
            model_dir,
            model_item=self._mt_model_item_candidates(),
        )
        logger.info("Converting MT model SparkML to lightweight JSON …")
        data = self._convert_sparkml_to_json(sparkml_dir, model_dir)
        self._apply_mt_model_json(data)

        out_path = Path(settings.MT_MODEL_PATH)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, separators=(",", ":"))
        logger.info("Saved MT model to %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)

    def _load_mt_model_local(self) -> None:
        model_json = Path(settings.MT_MODEL_PATH)
        logger.info("Loading MT model from local cache %s …", model_json)
        with open(model_json, encoding="utf-8") as fh:
            data = json.load(fh)
        self._apply_mt_model_json(data)

    def _apply_mt_model_json(self, data: dict) -> None:
        self.mt_trees = data["trees"]
        self.mt_model_uuid = data.get("model_uuid", "unknown")
        self.mt_input_cols = data.get("input_cols", [])
        self.mt_model_compatible = self._validate_mt_feature_columns(self.mt_input_cols)
        logger.info(
            "MT model loaded: %d trees, %d features, uuid=%s, compatible=%s",
            len(self.mt_trees),
            len(self.mt_input_cols),
            self.mt_model_uuid,
            self.mt_model_compatible,
        )

    @staticmethod
    def _validate_mt_feature_columns(model_cols: List[str]) -> bool:
        """
        Validate that the loaded MT model only references backend-supported
        features and that the feature order matches the backend's canonical
        ordering for the subset used by the model.
        """
        from services.scope_recommender_service import (
            MT_FEATURE_COLUMNS,
            MT_GBT_FEATURE_COLUMNS,
        )

        if not model_cols:
            logger.warning(
                "MT model does not expose input_cols — "
                "cannot verify training/serving feature alignment."
            )
            return False

        unsupported = [col for col in model_cols if col not in MT_FEATURE_COLUMNS]
        expected_order = [col for col in MT_GBT_FEATURE_COLUMNS if col in model_cols]
        order_mismatch = model_cols != expected_order
        additional_backend_features = [
            col for col in MT_GBT_FEATURE_COLUMNS if col not in model_cols
        ]

        if unsupported or order_mismatch:
            logger.warning(
                "MT FEATURE MISMATCH! Model input_cols=%s. Unsupported=%s. "
                "Expected order for this subset=%s. "
                "Falling back to weighted_sum for MT scoring until backend and model are aligned. "
                "Fix: align the Fabric VectorAssembler inputCols with "
                "services/scope_recommender_service.MT_GBT_FEATURE_COLUMNS.",
                model_cols,
                unsupported,
                expected_order,
            )
            return False

        logger.info(
            "MT feature columns in sync ✓ (%d model features). Additional backend "
            "features currently not used by this model: %s",
            len(model_cols),
            additional_backend_features,
        )
        return True

    def mt_inference_enabled(self) -> bool:
        return bool(self.mt_trees) and self.mt_model_compatible

    @staticmethod
    def _validate_feature_columns(model_dir: Path) -> None:
        """
        Compare FEATURE_COLUMNS (backend) against feature_columns written by the
        training notebook into metadata/training_metadata.json (downloaded as
        feature_config.json alongside the model).

        Logs INFO on match, WARNING with full diff on any deviation so that
        training-serving skew is caught immediately on startup.
        """
        config_path = model_dir / "feature_config.json"
        if not config_path.exists():
            logger.warning(
                "feature_config.json not found in %s — "
                "feature column sync check skipped. "
                "Re-download the model to get this file.",
                model_dir,
            )
            return

        try:
            with open(config_path, encoding="utf-8") as fh:
                config = json.load(fh)
            notebook_cols: List[str] = config.get("feature_columns", [])
        except Exception as exc:
            logger.warning("Could not read feature_config.json: %s", exc)
            return

        backend_cols: List[str] = list(FEATURE_COLUMNS)

        if notebook_cols == backend_cols:
            logger.info(
                "Training notebook feature columns in sync ✓ (%d features, uuid check passed).",
                len(notebook_cols),
            )
            return

        # Build human-readable diff
        only_notebook = [c for c in notebook_cols if c not in backend_cols]
        only_backend  = [c for c in backend_cols  if c not in notebook_cols]
        order_mismatch = notebook_cols != backend_cols and not only_notebook and not only_backend

        logger.warning(
            "FEATURE MISMATCH between training notebook and backend! "
            "Notebook: %d cols, Backend: %d cols. "
            "Only in notebook: %s. Only in backend: %s. Order mismatch: %s. "
            "Fix: align FEATURE_COLUMNS in services/feature_engineering.py with "
            "feature_columns in the Fabric training notebook, retrain, and redeploy.",
            len(notebook_cols), len(backend_cols),
            only_notebook, only_backend, order_mismatch,
        )

    def _load_model_local(self) -> None:
        model_json = Path(settings.MODEL_PATH)
        logger.info("Loading GBT model from local cache %s …", model_json)
        with open(model_json, encoding="utf-8") as fh:
            data = json.load(fh)
        self._apply_model_json(data)
        # Also validate feature columns if feature_config.json is cached locally
        self._validate_feature_columns(model_json.parent / "_fabric_model")

    @staticmethod
    def _convert_sparkml_to_json(sparkml_dir: Path, model_dir: Path) -> dict:
        """
        In-process conversion identical to tools/convert_model.py.
        Returns the lightweight JSON dict.
        """
        import yaml

        stages_dir = sparkml_dir / "stages"
        va_dirs = sorted(stages_dir.glob("0_VectorAssembler_*"))
        gbt_dirs = sorted(stages_dir.glob("1_GBTClassifier_*"))

        if not va_dirs or not gbt_dirs:
            raise FileNotFoundError(f"Expected VectorAssembler + GBTClassifier stages in {stages_dir}")

        va_dir, gbt_dir = va_dirs[0], gbt_dirs[0]

        # Feature column order
        va_meta = json.loads((va_dir / "metadata" / "part-00000").read_text("utf-8"))
        input_cols = va_meta["paramMap"]["inputCols"]

        # Tree weights
        tm_files = sorted((gbt_dir / "treesMetadata").glob("part-*.parquet"))
        tm_df = pd.concat([pd.read_parquet(f) for f in tm_files], ignore_index=True)
        tm_df = tm_df.sort_values("treeID").reset_index(drop=True)
        weights = {int(r["treeID"]): float(r["weights"]) for _, r in tm_df.iterrows()}

        # Tree nodes
        data_files = sorted((gbt_dir / "data").glob("part-*.parquet"))
        data_df = pd.concat([pd.read_parquet(f) for f in data_files], ignore_index=True)

        def _convert_node(node):
            split = None
            if node["leftChild"] != -1 and node.get("split") is not None:
                s = node["split"]
                feat_idx = int(s["featureIndex"])
                num_cat = int(s["numCategories"])
                thresholds = [float(x) for x in s["leftCategoriesOrThreshold"]]
                if num_cat == -1:
                    split = {"featureIndex": feat_idx, "threshold": thresholds[0]}
                else:
                    split = {"featureIndex": feat_idx, "leftCategories": thresholds}
            return {
                "id": int(node["id"]),
                "prediction": float(node["prediction"]),
                "leftChild": int(node["leftChild"]),
                "rightChild": int(node["rightChild"]),
                "split": split,
            }

        trees_nodes: dict = {}
        for _, row in data_df.iterrows():
            tid = int(row["treeID"])
            nd = _convert_node(row["nodeData"])
            # Use string keys — _traverse() looks up nodes[str(node_id)]
            trees_nodes.setdefault(tid, {})[str(nd["id"])] = nd

        trees = [
            {"treeID": tid, "weight": weights[tid], "nodes": nodes}
            for tid, nodes in sorted(trees_nodes.items())
        ]

        # GBT metadata
        gbt_meta = json.loads((gbt_dir / "metadata" / "part-00000").read_text("utf-8"))
        num_classes = gbt_meta.get("numClasses", 2)

        # MLflow manifest → model_uuid
        mlmodel_path = model_dir / "MLmodel"
        model_uuid = "unknown"
        utc_created = "unknown"
        pyspark_version = "unknown"
        if mlmodel_path.exists():
            mlmodel = yaml.safe_load(mlmodel_path.read_text("utf-8"))
            model_uuid = mlmodel.get("model_uuid", "unknown")
            utc_created = mlmodel.get("utc_time_created", "unknown")
            pyspark_version = mlmodel.get("flavors", {}).get("spark", {}).get("pyspark_version", "unknown")

        return {
            "model_uuid": model_uuid,
            "utc_time_created": utc_created,
            "pyspark_version": pyspark_version,
            "num_classes": num_classes,
            "input_cols": input_cols,
            "trees": trees,
        }

    # ── Reference data loading ───────────────────────────────

    def _load_reference_data_from_fabric(self, fabric_client) -> None:
        logger.info("Loading reference data from Fabric Delta tables …")
        self.targets_df = fabric_client.read_delta_table(settings.FABRIC_TARGETS_TABLE)
        self.scopes_df = fabric_client.read_delta_table(settings.FABRIC_SCOPES_TABLE)
        obs_df = fabric_client.read_delta_table(settings.FABRIC_OBSERVATIONS_TABLE)
        self._verified_mappings = self._build_verified_mappings(obs_df)
        self.mt_source_values = self._build_mt_source_values(obs_df)
        self.tbl_dim_cols = self._build_tbl_dim_index(obs_df)
        try:
            combined_df = fabric_client.read_delta_table(settings.FABRIC_COMBINED_OVERVIEW_TABLE)
            logger.info(
                "combined overview table loaded from Fabric '%s': %d rows.",
                settings.FABRIC_COMBINED_OVERVIEW_TABLE,
                len(combined_df),
            )
            before = len(combined_df)
            combined_df = combined_df.drop_duplicates()
            if len(combined_df) < before:
                logger.info(
                    "combined overview table: removed %d duplicate rows (%d remain).",
                    before - len(combined_df),
                    len(combined_df),
                )
            self.combined_overview_df = self._standardize_overview_columns(combined_df)
            self.overview_df = self.combined_overview_df[
                self.combined_overview_df["overview_source"] == "mapping_table"
            ].copy() if "overview_source" in self.combined_overview_df.columns else None
            self.derivation_df = self.combined_overview_df[
                self.combined_overview_df["overview_source"] == "derivation"
            ].copy() if "overview_source" in self.combined_overview_df.columns else None
            self.defined_value_df = self.combined_overview_df[
                self.combined_overview_df["overview_source"] == "defined_value"
            ].copy() if "overview_source" in self.combined_overview_df.columns else None
            if "overview_source" not in self.combined_overview_df.columns:
                logger.warning(
                    "combined overview missing 'overview_source'; type-specific overview lookups will stay empty. Columns: %s",
                    self.combined_overview_df.columns.tolist(),
                )
        except Exception as exc:
            logger.warning("combined overview table load failed (non-critical): %s", exc)
            self.combined_overview_df = None
            self.overview_df = None
            self.derivation_df = None
            self.defined_value_df = None

        # Load transactional table schemas from Engines workspace
        self._load_transactional_schemas(fabric_client)
        # Load blueprint text descriptions for target values
        self._load_blueprint_descriptions(fabric_client)
        logger.info(
            "Reference data from Fabric: %d target rows, %d scope rows, %d verified mapping keys.",
            len(self.targets_df), len(self.scopes_df), len(self._verified_mappings),
        )

    @staticmethod
    def _standardize_overview_columns(df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            "transactional_table_name": "transactional_data_table_name",
            "table_name": "transactional_data_table_name",
            "input_parameter": "mapping_input_parameter",
        }
        available = {src: dst for src, dst in rename_map.items() if src in df.columns and dst not in df.columns}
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

    def _combine_overview_frames(self) -> Optional[pd.DataFrame]:
        frames: List[pd.DataFrame] = []
        for source_name, frame in [
            ("mapping_table", self.overview_df),
            ("derivation", self.derivation_df),
            ("defined_value", self.defined_value_df),
        ]:
            if frame is None or frame.empty:
                logger.warning("combined overview: source '%s' unavailable or empty.", source_name)
                continue
            normalized = self._standardize_overview_columns(frame.copy())
            normalized["overview_source"] = source_name
            frames.append(normalized)

        if not frames:
            logger.warning("combined overview: no overview tables available from Fabric.")
            return None

        combined = pd.concat(frames, ignore_index=True, sort=False)
        combined = combined.drop_duplicates()
        logger.info(
            "combined overview built: %d rows from %d source tables.",
            len(combined),
            len(frames),
        )
        return combined

    def get_available_transactional_tables(self) -> List[str]:
        df = self.combined_overview_df
        if df is None or df.empty:
            return []
        col = "transactional_data_table_name"
        if col not in df.columns:
            logger.warning("combined overview missing '%s' column; columns: %s", col, df.columns.tolist())
            return []
        return sorted(
            {
                str(table_name).strip()
                for table_name in df[col].dropna().tolist()
                if str(table_name).strip()
            }
        )

    def get_available_dimensions(self) -> List[str]:
        df = self.combined_overview_df
        if df is None or df.empty:
            return []
        col = "dimension"
        if col not in df.columns:
            logger.warning("combined overview missing '%s' column; columns: %s", col, df.columns.tolist())
            return []
        return sorted(
            {
                str(dimension).strip()
                for dimension in df[col].dropna().tolist()
                if str(dimension).strip()
            }
        )

    def _load_transactional_schemas(self, fabric_client) -> None:
        """
        Build {table_name: [col1, col2, ...]} for every transactional table that
        appears in the overview / derivation reference tables.

        Primary source (always available):
          Parse the comma-separated `mapping_input_parameter` column from
          overview_df and derivation_df.  No Engines-lakehouse access needed.

        Supplementary source (if Service Principal has access):
          Read the full Delta schema from the Engines lakehouse and MERGE the
          extra columns in.  Failures are logged as warnings.
        """
        result: Dict[str, set] = {}

        # ── Diagnostic: log what columns overview_df / derivation_df have ──
        for df_label, df in [
            ("overview_df", self.overview_df),
            ("derivation_df", self.derivation_df),
            ("defined_value_df", self.defined_value_df),
        ]:
            if df is None:
                logger.warning("_load_transactional_schemas: %s is None — skipping.", df_label)
            elif df.empty:
                logger.warning("_load_transactional_schemas: %s is empty — skipping.", df_label)
            else:
                logger.info("_load_transactional_schemas: %s has %d rows, columns: %s",
                            df_label, len(df), df.columns.tolist())

        # ── Collect all transactional table names (even without mapping_input_parameter) ──
        all_table_names: set = set()
        # 1. all three overview tables read via Service Principal from Fabric
        for df in [self.overview_df, self.derivation_df, self.defined_value_df]:
            if df is None or df.empty:
                continue
            normalized_df = self._standardize_overview_columns(df)
            if "transactional_data_table_name" not in normalized_df.columns:
                continue
            for tname in normalized_df["transactional_data_table_name"].dropna().unique():
                tname = str(tname).strip()
                if tname:
                    all_table_names.add(tname)

        logger.info("_load_transactional_schemas: %d distinct transactional table names found: %s",
                    len(all_table_names), sorted(all_table_names))

        # ── Primary: parse mapping_input_parameter from all overview sources ──
        for df_name, df in [
            ("overview", self.overview_df),
            ("derivation", self.derivation_df),
            ("defined_value", self.defined_value_df),
        ]:
            if df is None or df.empty:
                continue
            normalized_df = self._standardize_overview_columns(df)
            if "transactional_data_table_name" not in normalized_df.columns or "mapping_input_parameter" not in normalized_df.columns:
                logger.warning(
                    "_load_transactional_schemas: %s_df missing required columns "
                    "(need 'transactional_data_table_name' and 'mapping_input_parameter', have: %s)",
                    df_name, normalized_df.columns.tolist(),
                )
                continue
            for _, row in normalized_df.iterrows():
                tname = str(row.get("transactional_data_table_name") or "").strip()
                params = str(row.get("mapping_input_parameter") or "").strip()
                if not tname or not params or params.lower() == "nan":
                    continue
                cols = [c.strip().strip("()") for c in params.split(",") if c.strip()]
                result.setdefault(tname, set()).update(c for c in cols if c)

        primary_count = len(result)
        logger.info(
            "Transactional columns (primary — from mapping_input_parameter): %d tables.",
            primary_count,
        )

        # ── Supplementary: try Engines lakehouse Delta schemas for ALL known tables ──
        # Uses all_table_names (not just result.keys()) so tables without
        # mapping_input_parameter still get their full Delta schema loaded.
        for tname in all_table_names:
            try:
                schema_cols = fabric_client.read_table_columns(
                    tname,
                    workspace=settings.FABRIC_ENGINES_WORKSPACE,
                    lakehouse=settings.FABRIC_ENGINES_LAKEHOUSE,
                )
                result.setdefault(tname, set()).update(schema_cols)
                logger.info("  %s → loaded %d schema cols from Engines Delta", tname, len(schema_cols))
            except Exception as exc:
                logger.warning(
                    "_load_transactional_schemas: read_table_columns('%s') failed: %s",
                    tname, exc,
                )

        self.table_columns = {t: sorted(list(cols)) for t, cols in result.items()}
        logger.info(
            "Transactional schemas final: %d tables, %d total columns.",
            len(self.table_columns),
            sum(len(v) for v in self.table_columns.values()),
        )
    def _load_blueprint_descriptions(self, fabric_client) -> None:
        """
        Load text descriptions from all *_text_blueprint tables in the
        Engines workspace.  Builds a lookup dict keyed by
        (dimension_norm, target_value_norm) → [desc1, desc2, …].
        """
        result: Dict[tuple, list] = {}
        for dim_name, (slug, text_col) in settings.BLUEPRINT_TABLE_MAP.items():
            table = f"{settings.BLUEPRINT_TABLE_PREFIX}{slug}{settings.BLUEPRINT_TABLE_SUFFIX}"
            key_col = f"cid_{slug}"
            try:
                df = fabric_client.read_delta_table(
                    table,
                    workspace=settings.FABRIC_ENGINES_WORKSPACE,
                    lakehouse=settings.FABRIC_ENGINES_LAKEHOUSE,
                )
                dim_norm = normalize(dim_name)
                for _, row in df.iterrows():
                    val = normalize(str(row.get(key_col, "")))
                    desc = normalize(str(row.get(text_col, "")))
                    if val and desc:
                        result.setdefault((dim_norm, val), []).append(desc)
                logger.info("Blueprint '%s': %d description rows loaded.", dim_name, len(df))
            except Exception as exc:
                logger.warning("Blueprint table '%s' load failed (non-critical): %s", table, exc)

        self.blueprint_descriptions = result
        logger.info(
            "Blueprint descriptions: %d (dimension, value) keys loaded.",
            len(result),
        )

    @staticmethod
    def _build_verified_mappings(obs_df: pd.DataFrame) -> Dict[tuple, frozenset]:
        """
        Build a lookup dict from ml_value_mapping_observations.

        Key:   (scope_key_norm, source_value_norm)
               scope_key = mapping_table_name if non-empty, else dimension
        Value: frozenset of normalized target_values that are verified for this pair
        """
        result: Dict[tuple, set] = {}
        for _, row in obs_df.iterrows():
            mapping_table = str(row.get("mapping_table_name") or "")
            dimension = str(row.get("dimension") or "")
            scope_key = mapping_table if mapping_table else dimension
            source_val = str(row.get("source_value") or "")
            target_val = str(row.get("target_value") or "")
            if not scope_key or not source_val or not target_val:
                continue
            key = (normalize(scope_key), normalize(source_val))
            result.setdefault(key, set()).add(normalize(target_val))
        return {k: frozenset(v) for k, v in result.items()}

    @staticmethod
    def _build_tbl_dim_index(obs_df: pd.DataFrame) -> Dict[str, Dict[str, frozenset]]:
        """
        Build {tbl_norm: {dim_norm: frozenset(col_norms)}} from observations.
        Used by scope_recommender_service for neighbor_dim_support feature:
        \"how many OTHER columns in the same transactional table have also been
        observed mapping to the same dimension as the candidate MT?\"
        """
        result: Dict[str, Dict[str, set]] = {}
        for _, row in obs_df.iterrows():
            tbl = normalize(str(row.get("transactional_table_name") or ""))
            dim = normalize(str(row.get("dimension") or ""))
            col = normalize(str(row.get("source_column_name") or ""))
            if tbl and dim and col:
                result.setdefault(tbl, {}).setdefault(dim, set()).add(col)
        frozen = {t: {d: frozenset(cols) for d, cols in dims.items()} for t, dims in result.items()}
        logger.info("tbl_dim_cols built: %d tables, %d (tbl,dim) pairs.",
                    len(frozen), sum(len(v) for v in frozen.values()))
        return frozen

    @staticmethod
    def _build_mt_source_values(obs_df: pd.DataFrame) -> Dict[str, frozenset]:
        """
        Build {mt_name_norm: frozenset_of_source_value_norms} from observations.
        Used by scope_recommender_service for Jaccard overlap (werte_overlap feature).
        """
        result: Dict[str, set] = {}
        for _, row in obs_df.iterrows():
            mt = str(row.get("mapping_table_name") or "").strip()
            sv = str(row.get("source_value") or "").strip()
            if mt and sv:
                result.setdefault(normalize(mt), set()).add(normalize(sv))
        return {k: frozenset(v) for k, v in result.items()}

    # ── Derivation Suggestions ───────────────────────────────

    @staticmethod
    def _dim_similarity(a: str, b: str) -> float:
        """Normalized similarity between two dimension names."""
        return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()

    def suggest_derivation(
        self,
        table_name: str,
        dimension: str,
        input_columns: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Suggest derivation logic for a (table, dimension) pair.

        Match strategy (3 tiers):
          1. Exact match: same dimension + same table → score 1.0
          2. Dimension transfer: same dimension, different table → score 0.9
          3. Fuzzy match: similar dimension name via Levenshtein → score ≤ 0.8
        """
        if self.derivation_df is None or self.derivation_df.empty:
            return []

        df = self.derivation_df
        dim_norm = dimension.lower().strip()
        tbl_norm = table_name.lower().strip()
        results: List[Dict] = []

        # Tier 1: exact match (dimension + table)
        exact = df[
            (df["dimension"].str.lower().str.strip() == dim_norm)
            & (df["transactional_data_table_name"].str.lower().str.strip() == tbl_norm)
        ]
        for _, row in exact.iterrows():
            results.append(self._derivation_row_to_dict(row, 1.0, "exact"))

        if results:
            return results

        # Tier 2: dimension transfer (same dimension, different table)
        dim_match = df[df["dimension"].str.lower().str.strip() == dim_norm]
        for _, row in dim_match.iterrows():
            results.append(self._derivation_row_to_dict(row, 0.9, "dimension_transfer"))

        if results:
            return results

        # Tier 3: semantic dimension match (embedding-based, cross-language)
        from services.embedding_service import embedding_service
        unique_dims = df["dimension"].dropna().unique()
        dim_emb = embedding_service.get_embedding(dim_norm)
        scored = []
        for d in unique_dims:
            d_norm = d.lower().strip()
            sim = embedding_service.cosine_similarity(
                dim_emb, embedding_service.get_embedding(d_norm)
            )
            if sim >= 0.5:
                scored.append((d, sim))
        scored.sort(key=lambda x: x[1], reverse=True)

        for dim_name, sim in scored[:3]:
            matches = df[df["dimension"].str.lower().str.strip() == dim_name.lower().strip()]
            for _, row in matches.iterrows():
                results.append(
                    self._derivation_row_to_dict(row, round(sim * 0.85, 4), "semantic")
                )

        return results

    @staticmethod
    def _derivation_row_to_dict(row: pd.Series, score: float, match_type: str) -> Dict:
        return {
            "dimension": str(row.get("dimension") or ""),
            "transactional_data_table_name": str(row.get("transactional_data_table_name") or ""),
            "derivation_logic": str(row.get("derivation_logic") or "") if pd.notna(row.get("derivation_logic")) else None,
            "derivation_logic_code": str(row.get("derivation_logic_code") or "") if pd.notna(row.get("derivation_logic_code")) else None,
            "mapping_input_parameter": str(row.get("mapping_input_parameter") or "") if pd.notna(row.get("mapping_input_parameter")) else None,
            "score": score,
            "match_type": match_type,
        }

    # ── Defined Value Suggestions ────────────────────────────

    def suggest_defined_value(
        self,
        table_name: str,
        dimension: str,
    ) -> List[Dict]:
        """
        Suggest defined values for a (table, dimension) pair.

        Same 3-tier match strategy as derivation suggestions.
        """
        if self.defined_value_df is None or self.defined_value_df.empty:
            return []

        df = self.defined_value_df
        dim_norm = dimension.lower().strip()
        tbl_norm = table_name.lower().strip()
        results: List[Dict] = []

        # Tier 1: exact match
        exact = df[
            (df["dimension"].str.lower().str.strip() == dim_norm)
            & (df["transactional_data_table_name"].str.lower().str.strip() == tbl_norm)
        ]
        for _, row in exact.iterrows():
            results.append(self._defined_value_row_to_dict(row, 1.0, "exact"))

        if results:
            return results

        # Tier 2: dimension transfer
        dim_match = df[df["dimension"].str.lower().str.strip() == dim_norm]
        for _, row in dim_match.iterrows():
            results.append(self._defined_value_row_to_dict(row, 0.9, "dimension_transfer"))

        if results:
            return results

        # Tier 3: semantic dimension match (embedding-based, cross-language)
        from services.embedding_service import embedding_service
        unique_dims = df["dimension"].dropna().unique()
        dim_emb = embedding_service.get_embedding(dim_norm)
        scored = []
        for d in unique_dims:
            d_norm = d.lower().strip()
            sim = embedding_service.cosine_similarity(
                dim_emb, embedding_service.get_embedding(d_norm)
            )
            if sim >= 0.5:
                scored.append((d, sim))
        scored.sort(key=lambda x: x[1], reverse=True)

        for dim_name, sim in scored[:3]:
            matches = df[df["dimension"].str.lower().str.strip() == dim_name.lower().strip()]
            for _, row in matches.iterrows():
                results.append(
                    self._defined_value_row_to_dict(row, round(sim * 0.85, 4), "semantic")
                )

        return results

    @staticmethod
    def _defined_value_row_to_dict(row: pd.Series, score: float, match_type: str) -> Dict:
        return {
            "dimension": str(row.get("dimension") or ""),
            "transactional_data_table_name": str(row.get("transactional_data_table_name") or ""),
            "defined_values": str(row.get("defined_values") or "") if pd.notna(row.get("defined_values")) else None,
            "score": score,
            "match_type": match_type,
        }

    def shutdown(self) -> None:
        logger.info("ModelService shutdown (nothing to stop).")

    # ── Overview-Based Type Score ────────────────────────────

    def check_overview_for_mapping_table(
        self, table_name: str, dimension: str,
    ) -> float:
        """Check overview_df for a mapping-table entry for this (table, dim). Returns score 0-1."""
        if self.overview_df is None or self.overview_df.empty:
            return 0.0
        dim_norm = dimension.lower().strip()
        tbl_norm = table_name.lower().strip()
        df = self.overview_df
        if "dimension" not in df.columns or "transactional_data_table_name" not in df.columns:
            return 0.0
        # Exact match
        exact = df[
            (df["dimension"].str.lower().str.strip() == dim_norm)
            & (df["transactional_data_table_name"].str.lower().str.strip() == tbl_norm)
        ]
        if len(exact) > 0:
            return 1.0
        # Same dimension, different table
        dim_match = df[df["dimension"].str.lower().str.strip() == dim_norm]
        if len(dim_match) > 0:
            return 0.85
        # Semantic dimension match
        from services.embedding_service import embedding_service
        dim_emb = embedding_service.get_embedding(dim_norm)
        unique_dims = df["dimension"].dropna().unique()
        best = 0.0
        for d in unique_dims:
            sim = embedding_service.cosine_similarity(
                dim_emb, embedding_service.get_embedding(d.lower().strip())
            )
            if sim > best:
                best = sim
        return round(best * 0.8, 4) if best >= 0.5 else 0.0

    # ── Inference ────────────────────────────────────────────

    def predict(
        self,
        source_values: List[str],
        scope: Dict[str, Any],
    ) -> List[Dict]:
        """
        For each *source_value* return top-N ranked candidates.

        Returns::

            [
                {
                    "source_value": "PA_1234",
                    "candidates": [
                        {"target_value": "PA_0708", "score": 0.92, "rank": 1},
                        …
                    ]
                },
                …
            ]
        """
        t0 = time.perf_counter()
        candidates = self._filter_candidates(scope)
        num_candidates = len(candidates)
        if candidates.empty:
            logger.info(
                "predict: scope=%s → 0 candidates after filter, returning empty.",
                scope.get("mapping_table_name") or scope.get("dimension"),
            )
            return [{"source_value": sv, "candidates": []} for sv in source_values]

        results: List[Dict] = []
        for source_value in source_values:
            features_df = compute_features_batch(
                source_value, candidates, scope,
                blueprint_descriptions=self.blueprint_descriptions,
            )
            if features_df.empty:
                results.append({"source_value": source_value, "candidates": []})
                continue

            candidate_values = features_df["_candidate_target_value"].tolist()
            # Use the feature columns from the loaded model (version-safe):
            # self.input_cols reflects what the GBT was trained on (from VectorAssembler
            # metadata). If a model feature col is not computed by the backend,
            # fill with 0.0 so that tree featureIndex values remain correct.
            # Fall back to FEATURE_COLUMNS for models without input_cols.
            active_cols = self.input_cols if self.input_cols else FEATURE_COLUMNS
            feature_matrix = [
                [features_df.iloc[i][c] if c in features_df.columns else 0.0 for c in active_cols]
                for i in range(len(features_df))
            ]

            scores = [
                _gbt_predict_proba(self.trees, row) for row in feature_matrix
            ]

            # Business-rule override: verified mappings from ml_value_mapping_observations
            # (confirmed bridge-table mappings) always rank above GBT-only candidates.
            # A +2.0 boost exceeds the maximum GBT score of 1.0, guaranteeing Rank 1.
            # The displayed score is clamped back to [0, 1].
            mapping_table = scope.get("mapping_table_name") or ""
            dimension = scope.get("dimension") or ""
            scope_key = mapping_table if mapping_table else dimension
            verified_key = (normalize(scope_key), normalize(source_value))
            verified_targets = self._verified_mappings.get(verified_key, frozenset())

            adjusted_scores = [
                s + 2.0 if normalize(tv) in verified_targets else s
                for s, tv in zip(scores, candidate_values)
            ]

            scored = sorted(
                zip(candidate_values, adjusted_scores),
                key=lambda x: x[1],
                reverse=True,
            )
            top_n = scored[: settings.TOP_N_SUGGESTIONS]

            results.append(
                {
                    "source_value": source_value,
                    "candidates": [
                        # Clamp score back to [0, 1] — the +2.0 boost is
                        # internal ranking only and should not be exposed.
                        {"target_value": tv, "score": round(min(s, 1.0), 4), "rank": i + 1}
                        for i, (tv, s) in enumerate(top_n)
                    ],
                }
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "predict: %d source_value(s), %d candidates, %d trees → %.1f ms",
            len(source_values),
            num_candidates,
            len(self.trees),
            elapsed_ms,
        )
        return results

    # ── Candidate filtering ──────────────────────────────────

    def _filter_candidates(self, scope: Dict[str, Any]) -> pd.DataFrame:
        df = self.targets_df

        if df is None or df.empty:
            return pd.DataFrame()

        mapping_table = scope.get("mapping_table_name")
        dimension = scope.get("dimension")
        source_system = scope.get("source_system_hint")

        if mapping_table:
            filtered = df[df["mapping_table_name"] == mapping_table]
        elif dimension:
            filtered = df[df["dimension"] == dimension]
        else:
            filtered = df

        if filtered.empty and (mapping_table or dimension or source_system):
            logger.info(
                "_filter_candidates: scoped filter returned 0 rows for mapping_table=%r dimension=%r source_system=%r; falling back to global candidate set.",
                mapping_table,
                dimension,
                source_system,
            )
            filtered = df

        # Narrow by source_system if provided
        if source_system and not filtered.empty:
            sys_filtered = filtered[filtered["source_system_hint"] == source_system]
            if not sys_filtered.empty:
                filtered = sys_filtered

        # Keep one row per candidate_target_value (highest target_frequency)
        if not filtered.empty:
            filtered = (
                filtered.sort_values("target_frequency", ascending=False)
                .drop_duplicates(subset=["candidate_target_value"], keep="first")
                .reset_index(drop=True)
            )

        return filtered


# Singleton used by routers and startup
model_service = ModelService()
