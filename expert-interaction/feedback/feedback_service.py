"""
Value-mapping feedback service — captures expert decisions (accept / reject /
correct) and persists them locally before uploading to the Fabric Lakehouse
feedback table for integration into subsequent retraining cycles (Sec. 4.4).
"""

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from config import settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()


def _read_feedback() -> List[Dict]:
    path = Path(settings.FEEDBACK_FILE)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write_feedback(entries: List[Dict]) -> None:
    path = Path(settings.FEEDBACK_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(entries, fh, ensure_ascii=False, indent=2)


def submit_feedback(
    source_value: str,
    suggested_target: str,
    action: str,
    user_id: str,
    corrected_value: str | None = None,
    mapping_table: str | None = None,
    dimension: str | None = None,
    source_column: str | None = None,
) -> str:
    """Append a feedback entry and return its id."""
    entry = {
        "id": uuid.uuid4().hex[:12],
        "source_value": source_value,
        "suggested_target": suggested_target,
        "action": action,
        "corrected_value": corrected_value,
        "user_id": user_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mapping_table": mapping_table,
        "dimension": dimension,
        "source_column": source_column,
    }
    with _lock:
        entries = _read_feedback()
        entries.append(entry)
        _write_feedback(entries)
    logger.info("Feedback %s stored (%s on %s→%s).", entry["id"], action, source_value, suggested_target)
    return entry["id"]


def get_all_feedback() -> List[Dict]:
    with _lock:
        return _read_feedback()


def get_feedback_count() -> int:
    return len(get_all_feedback())


def upload_to_lakehouse() -> int:
    """
    Upload locally stored Value-Mapping feedback to the Fabric Lakehouse
    Delta table ``ml_value_feedback_global``.  Returns the number of rows written.

    Only rows whose ``id`` is not yet in the remote table are appended
    (de-duplication by ``id``).  If Fabric is not reachable the error is
    re-raised so the caller can return a useful HTTP response.
    """
    import pandas as pd
    from services.fabric_client import fabric_client

    entries = get_all_feedback()
    if not entries:
        logger.info("No value-mapping feedback to upload.")
        return 0

    df = pd.DataFrame(entries)

    if not fabric_client.is_connected():
        fabric_client.connect()

    try:
        existing = fabric_client.read_delta_table(settings.FABRIC_VALUE_FEEDBACK_TABLE)
        known_ids = set(existing["id"].tolist()) if "id" in existing.columns else set()
        df = df[~df["id"].isin(known_ids)]
    except Exception:
        pass  # Table doesn't exist yet — write all rows

    if df.empty:
        logger.info("All value-mapping feedback entries already in Lakehouse — nothing to upload.")
        return 0

    fabric_client.append_to_delta_table(settings.FABRIC_VALUE_FEEDBACK_TABLE, df)
    logger.info("Uploaded %d new value-mapping feedback rows to Lakehouse.", len(df))
    return len(df)
