"""\nScope-level feedback service — captures expert decisions on mapping-table\nrecommendations (accept / reject / correct) and uploads them to the Fabric\nLakehouse.  Free-text corrections are normalised via LLM into structured\ntraining pairs for the scope-selection model (Sec. 4.4).\n"""

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from config import settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()

# Store alongside the regular feedback, but in its own file
_MT_FEEDBACK_FILE = Path(settings.FEEDBACK_FILE).parent / "mt_feedback.json"


def _read() -> List[Dict]:
    if not _MT_FEEDBACK_FILE.exists():
        return []
    with open(_MT_FEEDBACK_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def _write(entries: List[Dict]) -> None:
    _MT_FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_MT_FEEDBACK_FILE, "w", encoding="utf-8") as fh:
        json.dump(entries, fh, ensure_ascii=False, indent=2)


def _normalize_mt_name(raw_name: str) -> Optional[str]:
    """
    Try to match a free-text correction against canonical MT names from the
    scope catalog.  Returns the best matching canonical name or None.
    Order of attempts: exact, case-insensitive exact, prefix/suffix substring.
    """
    try:
        from services.model_service import model_service
        if model_service.scopes_df is None:
            return None
        known: List[str] = (
            model_service.scopes_df["mapping_table_name"]
            .dropna()
            .unique()
            .tolist()
        )
        needle = raw_name.strip()
        # 1. Exact match
        if needle in known:
            return needle
        # 2. Case-insensitive exact
        needle_l = needle.lower()
        for mt in known:
            if mt.lower() == needle_l:
                return mt
        # 3. Substring (needle contained in mt name or vice versa)
        for mt in known:
            if needle_l in mt.lower() or mt.lower() in needle_l:
                return mt
        return None
    except Exception as exc:
        logger.debug("_normalize_mt_name failed for %r: %s", raw_name, exc)
        return None


def _llm_normalize_correction(note_text: str, known_mts: List[str]) -> Optional[str]:
    """
    Use the Nexus OpenAI-compatible endpoint to map a free-text correction / note to a canonical MT name.
    Called when fuzzy matching in ``_normalize_mt_name`` returns None.
    """
    if not (settings.NEXUS_ONEAPI_KEY and known_mts):
        return None
    try:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            api_key=settings.NEXUS_ONEAPI_KEY,
            azure_endpoint=settings.NEXUS_OPENAI_ENDPOINT,
            api_version=settings.NEXUS_OPENAI_API_VERSION,
        )
        mt_list = "\n".join(f"- {m}" for m in known_mts[:150])
        prompt = (
            "You are a data integration expert. The user entered text referring to a mapping table.\n"
            f'User text: "{note_text}"\n\n'
            "Return ONLY the exact canonical table name from the list below that best matches, "
            'or "UNKNOWN" if none is a good match:\n'
            f"{mt_list}"
        )
        resp = client.chat.completions.create(
            model=settings.OPENAI_CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60,
            temperature=0,
        )
        result = resp.choices[0].message.content.strip().strip('"').strip("'")
        if result in known_mts:
            return result
        result_l = result.lower()
        for mt in known_mts:
            if mt.lower() == result_l:
                return mt
        return None
    except Exception as exc:
        logger.debug("LLM MT normalization failed: %s", exc)
        return None


def _build_note_training_pairs(entries: List[Dict]) -> List[Dict]:
    """
    For feedback entries that carry a ``note`` or an unresolved correction,
    use LLM-based name resolution and generate structured training pairs that
    can be merged with ``ml_mapping_table_match_training_pairs`` in the
    training notebook.

    Schema (mirrors the training table):
        tbl, col, dimension, mt_name,
        dimension_match, scope_dim_exact, system_match,
        col_name_sim, token_jaccard_col, value_overlap,
        label, source, note_raw
    """
    try:
        from services.model_service import model_service
        known_mts: List[str] = (
            model_service.scopes_df["mapping_table_name"].dropna().unique().tolist()
            if model_service.scopes_df is not None else []
        )
    except Exception:
        known_mts = []

    pairs: List[Dict] = []
    for e in entries:
        note = (e.get("note") or "").strip()
        action = e.get("action", "")
        corrected_raw = (e.get("corrected_mapping_table") or "").strip()
        corrected_norm = (e.get("corrected_mapping_table_normalized") or "").strip()

        # Only process entries that carry user-provided text
        text_payload = note or corrected_raw
        if not text_payload:
            continue

        # Resolve canonical MT name: prefer already-normalised value, then LLM
        resolved_mt = corrected_norm or _llm_normalize_correction(text_payload, known_mts)
        if not resolved_mt:
            logger.debug(
                "Could not resolve MT from note '%s' — skipping training pair.",
                text_payload[:80],
            )
            continue

        label = 1 if action in ("accept", "correct") else 0

        pairs.append({
            "tbl": e.get("transactional_table", ""),
            "col": e.get("column_name", ""),
            "dimension": e.get("dimension", ""),
            "mt_name": resolved_mt,
            # Feature values are approximated; model can down-weight these via source flag
            "dimension_match": 1.0 if label == 1 else 0.0,
            "scope_dim_exact": 0.5,
            "system_match": 0.5,
            "col_name_sim": 0.5,
            "token_jaccard_col": 0.5,
            "value_overlap": 0.5,
            "label": label,
            "source": "user_note",
            "note_raw": text_payload[:200],
        })

        # If it was a correction, also add a negative sample for the wrongly recommended MT
        recommended = (e.get("recommended_mapping_table") or "").strip()
        if action == "correct" and recommended and recommended != resolved_mt:
            pairs.append({
                "tbl": e.get("transactional_table", ""),
                "col": e.get("column_name", ""),
                "dimension": e.get("dimension", ""),
                "mt_name": recommended,
                "dimension_match": 0.0,
                "scope_dim_exact": 0.5,
                "system_match": 0.5,
                "col_name_sim": 0.5,
                "token_jaccard_col": 0.5,
                "value_overlap": 0.5,
                "label": 0,
                "source": "user_note",
                "note_raw": text_payload[:200],
            })

    return pairs


def submit_feedback(
    transactional_table: str,
    dimension: str,
    recommended_mapping_table: str,
    recommended_type: str,
    action: str,
    user_id: str,
    column_name: Optional[str] = None,
    corrected_mapping_table: Optional[str] = None,
    note: Optional[str] = None,
) -> str:
    """Append a feedback entry and return its id."""
    # Normalize correction to canonical MT name if possible
    corrected_normalized: Optional[str] = None
    if action == "correct" and corrected_mapping_table:
        corrected_normalized = _normalize_mt_name(corrected_mapping_table)
        if corrected_normalized:
            logger.info(
                "Correction '%s' normalized to canonical MT '%s'.",
                corrected_mapping_table, corrected_normalized,
            )
        else:
            logger.info(
                "Correction '%s' could not be matched to a known MT — stored as raw.",
                corrected_mapping_table,
            )
    entry = {
        "id": uuid.uuid4().hex[:12],
        "feedback_level": "mt",
        "transactional_table": transactional_table,
        "dimension": dimension,
        "column_name": column_name,
        "recommended_mapping_table": recommended_mapping_table,
        "recommended_type": recommended_type,
        "action": action,
        "corrected_mapping_table": corrected_mapping_table,
        "corrected_mapping_table_normalized": corrected_normalized,
        "user_id": user_id,
        "note": note or "",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with _lock:
        entries = _read()
        entries.append(entry)
        _write(entries)
    logger.info(
        "MT feedback %s stored (%s on %s/%s → %s).",
        entry["id"], action, transactional_table, dimension, recommended_mapping_table,
    )
    return entry["id"]


def get_all_feedback() -> List[Dict]:
    with _lock:
        return _read()


def get_feedback_count() -> int:
    return len(get_all_feedback())


def upload_to_lakehouse() -> int:
    """
    Upload all locally stored MT feedback entries to the Fabric Lakehouse
    Delta table ``ml_mapping_table_match_feedback``.  Returns the number of rows written.

    Only rows whose ``id`` is not yet in the remote table are appended
    (de-duplication by ``id``).  If Fabric is not reachable the error is
    re-raised so the caller can return a useful HTTP response.
    """
    import pandas as pd
    from services.fabric_client import fabric_client

    entries = get_all_feedback()
    if not entries:
        logger.info("No MT feedback to upload.")
        return 0

    df = pd.DataFrame(entries)

    if not fabric_client.is_connected():
        fabric_client.connect()

    # De-duplicate against existing remote rows if the table already exists
    try:
        existing = fabric_client.read_delta_table(settings.FABRIC_MT_FEEDBACK_TABLE)
        known_ids = set(existing["id"].tolist()) if "id" in existing.columns else set()
        df = df[~df["id"].isin(known_ids)]
    except Exception:
        # Table doesn't exist yet — write all rows
        known_ids = set()

    if df.empty:
        logger.info("All MT feedback entries already in Lakehouse — nothing to upload.")
        return 0

    fabric_client.append_to_delta_table(settings.FABRIC_MT_FEEDBACK_TABLE, df)
    logger.info("Uploaded %d new MT feedback rows to Lakehouse.", len(df))

    # ── Generate training pairs from user notes / corrections ────────────
    all_entries = get_all_feedback()
    note_entries = [
        e for e in all_entries
        if e.get("feedback_level", "mt") == "mt" and (e.get("note") or e.get("corrected_mapping_table"))
    ]
    if note_entries:
        training_pairs = _build_note_training_pairs(note_entries)
        if training_pairs:
            pairs_df = pd.DataFrame(training_pairs)
            try:
                existing_pairs = fabric_client.read_delta_table(settings.FABRIC_MT_NOTE_TRAINING_TABLE)
                # Simple de-dup: remove pairs already present by (tbl+col+dimension+mt_name+source)
                merge_key = ["tbl", "col", "dimension", "mt_name", "label"]
                existing_keys = set(
                    tuple(r) for r in existing_pairs[merge_key].itertuples(index=False)
                )
                pairs_df = pairs_df[
                    ~pairs_df.apply(lambda r: tuple(r[k] for k in merge_key), axis=1).isin(existing_keys)
                ]
            except Exception:
                pass  # Table doesn't exist yet
            if not pairs_df.empty:
                fabric_client.append_to_delta_table(settings.FABRIC_MT_NOTE_TRAINING_TABLE, pairs_df)
                logger.info(
                    "Uploaded %d note-derived training pairs to '%s'.",
                    len(pairs_df), settings.FABRIC_MT_NOTE_TRAINING_TABLE,
                )

    return len(df)


def submit_type_feedback(
    transactional_table: str,
    dimension: str,
    recommended_type: str,
    correct_type: str,
    user_id: str,
    column_name: Optional[str] = None,
) -> str:
    """Record that the model predicted the wrong mapping type."""
    entry = {
        "id": uuid.uuid4().hex[:12],
        "feedback_level": "type",
        "transactional_table": transactional_table,
        "dimension": dimension,
        "column_name": column_name,
        "recommended_type": recommended_type,
        "correct_type": correct_type,
        "user_id": user_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with _lock:
        entries = _read()
        entries.append(entry)
        _write(entries)
    logger.info(
        "MT type-feedback %s stored: %s/%s recommended=%s correct=%s.",
        entry["id"], transactional_table, dimension, recommended_type, correct_type,
    )
    return entry["id"]


def submit_column_feedback(
    transactional_table: str,
    dimension: str,
    column_name: str,
    was_correct: bool,
    user_id: str,
) -> str:
    """Record whether the recommended source column was correct."""
    entry = {
        "id": uuid.uuid4().hex[:12],
        "feedback_level": "column",
        "transactional_table": transactional_table,
        "dimension": dimension,
        "column_name": column_name,
        "was_correct": was_correct,
        "user_id": user_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with _lock:
        entries = _read()
        entries.append(entry)
        _write(entries)
    logger.info(
        "MT column-feedback %s stored: %s/%s col=%s correct=%s.",
        entry["id"], transactional_table, dimension, column_name, was_correct,
    )
    return entry["id"]
