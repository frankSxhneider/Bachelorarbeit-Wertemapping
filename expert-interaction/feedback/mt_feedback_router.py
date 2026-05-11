import asyncio
import logging

from fastapi import APIRouter, HTTPException
from models.schemas import (
    MTFeedbackRequest,
    MTFeedbackResponse,
    MTFeedbackListResponse,
    MTFeedbackEntry,
    MTTypeFeedbackRequest,
    MTColumnFeedbackRequest,
)
from services import mt_feedback_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["mt-feedback"])


def _bg_upload():
    try:
        n = mt_feedback_service.upload_to_lakehouse()
        if n:
            logger.info("Auto-upload: %d MT feedback rows sent to Lakehouse.", n)
    except Exception as exc:
        logger.warning("Auto-upload of MT feedback failed (non-fatal): %s", exc)


@router.post("/mt-feedback", response_model=MTFeedbackResponse)
async def post_mt_feedback(req: MTFeedbackRequest):
    """Record expert feedback (accept / reject / correct) for a scope-level recommendation."""
    fid = mt_feedback_service.submit_feedback(
        transactional_table=req.transactional_table,
        dimension=req.dimension,
        recommended_mapping_table=req.recommended_mapping_table,
        recommended_type=req.recommended_type,
        action=req.action,
        user_id=req.user_id,
        column_name=req.column_name,
        corrected_mapping_table=req.corrected_mapping_table,
        note=req.note,
    )
    asyncio.get_event_loop().run_in_executor(None, _bg_upload)
    return MTFeedbackResponse(success=True, feedback_id=fid)


@router.post("/mt-feedback/type", response_model=MTFeedbackResponse)
async def post_mt_type_feedback(req: MTTypeFeedbackRequest):
    """Record that the recommended mapping type (mapping_table / derivation / defined_value) was wrong."""
    fid = mt_feedback_service.submit_type_feedback(
        transactional_table=req.transactional_table,
        dimension=req.dimension,
        recommended_type=req.recommended_type,
        correct_type=req.correct_type,
        user_id=req.user_id,
        column_name=req.column_name,
    )
    asyncio.get_event_loop().run_in_executor(None, _bg_upload)
    return MTFeedbackResponse(success=True, feedback_id=fid)


@router.post("/mt-feedback/column", response_model=MTFeedbackResponse)
async def post_mt_column_feedback(req: MTColumnFeedbackRequest):
    """Record whether the recommended source column was correct."""
    fid = mt_feedback_service.submit_column_feedback(
        transactional_table=req.transactional_table,
        dimension=req.dimension,
        column_name=req.column_name,
        was_correct=req.was_correct,
        user_id=req.user_id,
    )
    asyncio.get_event_loop().run_in_executor(None, _bg_upload)
    return MTFeedbackResponse(success=True, feedback_id=fid)


@router.get("/mt-feedback", response_model=MTFeedbackListResponse)
async def list_mt_feedback():
    """Return all stored MT-Mapping feedback entries."""
    entries = mt_feedback_service.get_all_feedback()
    return MTFeedbackListResponse(
        feedback=[MTFeedbackEntry(**e) for e in entries if e.get("feedback_level", "mt") == "mt"],
        total=len(entries),
    )


@router.post("/mt-feedback/upload", response_model=dict)
async def upload_mt_feedback_to_lakehouse():
    """
    Manually trigger upload of all accumulated MT-Mapping feedback to Fabric Lakehouse.
    (Auto-upload already fires on every feedback POST — this is for admin/debug use.)
    """
    try:
        uploaded = mt_feedback_service.upload_to_lakehouse()
        return {"success": True, "uploaded_rows": uploaded}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Lakehouse upload failed: {exc}") from exc
