import asyncio
import logging

from fastapi import APIRouter
from models.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    FeedbackListResponse,
)
from services import feedback_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["feedback"])


def _bg_upload():
    try:
        n = feedback_service.upload_to_lakehouse()
        if n:
            logger.info("Auto-upload: %d value-mapping feedback rows sent to Lakehouse.", n)
    except Exception as exc:
        logger.warning("Auto-upload of value-mapping feedback failed (non-fatal): %s", exc)


@router.post("/feedback", response_model=FeedbackResponse)
async def post_feedback(req: FeedbackRequest):
    """Record expert feedback (accept / reject / correct) for a value-mapping suggestion."""
    fid = feedback_service.submit_feedback(
        source_value=req.source_value,
        suggested_target=req.suggested_target,
        action=req.action,
        user_id=req.user_id,
        corrected_value=req.corrected_value,
        mapping_table=req.mapping_table,
        dimension=req.dimension,
        source_column=req.source_column,
    )
    # Fire-and-forget upload — never blocks the HTTP response
    asyncio.get_event_loop().run_in_executor(None, _bg_upload)
    return FeedbackResponse(success=True, feedback_id=fid)


@router.get("/feedback", response_model=FeedbackListResponse)
async def list_feedback():
    """Return all stored feedback entries."""
    entries = feedback_service.get_all_feedback()
    return FeedbackListResponse(feedback=entries, total=len(entries))
