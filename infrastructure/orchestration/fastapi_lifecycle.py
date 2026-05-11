import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers import (
    suggestions,
    feedback,
    scope_recommender,
    mt_feedback,
)
from services.model_service import model_service
from services.overview_catalog_service import overview_catalog_service
from services.scope_recommender_service import scope_recommender_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
# Azure SDK HTTP logs are extremely verbose at INFO — keep them at WARNING
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# ── Nightly model refresh ─────────────────────────────────────────────────────

_REFRESH_HOUR = 0   # 00:00 UTC
_CET_OFFSET   = timedelta(hours=1)  # CET = UTC+1 (winter); adjust to +2 in summer if needed
_INTRADAY_INTERVAL_H = 6  # Check for new model every N hours during the day


def _seconds_until_next_midnight_utc() -> float:
    """Return seconds until the next 00:00 UTC."""
    now = datetime.now(timezone.utc)
    next_midnight = (now + timedelta(days=1)).replace(
        hour=_REFRESH_HOUR, minute=0, second=0, microsecond=0
    )
    return (next_midnight - now).total_seconds()


async def _intraday_model_check_loop() -> None:
    """Background task: every _INTRADAY_INTERVAL_H hours, check if a new model
    version landed in Fabric and reload immediately if so (no waiting for midnight)."""
    await asyncio.sleep(_INTRADAY_INTERVAL_H * 3600)  # skip first interval at startup
    while True:
        logger.info(
            "Intraday model check (every %dh) — checking for new Fabric model …",
            _INTRADAY_INTERVAL_H,
        )
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, model_service.refresh)
        except Exception as exc:
            logger.warning("Intraday model check failed: %s", exc)
        await asyncio.sleep(_INTRADAY_INTERVAL_H * 3600)


async def _nightly_model_refresh_loop() -> None:
    """Background task: every day at 00:00 UTC check if a new model is available."""
    while True:
        wait = _seconds_until_next_midnight_utc()
        logger.info(
            "Nightly model refresh scheduled in %.0f s (next run ~00:00 UTC / %s CET).",
            wait,
            (datetime.now(timezone.utc) + timedelta(seconds=wait) + _CET_OFFSET).strftime("%H:%M"),
        )
        await asyncio.sleep(wait)
        logger.info("Running nightly model & reference data refresh …")
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, model_service.refresh)
            await loop.run_in_executor(None, overview_catalog_service.refresh)
            await loop.run_in_executor(None, scope_recommender_service.startup)
        except Exception as exc:
            logger.error("Nightly refresh failed: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up — loading model and reference data …")
    # Run blocking startup in a thread so the event loop stays free.
    # This keeps /healthz responding during the ~90s schema-loading phase
    # and prevents Kubernetes liveness-probe restarts.
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, model_service.startup)
    logger.info("Model startup complete — building overview dropdown catalog …")
    await loop.run_in_executor(None, overview_catalog_service.startup)
    logger.info("Model startup complete — initializing scope recommender …")
    await loop.run_in_executor(None, scope_recommender_service.startup)
    logger.info("Startup complete.")

    refresh_task = asyncio.create_task(_nightly_model_refresh_loop())
    intraday_task = asyncio.create_task(_intraday_model_check_loop())
    try:
        yield
    finally:
        refresh_task.cancel()
        intraday_task.cancel()
        logger.info("Shutting down …")
        model_service.shutdown()


app = FastAPI(
    title="Context-Sensitive Mapping System API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(suggestions.router, prefix="/api")
app.include_router(feedback.router, prefix="/api")
app.include_router(scope_recommender.router, prefix="/api")
app.include_router(mt_feedback.router, prefix="/api")


#########################################################################################################
# Don't remove the /healthz endpoint. It's getting used to check the health of the app in kubernetes pod.
# If you are enabling authention for API, make sure /heathz endpoint as anonymous
##########################################################################################################
@app.get("/healthz")
async def healthcheck():
    return "healthy"
