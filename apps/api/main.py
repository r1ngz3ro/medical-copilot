from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles

from core.config import settings
from apps.api.routers.health import router as health_router
from apps.api.routers.assistant import router as assistant_router
from apps.api.routers.consultation import router as consultation_router
from core.llm import new_llm_session
from core.logging_config import get_logger

logger = get_logger("api.middleware")
WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def configure_uvicorn_logging() -> None:
    """
    Route uvicorn's loggers through our JSON formatter so all logs
    use the same format (JSON to stdout when LOG_FORMAT=json).
    """
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(name)
        # Remove uvicorn's default stderr handlers
        uv_logger.handlers.clear()
        # Re-attach using our formatter (stdout + JSON on GCP)
        get_logger(name)
        uv_logger.propagate = False


# Configure at import time so it takes effect before the server starts
configure_uvicorn_logging()


def create_app() -> FastAPI:
    app = FastAPI(title=settings.app_name, version=settings.app_version)

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        request_id = str(uuid.uuid4())[:8]
        request.state.request_id = request_id
        new_llm_session()  # one LLM session per API request
        start = time.perf_counter()

        response = await call_next(request)

        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            f"{request.method} {request.url.path} → {response.status_code}",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        return response

    app.include_router(health_router)
    app.include_router(consultation_router)
    app.include_router(assistant_router)

    # Assistant web UI at "/". Mounted last so API routes take precedence.
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

    return app


app = create_app()
