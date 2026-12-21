"""FastAPI application entry point.

    uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging

from fastapi import FastAPI

from app import __version__
from app.api.agent import router as agent_router
from app.api.intel import router as intel_router
from app.api.routes import router as index_router

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)


def create_app() -> FastAPI:
    app = FastAPI(
        title="FlytBase Drone Security Analyst",
        version=__version__,
        description=(
            "Evidence-grounded drone video analyst over recorded AirLock+ video and telemetry. "
            "Alerts come from a deterministic rule engine; the agent only reads stored records."
        ),
    )
    app.include_router(index_router)
    app.include_router(intel_router)
    app.include_router(agent_router)
    return app


app = create_app()
