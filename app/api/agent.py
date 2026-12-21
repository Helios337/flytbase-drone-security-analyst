"""Conversational analyst endpoint.

The agent is a read-only interface to stored evidence. It cannot create or
resolve alerts.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agent.orchestrator import answer_question
from app.api.deps import get_session
from app.config import Settings, get_settings

router = APIRouter(prefix="/api/agent", tags=["agent"])


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=40)
    scope: Literal["video", "patrol"] | None = None


@router.post("/chat")
def chat(
    request: ChatRequest,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    try:
        answer = answer_question(
            session,
            settings,
            request.message,
            history=[turn.model_dump() for turn in request.history],
            scope=request.scope,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return answer.as_dict()
