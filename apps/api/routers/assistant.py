from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from core.config import settings
from core.assistant.chat import corpus_stats, stream_chat

router = APIRouter(prefix="/assistant", tags=["assistant"])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)

    @field_validator("messages")
    @classmethod
    def last_is_user(cls, v: list[ChatMessage]) -> list[ChatMessage]:
        if v[-1].role != "user":
            raise ValueError("le dernier message doit venir de l'utilisateur")
        return v


@router.get("/info")
def info() -> dict:
    try:
        stats = corpus_stats()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {
        "model": f"{settings.model_provider}:{settings.chat_model}",
        **stats,
    }


@router.post("/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    """Stream the answer as NDJSON events (see core.assistant.chat)."""
    messages = [m.model_dump() for m in req.messages]

    def ndjson():
        for event in stream_chat(messages):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(ndjson(), media_type="application/x-ndjson")
