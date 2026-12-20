from __future__ import annotations

import json
import logging
import queue
import re
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from core.consultation import Cancelled, iter_consultation, run_consultation
from core.errors import PipelineError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/consultation", tags=["consultation"])

DEMO_DIR = Path(__file__).resolve().parents[3] / "demo" / "patients"
HEARTBEAT_S = 15.0


class ConsultationRequest(BaseModel):
    folder: str = Field(
        min_length=20, max_length=20000, description="Free-text patient folder"
    )


@router.post("")
def consultation(req: ConsultationRequest) -> dict:
    """Doctor step -> pharmacy step -> final answer (three to six minutes)."""
    try:
        return run_consultation(req.folder)
    except PipelineError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/stream")
def consultation_stream(req: ConsultationRequest) -> StreamingResponse:
    """The same workflow as NDJSON events (see core.consultation.iter_consultation),
    then {"type": "error", "message"} on failure. {"type": "ping"} lines keep the
    connection alive during long LLM calls.

    The workflow runs in one worker thread so its context (LLM session, token
    usage) holds for the whole case; it stops at the next step if the client
    disconnects.
    """
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()
    cancel = threading.Event()

    def work() -> None:
        try:
            for event in iter_consultation(req.folder, cancel):
                events.put(event)
        except Cancelled:
            pass
        except PipelineError as e:
            events.put({"type": "error", "message": str(e)})
        except Exception:  # noqa: BLE001 - reported to the client
            logger.exception("Consultation failed")
            events.put(
                {
                    "type": "error",
                    "message": "La consultation a échoué (voir le journal du serveur).",
                }
            )
        finally:
            events.put(None)

    threading.Thread(target=work, name="consultation", daemon=True).start()

    def ndjson():
        try:
            while True:
                try:
                    event = events.get(timeout=HEARTBEAT_S)
                except queue.Empty:
                    event = {"type": "ping"}
                if event is None:
                    return
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            cancel.set()

    return StreamingResponse(ndjson(), media_type="application/x-ndjson")


def _field(text: str, label: str) -> str:
    m = re.search(rf"^{label}\s*:\s*(.+)$", text, re.MULTILINE)
    return m.group(1).strip() if m else ""


@router.get("/demo")
def demo_patients() -> list[dict[str, str]]:
    """The fictional demo folders (demo/patients/patient_*.txt) for the UI."""
    out = []
    for path in sorted(DEMO_DIR.glob("patient_*.txt")):
        text = path.read_text(encoding="utf-8")
        out.append(
            {
                "id": path.stem.removeprefix("patient_"),
                "who": _field(text, "Identité").split(". Poids")[0],
                "reason": _field(text, "Motif de consultation").rstrip("."),
                "text": text,
            }
        )
    return out
