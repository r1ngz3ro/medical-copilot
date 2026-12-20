"""Ask the chat model for a JSON object and clean up what comes back.

Shared by the doctor, pharmacist and synthesis steps: none of them should
need to know about code fences, cut-off replies or escaped apostrophes.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from core.config import settings
from core.errors import PipelineError
from core.llm import chat_extra_kwargs, get_chat_client, record_usage

logger = logging.getLogger(__name__)

JSON_TRIES = 2  # a cut or malformed reply is asked again once

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse the JSON object in an LLM reply (tolerates code fences and prose)."""
    cleaned = _FENCE_RE.sub("", (text or "").strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise PipelineError(f"Réponse du modèle sans objet JSON : {text[:200]!r}")
    body = cleaned[start : end + 1]
    try:
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            # Some models escape apostrophes ("l\\'adulte"), which JSON forbids.
            data = json.loads(body.replace("\\'", "'"))
    except json.JSONDecodeError as e:
        raise PipelineError(
            f"Réponse du modèle en JSON invalide ({e}) : {text[:200]!r}"
        ) from e
    if not isinstance(data, dict):
        raise PipelineError("Le JSON renvoyé par le modèle n'est pas un objet")
    return data


def llm_json(
    system: str, user: str, temperature: float, step: str = "llm"
) -> dict[str, Any]:
    """One chat call whose reply must be a JSON object; `step` labels the token usage."""
    for attempt in range(JSON_TRIES):
        resp = get_chat_client().chat.completions.create(
            model=settings.chat_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            **chat_extra_kwargs(settings),
        )
        record_usage(step, resp)
        try:
            return parse_json_object(resp.choices[0].message.content or "")
        except PipelineError as e:
            if attempt + 1 == JSON_TRIES:
                raise
            logger.warning("%s: unusable JSON reply, asking again (%s)", step, e)
    raise AssertionError("unreachable")


def as_list(value: Any) -> list[str]:
    """Coerce a model-provided field into a list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if v not in (None, "")]
    return [str(value)]
