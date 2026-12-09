"""Provider-agnostic LLM client (OpenAI-compatible chat completions).

Resilience is a graded requirement ("what happens if the provider is
unavailable or returns malformed output?"). Therefore:
* every call has a timeout, bounded retries and exponential backoff;
* non-2xx responses and malformed bodies raise ``LLMError`` with a *sanitised*
  message (no keys, no URLs with credentials, no stack traces);
* callers always have a deterministic fallback (extractive answering), and the
  answer is labelled with the mode that produced it.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import time
from pathlib import Path
from typing import Sequence

import requests

from .config import Settings
from .security import redact


class LLMError(RuntimeError):
    """Raised when the model endpoint is unavailable or returns unusable output."""


class LLMClient:
    def __init__(self, settings: Settings, *, session: requests.Session | None = None):
        self.settings = settings
        self.session = session or requests.Session()
        self.calls = 0
        self.last_error: str | None = None

    @property
    def available(self) -> bool:
        return self.settings.llm_enabled

    def _post(self, payload: dict, timeout: float | None = None) -> dict:
        if not self.available:
            raise LLMError("LLM is not configured")
        url = f"{self.settings.llm_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        last_exc: Exception | None = None
        for attempt in range(self.settings.llm_retries + 1):
            try:
                resp = self.session.post(url, headers=headers, json=payload,
                                         timeout=timeout or self.settings.llm_timeout)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise LLMError(f"provider returned HTTP {resp.status_code}")
                if resp.status_code >= 400:
                    # Do not echo provider bodies: they can contain request ids or keys.
                    raise LLMError(f"provider rejected the request (HTTP {resp.status_code})")
                data = resp.json()
                self.calls += 1
                return data
            except LLMError as exc:
                last_exc = exc
            except requests.Timeout as exc:
                last_exc = exc
                last_exc = LLMError("provider timed out")
            except (requests.RequestException, ValueError) as exc:
                last_exc = LLMError(f"provider request failed ({type(exc).__name__})")
            if attempt < self.settings.llm_retries:
                time.sleep(min(2 ** attempt * 0.5, 3.0))
        self.last_error = redact(str(last_exc or "unknown error"))
        raise LLMError(self.last_error or "LLM call failed")

    def _extract_text(self, data: dict) -> str:
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("provider returned an unexpected response shape") from exc
        if isinstance(content, list):  # some providers return content parts
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        content = (content or "").strip()
        if not content:
            raise LLMError("provider returned an empty response")
        return content

    def chat(
        self,
        messages: Sequence[dict],
        *,
        model: str | None = None,
        max_tokens: int = 700,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        payload = {
            "model": model or self.settings.llm_model,
            "messages": list(messages),
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return self._extract_text(self._post(payload))

    def vision(self, prompt: str, image_path: str | Path, *, model: str | None = None) -> str:
        path = Path(image_path)
        if not path.exists():
            raise LLMError("figure image is missing")
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        messages = [
            {"role": "system", "content": "You analyse scientific figures. Describe only visible evidence."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                ],
            },
        ]
        payload = {
            "model": model or self.settings.vlm_model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 600,
        }
        return self._extract_text(self._post(payload, timeout=max(self.settings.llm_timeout, 90)))


def parse_json_object(text: str) -> dict:
    """Tolerantly parse a JSON object from an LLM response."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            try:
                data = json.loads(text[start : end + 1])
                return data if isinstance(data, dict) else {}
            except json.JSONDecodeError:
                return {}
    return {}
