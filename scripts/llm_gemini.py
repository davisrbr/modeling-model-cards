from __future__ import annotations

import ast
import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import requests


@dataclass(frozen=True)
class GeminiConfig:
    api_key: str
    model: str
    api_base: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_s: int = 180
    max_retries: int = 3
    retry_backoff_s: float = 2.0


def _extract_text_from_response(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        return ""
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    texts = [p.get("text", "") for p in parts if isinstance(p, dict)]
    return "".join(texts).strip()


def _extract_json_blob(text: str) -> str:
    if not text:
        return text
    start = None
    end = None
    for i, ch in enumerate(text):
        if ch in "[{":
            start = i
            break
    for i in range(len(text) - 1, -1, -1):
        if text[i] in "]}":
            end = i + 1
            break
    if start is None or end is None or end <= start:
        return text
    return text[start:end].strip()


def _parse_with_ast(blob: str) -> Optional[Any]:
    normalized = re.sub(r"\bnull\b", "None", blob, flags=re.IGNORECASE)
    normalized = re.sub(r"\btrue\b", "True", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\bfalse\b", "False", normalized, flags=re.IGNORECASE)
    try:
        parsed = ast.literal_eval(normalized)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(parsed, (dict, list)):
        return parsed
    return None


def _repair_json_blob(blob: str) -> str:
    text = blob.strip()
    text = re.sub(r"\bNone\b", "null", text)
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r",\s*([}\]])", r"\1", text)
    text = re.sub(r"}\s*{", "},{", text)
    text = re.sub(r"([}\]])\s*([\[{\"])", r"\1, \2", text)
    text = re.sub(
        r'(?i)(\"[^\"\\\\]*(?:\\\\.[^\"\\\\]*)*\"|-?\d+(?:\.\d+)?|true|false|null)\s*(\"[^\"\\\\]*\"\s*:)',
        r"\1, \2",
        text,
    )
    return text


def _write_json_debug(*, raw_text: str, blob: str) -> None:
    debug_dir = os.getenv("GEMINI_JSON_DEBUG_DIR", "").strip()
    if not debug_dir:
        return
    path = Path(debug_dir)
    path.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]
    out = path / f"gemini_json_error_{int(time.time())}_{digest}.txt"
    out.write_text(f"RAW_TEXT\n{raw_text}\n\nBLOB\n{blob}\n")


class GeminiClient:
    def __init__(self, config: GeminiConfig) -> None:
        self.config = config

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.config.api_base}/models/{self.config.model}:generateContent"
        params = {"key": self.config.api_key}
        last_err: Optional[Exception] = None
        for attempt in range(self.config.max_retries + 1):
            try:
                resp = requests.post(url, params=params, json=payload, timeout=self.config.timeout_s)
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt >= self.config.max_retries:
                    break
                time.sleep(self.config.retry_backoff_s * (2 ** attempt))
        if last_err:
            raise last_err
        raise RuntimeError("Gemini request failed without an exception.")

    def generate_json(
        self,
        *,
        parts: Iterable[dict[str, Any]],
        response_mime_type: str = "application/json",
        temperature: float = 0.0,
        max_output_tokens: int = 8192,
    ) -> tuple[dict[str, Any], str]:
        payload = {
            "contents": [{"role": "user", "parts": list(parts)}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": response_mime_type,
            },
        }
        raw = self._request(payload)
        text = _extract_text_from_response(raw)
        blob = _extract_json_blob(text)
        if not blob:
            raise ValueError("Gemini response did not contain JSON text.")
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError as exc:
            parsed = None
            try:
                import yaml  # type: ignore
            except Exception:  # noqa: BLE001
                yaml = None
            if yaml is not None:
                try:
                    parsed = yaml.safe_load(blob)
                except Exception:  # noqa: BLE001
                    parsed = None
            if not isinstance(parsed, (dict, list)):
                parsed = _parse_with_ast(blob)
            if not isinstance(parsed, (dict, list)):
                repaired = _repair_json_blob(blob)
                try:
                    parsed = json.loads(repaired)
                except json.JSONDecodeError:
                    parsed = None
                if not isinstance(parsed, (dict, list)) and yaml is not None:
                    try:
                        parsed = yaml.safe_load(repaired)
                    except Exception:  # noqa: BLE001
                        parsed = None
            if not isinstance(parsed, (dict, list)):
                _write_json_debug(raw_text=text, blob=blob)
                raise GeminiJsonError(str(exc), raw_text=text, blob=blob) from exc
        return parsed, text

    def generate_text(
        self,
        *,
        parts: Iterable[dict[str, Any]],
        temperature: float = 0.0,
        max_output_tokens: int = 8192,
    ) -> str:
        payload = {
            "contents": [{"role": "user", "parts": list(parts)}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }
        raw = self._request(payload)
        return _extract_text_from_response(raw)


def inline_data_part(data: bytes, mime_type: str) -> dict[str, Any]:
    return {
        "inline_data": {
            "mime_type": mime_type,
            "data": base64.b64encode(data).decode("ascii"),
        }
    }


def text_part(text: str) -> dict[str, Any]:
    return {"text": text}


class GeminiJsonError(ValueError):
    def __init__(self, message: str, *, raw_text: str, blob: str) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.blob = blob
