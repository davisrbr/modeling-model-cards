from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import requests


@dataclass(frozen=True)
class OpenAIConfig:
    api_key: str
    model: str
    api_base: str = "https://api.openai.com/v1"
    timeout_s: int = 180
    max_retries: int = 3
    retry_backoff_s: float = 2.0
    use_responses: Optional[bool] = None


def _extract_text_from_response(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "").strip()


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


def text_part(text: str) -> dict[str, Any]:
    return {"text": text}


def _parts_include_non_text(parts: Iterable[dict[str, Any]]) -> bool:
    for part in parts:
        if isinstance(part, dict) and "inline_data" in part:
            return True
    return False


def _extract_text_from_responses(payload: dict[str, Any]) -> str:
    output = payload.get("output") or []
    for item in output:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "message":
            continue
        content = item.get("content") or []
        texts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                texts.append(str(part.get("text") or ""))
        text = "".join(texts).strip()
        if text:
            return text
    return ""


def _parts_to_text(parts: Iterable[dict[str, Any]]) -> str:
    texts = []
    for part in parts:
        if isinstance(part, dict) and "text" in part:
            texts.append(str(part["text"]))
    return "\n\n".join(t for t in texts if t)


def _parts_to_responses_content(parts: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if "text" in part:
            text = str(part["text"])
            if text:
                content.append({"type": "input_text", "text": text})
            continue
        inline = part.get("inline_data")
        if not isinstance(inline, dict):
            continue
        mime_type = str(inline.get("mime_type") or "application/octet-stream")
        data = str(inline.get("data") or "")
        if not data:
            continue
        data_url = f"data:{mime_type};base64,{data}"
        if mime_type.startswith("image/"):
            content.append({"type": "input_image", "image_url": data_url})
            continue
        ext = "bin"
        if mime_type == "application/pdf":
            ext = "pdf"
        elif "/" in mime_type:
            ext = mime_type.split("/", 1)[1]
        content.append({"type": "input_file", "filename": f"attachment.{ext}", "file_data": data_url})
    return content


class OpenAIClient:
    def __init__(self, config: OpenAIConfig) -> None:
        self.config = config
        self._use_responses = self._resolve_use_responses()

    def _resolve_use_responses(self) -> bool:
        if self.config.use_responses is not None:
            return bool(self.config.use_responses)
        model_key = (self.config.model or "").lower()
        return model_key.startswith("gpt-5")

    def _request(self, payload: dict[str, Any], *, endpoint: str) -> dict[str, Any]:
        url = f"{self.config.api_base}/{endpoint}"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        last_err: Optional[Exception] = None
        for attempt in range(self.config.max_retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.config.timeout_s)
                if resp.status_code >= 400:
                    raise requests.HTTPError(
                        f"{resp.status_code} Client Error for url: {url} :: {resp.text}",
                        response=resp,
                    )
                return resp.json()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt >= self.config.max_retries:
                    break
                time.sleep(self.config.retry_backoff_s * (2 ** attempt))
        if last_err:
            raise last_err
        raise RuntimeError("OpenAI request failed without an exception.")

    def generate_json(
        self,
        *,
        parts: Iterable[dict[str, Any]],
        temperature: float = 0.0,
        max_output_tokens: int = 8192,
    ) -> tuple[dict[str, Any], str]:
        parts_list = list(parts)
        content = _parts_to_text(parts_list)
        if self._use_responses:
            responses_content = _parts_to_responses_content(parts_list)
            if not responses_content:
                responses_content = [{"type": "input_text", "text": ""}]
            payload = {
                "model": self.config.model,
                "input": [{"role": "user", "content": responses_content}],
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
                "text": {"format": {"type": "json_object"}},
            }
            raw = self._request(payload, endpoint="responses")
            text = _extract_text_from_responses(raw)
        else:
            if _parts_include_non_text(parts_list):
                raise ValueError(
                    "OpenAI chat/completions mode does not support inline binary parts. "
                    "Use a responses-compatible model (for example, gpt-5.*)."
                )
            payload = {
                "model": self.config.model,
                "messages": [{"role": "user", "content": content}],
                "temperature": temperature,
                "max_tokens": max_output_tokens,
                "response_format": {"type": "json_object"},
            }
            raw = self._request(payload, endpoint="chat/completions")
            text = _extract_text_from_response(raw)
        blob = _extract_json_blob(text)
        if not blob:
            raise ValueError("OpenAI response did not contain JSON text.")
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError:
            parsed = _parse_with_ast(blob)
            if not isinstance(parsed, (dict, list)):
                repaired = _repair_json_blob(blob)
                try:
                    parsed = json.loads(repaired)
                except json.JSONDecodeError:
                    parsed = _parse_with_ast(repaired)
        if not isinstance(parsed, (dict, list)):
            raise OpenAIJsonError("OpenAI response did not contain valid JSON.", raw_text=text, blob=blob)
        return parsed, text

    def generate_text(
        self,
        *,
        parts: Iterable[dict[str, Any]],
        temperature: float = 0.0,
        max_output_tokens: int = 8192,
    ) -> str:
        parts_list = list(parts)
        content = _parts_to_text(parts_list)
        if self._use_responses:
            responses_content = _parts_to_responses_content(parts_list)
            if not responses_content:
                responses_content = [{"type": "input_text", "text": ""}]
            payload = {
                "model": self.config.model,
                "input": [{"role": "user", "content": responses_content}],
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
            raw = self._request(payload, endpoint="responses")
            return _extract_text_from_responses(raw)
        if _parts_include_non_text(parts_list):
            raise ValueError(
                "OpenAI chat/completions mode does not support inline binary parts. "
                "Use a responses-compatible model (for example, gpt-5.*)."
            )
        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }
        raw = self._request(payload, endpoint="chat/completions")
        return _extract_text_from_response(raw)


class OpenAIJsonError(ValueError):
    def __init__(self, message: str, *, raw_text: str, blob: str) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.blob = blob
