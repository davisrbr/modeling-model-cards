#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import time
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd
import requests
import yaml
from tqdm import tqdm
from pypdf import PdfReader, PdfWriter
from bs4 import BeautifulSoup

try:
    from scripts.llm_gemini import GeminiClient, GeminiConfig, GeminiJsonError, inline_data_part, text_part
    from scripts.llm_openai import OpenAIClient, OpenAIConfig, OpenAIJsonError
    from scripts.llm_prompts import build_parse_prompt
except ModuleNotFoundError:  # pragma: no cover
    from llm_gemini import GeminiClient, GeminiConfig, GeminiJsonError, inline_data_part, text_part
    from llm_openai import OpenAIClient, OpenAIConfig, OpenAIJsonError
    from llm_prompts import build_parse_prompt


USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)

TABLE_RETRY_MIN_NUMERIC_TOKENS = 40
TABLE_RETRY_MIN_RECORD_RATIO = 0.5
TABLE_RETRY_IMAGE_DPI = 300
TABLE_RETRY_IMAGE_MIN_NUMERIC_TOKENS = 80
TABLE_RETRY_IMAGE_SLICE_COUNT = 2
TABLE_RETRY_IMAGE_SLICE_OVERLAP = 48
INLINE_RETRY_MIN_NUMERIC_TOKENS = 6
LLM_PARSE_CACHE_VERSION = "v2"


def _clean_whitespace(value: Any) -> str:
    # Avoid turning pandas NaNs into the literal string "nan".
    try:
        if pd.isna(value):
            return ""
    except Exception:  # noqa: BLE001
        pass
    s = str(value)
    # Normalize common PDF unicode punctuation into ASCII to improve matching (e.g., “GPT‑4o”).
    s = (
        s.replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2012", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )
    return re.sub(r"\s+", " ", s).strip()


def _count_numeric_tokens(text: str) -> int:
    return len(re.findall(r"\d+(?:\.\d+)?", text))


def _pdf_page_texts(path: Path, *, start_page: int, end_page: int) -> Dict[int, str]:
    import pdfplumber

    texts: Dict[int, str] = {}
    with pdfplumber.open(str(path)) as pdf:
        for page_num in range(start_page, end_page + 1):
            try:
                text = pdf.pages[page_num - 1].extract_text() or ""
            except Exception:  # noqa: BLE001
                text = ""
            texts[page_num] = text
    return texts


def _render_pdf_page_png(path: Path, *, page_num: int) -> bytes:
    import pdfplumber

    with pdfplumber.open(str(path)) as pdf:
        page = pdf.pages[page_num - 1]
        image = page.to_image(resolution=TABLE_RETRY_IMAGE_DPI).original
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _render_pdf_page_png_slices(path: Path, *, page_num: int) -> List[bytes]:
    import pdfplumber

    with pdfplumber.open(str(path)) as pdf:
        page = pdf.pages[page_num - 1]
        image = page.to_image(resolution=TABLE_RETRY_IMAGE_DPI).original
    width, height = image.size
    slice_height = max(1, height // TABLE_RETRY_IMAGE_SLICE_COUNT)
    pngs: List[bytes] = []
    for idx in range(TABLE_RETRY_IMAGE_SLICE_COUNT):
        top = max(0, idx * slice_height - TABLE_RETRY_IMAGE_SLICE_OVERLAP)
        bottom = height if idx == TABLE_RETRY_IMAGE_SLICE_COUNT - 1 else min(
            height, (idx + 1) * slice_height + TABLE_RETRY_IMAGE_SLICE_OVERLAP
        )
        crop = image.crop((0, top, width, bottom))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        pngs.append(buf.getvalue())
    return pngs


def _strip_footnote_markers(text: str) -> str:
    # Common PDF-style footnote markers appear as trailing digits without whitespace.
    #
    # Examples:
    # - "MATH5" -> "MATH"
    # - "1.0 Ultra4" -> "1.0 Ultra"
    # - "GPT-43" -> "GPT-4"  (model version + footnote marker)
    #
    # Avoid modifying purely-numeric cells (e.g., years, counts).
    s = _clean_whitespace(text)
    if not s or re.fullmatch(r"[\d\.,/]+", s):
        return s

    # Preserve sample-size annotations (e.g., "Amharic (n=77)") and similar "n=NN" suffixes.
    if re.search(r"\(\s*n\s*=\s*\d+\s*\)\s*$", s, flags=re.IGNORECASE) or re.search(
        r"\bn\s*=\s*\d+\s*$", s, flags=re.IGNORECASE
    ):
        return s

    # Strip common non-digit footnote markers.
    s = re.sub(r"[†‡*]+$", "", s).strip()

    # Strip a single trailing digit when it is appended directly to a word token (e.g., "Over-refuse5"),
    # but avoid stripping legitimate version suffixes used in model/dataset names (e.g., "DeepSeek-V2", "Qwen2").
    #
    # Also avoid stripping digits that are part of a short all-caps token at the end of the string
    # (e.g., "ARC AI2").
    if re.search(r"(?<=[A-Za-z])\d$", s):
        last_tok = s.split(" ")[-1] if " " in s else s
        if re.fullmatch(r"[A-Za-z]+\d", last_tok):
            prefix = last_tok[:-1]
            if prefix.isupper() and len(prefix) <= 3:
                return s
        # Preserve common "V2"/"V3" style version tokens (with or without a preceding hyphen/space).
        if re.search(r"(?:-|\s)[Vv]\d$", s):
            pass
        # Preserve single-token mixed-case names like "Qwen2". For all-caps acronyms, only strip the digit
        # when the acronym is long enough to plausibly be a footnote marker (e.g., "MMLU5"), but keep short
        # acronyms where the digit is part of the name (e.g., "AI2").
        elif re.fullmatch(r"[A-Za-z]+\d", s):
            prefix = s[:-1]
            if prefix.isupper() and len(prefix) >= 4:
                s = prefix
        else:
            s = re.sub(r"(?<=[A-Za-z])\d$", "", s).strip()

    # Strip a trailing digit from GPT-style model labels when a PDF footnote digit gets appended (e.g., "GPT-43" -> "GPT-4").
    s = re.sub(r"\bGPT-(\d)(\d)\b", r"GPT-\1", s)

    return s


@dataclass(frozen=True)
class ModelSpec:
    name: str
    column_allowlist_regexes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    provider: str
    released: str
    url: str
    format: str  # pdf|html|csv|tex
    fetch_via: Optional[str] = None
    models: Tuple[ModelSpec, ...] = ()


@dataclass(frozen=True)
class LlmRuntime:
    client: Any
    provider: str
    model: str
    method_prefix: str


@dataclass(frozen=True)
class LlmParseResult:
    records: List[Dict[str, Any]]
    cache_path: Path
    cache_fingerprint: str
    salvaged: bool
    parse_attempts: int
    parse_errors: int
    used_legacy_cache: bool


class SourceSkipped(RuntimeError):
    pass


def _load_sources(path: Path, key: str) -> List[SourceSpec]:
    raw = yaml.safe_load(path.read_text())
    out: List[SourceSpec] = []
    for item in raw.get(key, []):
        models = tuple(
            ModelSpec(
                name=m["name"],
                column_allowlist_regexes=tuple(m.get("column_allowlist_regexes", []) or ()),
            )
            for m in (item.get("models") or [])
        )
        out.append(
            SourceSpec(
                source_id=item["id"],
                provider=item["provider"],
                released=item["released"],
                url=item["url"],
                format=item["format"],
                fetch_via=item.get("fetch_via"),
                models=models,
            )
        )
    return out


def _http_get(url: str, *, timeout_s: int = 60) -> requests.Response:
    resp = requests.get(url, timeout=timeout_s, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    return resp


def _jina_url(url: str) -> str:
    # r.jina.ai accepts URLs like: https://r.jina.ai/http://example.com/path
    stripped = url.split("://", 1)[1] if "://" in url else url
    return f"https://r.jina.ai/http://{stripped}"


def _download_to(url: str, dest: Path, *, force: bool = False) -> Path:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, stream=True, timeout=120, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    with dest.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    return dest


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    return slug or "unknown"


def _hash_llm_parts(parts: List[Dict[str, Any]]) -> str:
    h = hashlib.sha1()
    for part in parts:
        if not isinstance(part, dict):
            h.update(str(part).encode("utf-8", errors="ignore"))
            continue
        if "text" in part:
            h.update(b"text:")
            h.update(str(part.get("text") or "").encode("utf-8", errors="ignore"))
            continue
        inline = part.get("inline_data")
        if isinstance(inline, dict):
            h.update(b"inline:")
            h.update(str(inline.get("mime_type") or "").encode("utf-8", errors="ignore"))
            data = str(inline.get("data") or "")
            h.update(hashlib.sha1(data.encode("utf-8", errors="ignore")).digest())
            continue
        h.update(json.dumps(part, sort_keys=True, ensure_ascii=True).encode("utf-8", errors="ignore"))
    return h.hexdigest()


def _llm_cache_fingerprint(*, cache_path: Path, llm_provider: str, llm_model: str, parts: List[Dict[str, Any]]) -> str:
    payload = {
        "version": LLM_PARSE_CACHE_VERSION,
        "provider": llm_provider,
        "model": llm_model,
        "logical_cache_path": cache_path.as_posix(),
        "parts_sha1": _hash_llm_parts(parts),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8", errors="ignore")
    return hashlib.sha1(raw).hexdigest()[:16]


def _llm_cache_path(cache_path: Path, *, fingerprint: str) -> Path:
    return cache_path.with_name(f"{cache_path.stem}__{fingerprint}{cache_path.suffix}")


def _load_llm_client(*, model: str) -> LlmRuntime:
    model_key = (model or "").strip().lower()
    if model_key.startswith(("gpt", "o")):
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY environment variable for OpenAI LLM parsing.")
        client = OpenAIClient(OpenAIConfig(api_key=api_key, model=model))
        return LlmRuntime(
            client=client,
            provider="openai",
            model=model,
            method_prefix=f"llm_openai_{_slugify(model)}",
        )

    api_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable for Gemini LLM parsing.")
    client = GeminiClient(GeminiConfig(api_key=api_key, model=model))
    return LlmRuntime(
        client=client,
        provider="gemini",
        model=model,
        method_prefix=f"llm_gemini_{_slugify(model)}",
    )


def _write_llm_cache(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2))


def _write_llm_raw(path: Path, *, raw_text: str, blob: Optional[str], error: Exception) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = path.with_suffix(".raw.txt")
    raw_path.write_text(raw_text)
    if blob:
        blob_path = path.with_suffix(".raw.json")
        blob_path.write_text(blob)
    error_path = path.with_suffix(".error.txt")
    error_path.write_text(str(error))


def _salvage_llm_records(blob: str) -> Optional[List[Dict[str, Any]]]:
    if not blob:
        return None
    try:
        idx = blob.find('"records"')
        if idx == -1:
            return None
        list_start = blob.find("[", idx)
        if list_start == -1:
            return None
        last_obj_end = blob.rfind("}")
        if last_obj_end <= list_start:
            return None
        content = blob[list_start + 1 : last_obj_end + 1].rstrip()
        if content.endswith(","):
            content = content[:-1].rstrip()
        candidate = blob[: list_start + 1] + content + "]}"
        parsed = json.loads(candidate)
        records = parsed.get("records")
        if isinstance(records, list):
            return records
    except Exception:  # noqa: BLE001
        return None
    return None


def _read_llm_cache(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None


def _write_pdf_chunk(reader: PdfReader, *, start_page: int, end_page: int, outdir: Path, stem: str) -> Path:
    writer = PdfWriter()
    for i in range(start_page - 1, end_page):
        writer.add_page(reader.pages[i])
    outdir.mkdir(parents=True, exist_ok=True)
    chunk_path = outdir / f"{stem}_p{start_page:04d}-{end_page:04d}.pdf"
    with chunk_path.open("wb") as f:
        writer.write(f)
    return chunk_path


def _llm_parse_records(
    *,
    client: Any,
    llm_provider: str,
    llm_model: str,
    parts: List[Dict[str, Any]],
    cache_path: Path,
    force: bool,
    offline: bool,
    max_output_tokens: int,
    parse_retries: int,
) -> LlmParseResult:
    cache_fingerprint = _llm_cache_fingerprint(
        cache_path=cache_path, llm_provider=llm_provider, llm_model=llm_model, parts=parts
    )
    hashed_cache_path = _llm_cache_path(cache_path, fingerprint=cache_fingerprint)
    used_legacy_cache = False
    if not force:
        cached = _read_llm_cache(hashed_cache_path)
        if cached is None:
            cached = _read_llm_cache(cache_path)
            used_legacy_cache = cached is not None
        if cached and isinstance(cached.get("records"), list):
            return LlmParseResult(
                records=cached["records"],
                cache_path=hashed_cache_path if not used_legacy_cache else cache_path,
                cache_fingerprint=cache_fingerprint,
                salvaged=bool(cached.get("salvaged", False)),
                parse_attempts=int(cached.get("parse_attempts") or 0),
                parse_errors=int(cached.get("parse_errors") or 0),
                used_legacy_cache=used_legacy_cache,
            )
    if offline:
        raise RuntimeError(f"Offline mode enabled and missing LLM cache at {hashed_cache_path}.")

    last_err: Optional[Exception] = None
    total_attempts = max(1, parse_retries + 1)
    parse_errors = 0
    for attempt in range(total_attempts):
        try:
            parsed, raw_text = client.generate_json(parts=parts, max_output_tokens=max_output_tokens)
            records = parsed.get("records") or []
            if not isinstance(records, list):
                raise ValueError("LLM response missing records list.")
            _write_llm_cache(
                hashed_cache_path,
                {
                    "records": records,
                    "raw_text": raw_text,
                    "llm_provider": llm_provider,
                    "llm_model": llm_model,
                    "parse_cache_version": LLM_PARSE_CACHE_VERSION,
                    "parse_attempts": attempt + 1,
                    "parse_errors": parse_errors,
                    "salvaged": False,
                },
            )
            return LlmParseResult(
                records=records,
                cache_path=hashed_cache_path,
                cache_fingerprint=cache_fingerprint,
                salvaged=False,
                parse_attempts=attempt + 1,
                parse_errors=parse_errors,
                used_legacy_cache=False,
            )
        except (GeminiJsonError, OpenAIJsonError) as exc:
            last_err = exc
            parse_errors += 1
            salvaged = _salvage_llm_records(exc.blob)
            if salvaged is not None:
                _write_llm_cache(
                    hashed_cache_path,
                    {
                        "records": salvaged,
                        "raw_text": exc.raw_text,
                        "salvaged": True,
                        "llm_provider": llm_provider,
                        "llm_model": llm_model,
                        "parse_cache_version": LLM_PARSE_CACHE_VERSION,
                        "parse_attempts": attempt + 1,
                        "parse_errors": parse_errors,
                    },
                )
                return LlmParseResult(
                    records=salvaged,
                    cache_path=hashed_cache_path,
                    cache_fingerprint=cache_fingerprint,
                    salvaged=True,
                    parse_attempts=attempt + 1,
                    parse_errors=parse_errors,
                    used_legacy_cache=False,
                )
            _write_llm_raw(hashed_cache_path, raw_text=exc.raw_text, blob=exc.blob, error=exc)
            if attempt + 1 >= total_attempts:
                break
            print(
                f"[WARN] LLM JSON parse failed for {hashed_cache_path} (attempt {attempt + 1}/{total_attempts}): {exc}"
            )
            time.sleep(2 ** attempt)
        except ValueError as exc:
            last_err = exc
            parse_errors += 1
            if attempt + 1 >= total_attempts:
                break
            print(
                f"[WARN] LLM JSON parse failed for {hashed_cache_path} (attempt {attempt + 1}/{total_attempts}): {exc}"
            )
            time.sleep(2 ** attempt)
    if last_err:
        raise last_err
    raise RuntimeError("LLM parsing failed without an exception.")


def _coerce_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:  # noqa: BLE001
        return None


def _coerce_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(float(value))
    except Exception:  # noqa: BLE001
        return None


def _records_from_llm(
    *,
    llm_records: List[Dict[str, Any]],
    source: SourceSpec,
    extraction_method: str,
    llm_provider: str,
    llm_model: str,
    parse_result: Optional[LlmParseResult] = None,
    chunk_id: Optional[str] = None,
    page_offset: Optional[int] = None,
    page_count: Optional[int] = None,
    default_page: Optional[int] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for rec in llm_records:
        model_reported = _clean_whitespace(rec.get("model_reported"))
        model_canonical, _ = _match_model(model_reported, source)
        model_canonical = model_canonical or model_reported

        benchmark = _clean_whitespace(rec.get("benchmark"))
        row_label = _clean_whitespace(rec.get("row_label"))
        value_raw = _clean_whitespace(rec.get("value_raw")) if "value_raw" in rec else ""
        value = _coerce_float(rec.get("value"))
        unit = _clean_whitespace(rec.get("unit")) or None
        metric = _clean_whitespace(rec.get("metric")) or None
        elicitation_type = _clean_whitespace(rec.get("elicitation_type")) or None
        elicitation_shots = _coerce_int(rec.get("elicitation_shots"))
        notes = None
        if "notes" in rec:
            notes = _clean_whitespace(rec.get("notes")) or None

        page = _coerce_int(rec.get("page"))
        if not page and default_page:
            page = default_page
        if page_offset and page:
            if page_count and page > page_count:
                page = page
            else:
                page = page + page_offset - 1
        table_ref = _clean_whitespace(rec.get("table_ref")) or None
        evidence_snippet = _clean_whitespace(rec.get("evidence_snippet")) or None

        if value is None and value_raw:
            parsed_value, parsed_unit = _parse_numeric(value_raw)
            value = parsed_value
            unit = unit or parsed_unit
            unit = _infer_unit_from_context(
                benchmark=benchmark or None,
                row_label=row_label or None,
                value=value,
                unit=unit or None,
            )

        rows.append(
            {
                "source_kind": "announcement",
                "source_id": source.source_id,
                "provider": source.provider,
                "source_released": source.released,
                "source_url": source.url,
                "extraction_method": extraction_method,
                "page": page,
                "table_index": None,
                "table_flavor": None,
                "row_index": None,
                "column_header": model_reported or None,
                "model_reported": model_reported or None,
                "model_canonical": model_canonical or None,
                "benchmark": benchmark or None,
                "row_label": row_label or None,
                "value_raw": value_raw or None,
                "value": value,
                "unit": unit or None,
                "llm_metric": metric,
                "llm_elicitation_type": elicitation_type,
                "llm_elicitation_shots": elicitation_shots,
                "llm_table_ref": table_ref,
                "llm_notes": notes,
                "llm_chunk_id": chunk_id,
                "llm_evidence_snippet": evidence_snippet,
                "llm_provider": llm_provider,
                "llm_model": llm_model,
                "llm_parse_cache_fingerprint": parse_result.cache_fingerprint if parse_result else None,
                "llm_parse_cache_path": parse_result.cache_path.as_posix() if parse_result else None,
                "llm_parse_salvaged": bool(parse_result.salvaged) if parse_result else False,
                "llm_parse_attempts": int(parse_result.parse_attempts) if parse_result else None,
                "llm_parse_errors": int(parse_result.parse_errors) if parse_result else None,
                "llm_parse_used_legacy_cache": bool(parse_result.used_legacy_cache) if parse_result else False,
                "llm_parse_cache_version": LLM_PARSE_CACHE_VERSION,
            }
        )
    return rows


def _extract_from_pdf_llm(
    pdf_path: Path,
    source: SourceSpec,
    *,
    client: Any,
    llm_provider: str,
    llm_model: str,
    llm_method_prefix: str,
    cache_dir: Path,
    max_pages_per_call: int,
    max_output_tokens: int,
    force_llm: bool,
    offline: bool,
    parse_retries: int,
) -> List[Dict[str, Any]]:
    prompt = build_parse_prompt(source_id=source.source_id, provider=source.provider, released=source.released)
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    work_items: List[Tuple[int, int]] = []
    for start in range(1, total_pages + 1, max_pages_per_call):
        end = min(total_pages, start + max_pages_per_call - 1)
        work_items.append((start, end))

    all_rows: List[Dict[str, Any]] = []
    chunk_outdir = cache_dir / "chunks" / source.source_id
    stem = pdf_path.stem

    while work_items:
        start_page, end_page = work_items.pop(0)
        chunk_id = f"pages_{start_page:04d}-{end_page:04d}"
        cache_path = cache_dir / source.source_id / f"{chunk_id}.json"
        chunk_path = _write_pdf_chunk(
            reader, start_page=start_page, end_page=end_page, outdir=chunk_outdir, stem=stem
        )
        parts = [text_part(prompt), inline_data_part(chunk_path.read_bytes(), "application/pdf")]
        try:
            parse_result = _llm_parse_records(
                client=client,
                llm_provider=llm_provider,
                llm_model=llm_model,
                parts=parts,
                cache_path=cache_path,
                force=force_llm,
                offline=offline,
                max_output_tokens=max_output_tokens,
                parse_retries=parse_retries,
            )
            llm_records = parse_result.records
        except ValueError as exc:
            if end_page > start_page:
                mid = (start_page + end_page) // 2
                print(
                    f"[WARN] LLM parse failed for {chunk_id}; auto-splitting into "
                    f"{start_page}-{mid} and {mid + 1}-{end_page}: {exc}"
                )
                work_items.insert(0, (mid + 1, end_page))
                work_items.insert(0, (start_page, mid))
                continue
            raise

        page_counts: Dict[int, int] = {}
        page_span = end_page - start_page + 1
        for rec in llm_records:
            page = _coerce_int(rec.get("page"))
            if not page:
                continue
            if page <= page_span:
                page = page + start_page - 1
            page_counts[page] = page_counts.get(page, 0) + 1

        all_rows.extend(
            _records_from_llm(
                llm_records=llm_records,
                source=source,
                extraction_method=f"{llm_method_prefix}_pdf",
                llm_provider=llm_provider,
                llm_model=llm_model,
                parse_result=parse_result,
                chunk_id=chunk_id,
                page_offset=start_page,
                page_count=end_page - start_page + 1,
            )
        )

        if start_page < end_page:
            page_texts = _pdf_page_texts(pdf_path, start_page=start_page, end_page=end_page)
            table_retry_pages: List[int] = []
            page_numeric_tokens: Dict[int, int] = {}
            for page_num, text in page_texts.items():
                if not re.search(r"\btable\b", text, flags=re.IGNORECASE):
                    continue
                numeric_tokens = _count_numeric_tokens(text)
                page_numeric_tokens[page_num] = numeric_tokens
                if numeric_tokens < TABLE_RETRY_MIN_NUMERIC_TOKENS:
                    continue
                record_count = page_counts.get(page_num, 0)
                if record_count < numeric_tokens * TABLE_RETRY_MIN_RECORD_RATIO:
                    table_retry_pages.append(page_num)

            if table_retry_pages:
                table_prompt = build_parse_prompt(
                    source_id=source.source_id,
                    provider=source.provider,
                    released=source.released,
                    table_focus=True,
                )
                for page_num in table_retry_pages:
                    retry_chunk_id = f"page_{page_num:04d}_table_retry"
                    retry_cache_path = cache_dir / source.source_id / f"{retry_chunk_id}.json"
                    retry_chunk_path = _write_pdf_chunk(
                        reader, start_page=page_num, end_page=page_num, outdir=chunk_outdir, stem=stem
                    )
                    retry_parts = [
                        text_part(table_prompt),
                        inline_data_part(retry_chunk_path.read_bytes(), "application/pdf"),
                    ]
                    retry_parse_result = _llm_parse_records(
                        client=client,
                        llm_provider=llm_provider,
                        llm_model=llm_model,
                        parts=retry_parts,
                        cache_path=retry_cache_path,
                        force=force_llm,
                        offline=offline,
                        max_output_tokens=max_output_tokens,
                        parse_retries=parse_retries,
                    )
                    retry_records = retry_parse_result.records
                    all_rows.extend(
                        _records_from_llm(
                            llm_records=retry_records,
                            source=source,
                            extraction_method=f"{llm_method_prefix}_pdf_table_retry",
                            llm_provider=llm_provider,
                            llm_model=llm_model,
                            parse_result=retry_parse_result,
                            chunk_id=retry_chunk_id,
                            page_offset=page_num,
                            page_count=1,
                        )
                    )

                    numeric_tokens = page_numeric_tokens.get(page_num, 0)
                    if (
                        numeric_tokens >= TABLE_RETRY_IMAGE_MIN_NUMERIC_TOKENS
                        and len(retry_records) < numeric_tokens * TABLE_RETRY_MIN_RECORD_RATIO
                    ):
                        retry_img_chunk_id = f"page_{page_num:04d}_table_retry_img"
                        retry_img_cache_path = cache_dir / source.source_id / f"{retry_img_chunk_id}.json"
                        retry_img_bytes = _render_pdf_page_png(pdf_path, page_num=page_num)
                        retry_img_parts = [
                            text_part(table_prompt),
                            inline_data_part(retry_img_bytes, "image/png"),
                        ]
                        retry_img_parse_result = _llm_parse_records(
                            client=client,
                            llm_provider=llm_provider,
                            llm_model=llm_model,
                            parts=retry_img_parts,
                            cache_path=retry_img_cache_path,
                            force=force_llm,
                            offline=offline,
                            max_output_tokens=max_output_tokens,
                            parse_retries=parse_retries,
                        )
                        retry_img_records = retry_img_parse_result.records
                        all_rows.extend(
                            _records_from_llm(
                                llm_records=retry_img_records,
                                source=source,
                                extraction_method=f"{llm_method_prefix}_pdf_table_retry_img",
                                llm_provider=llm_provider,
                                llm_model=llm_model,
                                parse_result=retry_img_parse_result,
                                chunk_id=retry_img_chunk_id,
                                page_offset=page_num,
                                page_count=1,
                            )
                        )

                        if len(retry_img_records) < numeric_tokens * TABLE_RETRY_MIN_RECORD_RATIO:
                            slice_pngs = _render_pdf_page_png_slices(pdf_path, page_num=page_num)
                            for slice_idx, slice_bytes in enumerate(slice_pngs, start=1):
                                slice_chunk_id = f"page_{page_num:04d}_table_retry_img_slice_{slice_idx:02d}"
                                slice_cache_path = cache_dir / source.source_id / f"{slice_chunk_id}.json"
                                slice_parts = [
                                    text_part(table_prompt),
                                    inline_data_part(slice_bytes, "image/png"),
                                ]
                                slice_parse_result = _llm_parse_records(
                                    client=client,
                                    llm_provider=llm_provider,
                                    llm_model=llm_model,
                                    parts=slice_parts,
                                    cache_path=slice_cache_path,
                                    force=force_llm,
                                    offline=offline,
                                    max_output_tokens=max_output_tokens,
                                    parse_retries=parse_retries,
                                )
                                slice_records = slice_parse_result.records
                                all_rows.extend(
                                    _records_from_llm(
                                        llm_records=slice_records,
                                        source=source,
                                        extraction_method=f"{llm_method_prefix}_pdf_table_retry_img_slice",
                                        llm_provider=llm_provider,
                                        llm_model=llm_model,
                                        parse_result=slice_parse_result,
                                        chunk_id=slice_chunk_id,
                                        page_offset=page_num,
                                        page_count=1,
                                    )
                                )

            inline_retry_pages: List[int] = []
            for page_num, text in page_texts.items():
                numeric_tokens = _count_numeric_tokens(text)
                if numeric_tokens < INLINE_RETRY_MIN_NUMERIC_TOKENS:
                    continue
                has_percent = "%" in text or re.search(r"\bpercent(age)?\b", text, flags=re.IGNORECASE)
                has_ratio = re.search(r"\b\d+\s*/\s*\d+\b", text) is not None
                has_of_ratio = re.search(r"\b\d+\s+of\s+\d+\b", text, flags=re.IGNORECASE) is not None
                has_trials = re.search(r"\btrial(s)?\b", text, flags=re.IGNORECASE) is not None
                has_success = re.search(r"\bsuccess(es)?\b|\bsuccess rate\b", text, flags=re.IGNORECASE) is not None
                if not (has_percent or has_ratio or has_of_ratio or has_trials or has_success):
                    continue
                if numeric_tokens >= TABLE_RETRY_MIN_NUMERIC_TOKENS and re.search(r"\btable\b", text, flags=re.IGNORECASE):
                    continue
                if page_counts.get(page_num, 0) == 0:
                    inline_retry_pages.append(page_num)

            if inline_retry_pages:
                inline_prompt = build_parse_prompt(
                    source_id=source.source_id,
                    provider=source.provider,
                    released=source.released,
                    inline_focus=True,
                )
                for page_num in inline_retry_pages:
                    inline_chunk_id = f"page_{page_num:04d}_inline_retry"
                    inline_cache_path = cache_dir / source.source_id / f"{inline_chunk_id}.json"
                    inline_text = page_texts.get(page_num, "")
                    inline_parts = [
                        text_part(inline_prompt),
                        text_part(f"Page number: {page_num}\n{inline_text}"),
                    ]
                    inline_parse_result = _llm_parse_records(
                        client=client,
                        llm_provider=llm_provider,
                        llm_model=llm_model,
                        parts=inline_parts,
                        cache_path=inline_cache_path,
                        force=force_llm,
                        offline=offline,
                        max_output_tokens=max_output_tokens,
                        parse_retries=parse_retries,
                    )
                    inline_records = inline_parse_result.records
                    all_rows.extend(
                        _records_from_llm(
                            llm_records=inline_records,
                            source=source,
                            extraction_method=f"{llm_method_prefix}_text_inline_retry",
                            llm_provider=llm_provider,
                            llm_model=llm_model,
                            parse_result=inline_parse_result,
                            chunk_id=inline_chunk_id,
                            default_page=page_num,
                        )
                    )
    return all_rows


def _extract_from_text_llm(
    text: str,
    source: SourceSpec,
    *,
    client: Any,
    llm_provider: str,
    llm_model: str,
    llm_method_prefix: str,
    cache_dir: Path,
    max_output_tokens: int,
    force_llm: bool,
    offline: bool,
    parse_retries: int,
) -> List[Dict[str, Any]]:
    prompt = build_parse_prompt(source_id=source.source_id, provider=source.provider, released=source.released)
    cache_path = cache_dir / source.source_id / "text.json"
    parts = [text_part(prompt), text_part(text)]
    parse_result = _llm_parse_records(
        client=client,
        llm_provider=llm_provider,
        llm_model=llm_model,
        parts=parts,
        cache_path=cache_path,
        force=force_llm,
        offline=offline,
        max_output_tokens=max_output_tokens,
        parse_retries=parse_retries,
    )
    llm_records = parse_result.records
    return _records_from_llm(
        llm_records=llm_records,
        source=source,
        extraction_method=f"{llm_method_prefix}_text",
        llm_provider=llm_provider,
        llm_model=llm_model,
        parse_result=parse_result,
        chunk_id="text",
        page_offset=None,
    )


def _parse_data_uri(src: str) -> Optional[Tuple[str, bytes]]:
    if not src.startswith("data:"):
        return None
    try:
        header, encoded = src.split(",", 1)
    except ValueError:
        return None
    if ";base64" not in header:
        return None
    mime = header[5:].split(";")[0] or "application/octet-stream"
    try:
        data = base64.b64decode(encoded)
    except Exception:  # noqa: BLE001
        return None
    return mime, data


def _extract_from_html_images(
    html: str,
    source: SourceSpec,
    *,
    base_url: str,
    client: Any,
    llm_provider: str,
    llm_model: str,
    llm_method_prefix: str,
    cache_dir: Path,
    max_output_tokens: int,
    force_llm: bool,
    offline: bool,
    parse_retries: int,
    max_images: int,
    min_bytes: int,
) -> List[Dict[str, Any]]:
    prompt = build_parse_prompt(source_id=source.source_id, provider=source.provider, released=source.released)
    soup = BeautifulSoup(html, "html.parser")
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    img_tags = soup.find_all("img")
    image_idx = 0
    for tag in img_tags:
        if image_idx >= max_images:
            break
        src = tag.get("src") or tag.get("data-src") or tag.get("data-lazy-src")
        if not src:
            continue
        src = src.strip()
        if not src or src in seen:
            continue
        seen.add(src)
        alt = (tag.get("alt") or "").strip()
        data_uri = _parse_data_uri(src)
        if data_uri:
            mime_type, data = data_uri
        else:
            if offline:
                print(f"[WARN] Offline mode: skipping image {src} for {source.source_id}.")
                continue
            img_url = urljoin(base_url, src)
            resp = _http_get(img_url, timeout_s=60)
            mime_type = resp.headers.get("content-type", "image/png").split(";")[0]
            data = resp.content

        if min_bytes and len(data) < min_bytes:
            continue

        cache_path = cache_dir / source.source_id / f"img_{image_idx:03d}.json"
        parts: List[Dict[str, Any]] = [text_part(prompt)]
        if alt:
            parts.append(text_part(f"Image alt text: {alt}"))
        parts.append(inline_data_part(data, mime_type))
        try:
            parse_result = _llm_parse_records(
                client=client,
                llm_provider=llm_provider,
                llm_model=llm_model,
                parts=parts,
                cache_path=cache_path,
                force=force_llm,
                offline=offline,
                max_output_tokens=max_output_tokens,
                parse_retries=parse_retries,
            )
            llm_records = parse_result.records
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Failed to parse image for {source.source_id}: {exc}")
            continue

        rows.extend(
            _records_from_llm(
                llm_records=llm_records,
                source=source,
                extraction_method=f"{llm_method_prefix}_html_image",
                llm_provider=llm_provider,
                llm_model=llm_model,
                parse_result=parse_result,
                chunk_id=f"img_{image_idx:03d}",
            )
        )
        image_idx += 1
    return rows


def _parse_numeric(value_raw: str) -> Tuple[Optional[float], Optional[str]]:
    s = _clean_whitespace(value_raw)
    if not s or s in {"—", "-", "–", "N/A", "NA"}:
        return None, None

    low = s.lower()
    # Guard against evaluation-setting strings (e.g., "5-shot", "0-shot CoT", "Maj@32", "0-shot / 5-shot", "pass@1").
    if (
        ("shot" in low or "cot" in low or "maj" in low or "@" in s)
        and "%" not in s
        and "min" not in low
        and "hour" not in low
        and "sec" not in low
        and "x" not in low
        and "±" not in s
    ):
        # If this looks like a setting descriptor (not a result value), don't parse any numbers out of it.
        if re.search(r"\b(?:pass|consensus|maj)\s*@\s*\d+\b", low) or re.search(
            r"\b\d+\s*(?:-\s*)?(?:[a-z]+\s*)?shot\b", low
        ):
            return None, None
        return None, None

    m = re.search(r"(-?\d+(?:\.\d+)?)", s.replace(",", ""))
    if not m:
        return None, None

    value = float(m.group(1))
    if "%" in s:
        return value, "%"
    if re.search(r"\bmin\b", low):
        return value, "min"
    if re.search(r"\bsec\b", low):
        return value, "sec"
    if re.search(r"\bhour\b|\bhr\b|\bh\b", low):
        return value, "hr"
    if re.search(r"\bx\b", low) or low.endswith("x"):
        return value, "x"
    if "/" in s or "±" in s:
        return value, None

    # Allow bare numbers only (avoid pulling "5" from "Top-5" etc).
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s.replace(",", "")):
        return value, None
    return None, None


def _infer_unit_from_context(
    *,
    benchmark: Optional[str],
    row_label: Optional[str],
    value: Optional[float],
    unit: Optional[str],
) -> Optional[str]:
    if unit:
        return unit
    if value is None:
        return unit
    if value <= 1 or value > 100:
        return unit

    text = _clean_whitespace(f"{benchmark or ''} {row_label or ''}")
    if not text:
        return unit

    # Heuristic: many papers omit the percent sign for common accuracy-style metrics.
    if re.search(
        r"\b(acc|accuracy|exact match|\bem\b|f1|pass@|win\s*rate|winrate|truthfulqa|mmlu|gsm8k|gsm[-\s]*8k|hellaswag|winogrande|arc\b|bbh|gpqa|humaneval|mbpp|swe[-\s]*bench|math|c[-\s]*eval|c[-\s]*mmlu|stem|theorem\s*qa|theoremqa|correctness)\b",
        text,
        flags=re.IGNORECASE,
    ):
        return "%"
    return unit


def _parse_rating_percentile_pairs(
    *,
    benchmark: Optional[str],
    row_label: Optional[str],
    value_raw: str,
) -> Optional[List[Tuple[str, float, str, str]]]:
    # Special case: some reports include combined "rating / percentile" strings (e.g., CodeForces).
    # Example: "2056 / 98.2%". Emit both rating and percentile as separate rows.
    ctx = _clean_whitespace(f"{benchmark or ''} {row_label or ''}")
    if not re.search(r"\bcodeforces\b", ctx, flags=re.IGNORECASE):
        return None
    if not re.search(r"rating", ctx, flags=re.IGNORECASE) or not re.search(r"percentile", ctx, flags=re.IGNORECASE):
        return None

    pairs = re.findall(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)%\s*", _clean_whitespace(value_raw))
    if not pairs:
        return None

    base = row_label or benchmark or "CodeForces"
    base = _clean_whitespace(re.sub(r"\(\s*rating\s*/\s*percentile\s*\)", "", str(base), flags=re.IGNORECASE)) or "CodeForces"

    out: List[Tuple[str, float, str, str]] = []
    multi = len(pairs) > 1
    for idx, (rating_s, pct_s) in enumerate(pairs, start=1):
        suffix = f" | pair {idx}" if multi else ""
        out.append((f"{base} rating{suffix}", float(rating_s), "rating", str(rating_s)))
        out.append((f"{base} percentile{suffix}", float(pct_s), "%", f"{pct_s}%"))
    return out


def _row_parseable_ratio(row: Iterable[str]) -> float:
    cells = [c for c in (_clean_whitespace(x) for x in row) if c]
    if not cells:
        return 0.0
    ok = sum(_parse_numeric(c)[0] is not None for c in cells)
    return ok / len(cells)


def _trim_caption_rows(df: pd.DataFrame) -> pd.DataFrame:
    # Camelot occasionally includes multi-line captions (and footnotes) as the first/last "rows" of a table.
    # This trimming is deliberately conservative: it only removes rows that are long, non-numeric, and sparse.
    df = df.copy()

    def row_text_and_nonempty(row_vals: List[str]) -> Tuple[str, int]:
        vals = [_clean_whitespace(v) for v in row_vals]
        nonempty = sum(1 for v in vals if v)
        text = _clean_whitespace(" ".join(v for v in vals if v))
        return text, nonempty

    # Drop fully-empty rows
    keep_rows = []
    for i in range(len(df)):
        text, nonempty = row_text_and_nonempty(df.iloc[i].tolist())
        if nonempty == 0:
            continue
        keep_rows.append(i)
    df = df.iloc[keep_rows].reset_index(drop=True)

    def is_caption_like(row_vals: List[str]) -> bool:
        ratio = _row_parseable_ratio(row_vals)
        text, nonempty = row_text_and_nonempty(row_vals)
        if nonempty > 2:
            return False
        if ratio > 0:
            return False
        # Captions/footnotes are typically longer prose; keep this conservative to avoid stripping headers.
        if len(text) < 40 and not re.search(r"\bbold\b.*\bunderlined\b", text, flags=re.IGNORECASE):
            return False
        # Captions usually contain an explicit "Table/Figure" marker, but some multi-line captions only
        # include it on the first line (e.g., "shown in bold and underlined...").
        if not re.search(r"\b(table|figure)\b", text, flags=re.IGNORECASE) and not re.search(
            r"\bbold\b.*\bunderlined\b|\bshown in bold\b",
            text,
            flags=re.IGNORECASE,
        ):
            return False
        return True

    # Trim from top
    while len(df) >= 2 and is_caption_like(df.iloc[0].tolist()):
        df = df.iloc[1:].reset_index(drop=True)

    # Camelot can prepend a stray row from a nearby table above the caption line. If we detect a caption
    # within the first few rows, drop everything through that caption row.
    for idx in range(1, min(4, len(df))):
        if is_caption_like(df.iloc[idx].tolist()):
            df = df.iloc[idx + 1 :].reset_index(drop=True)
            break

    # Trim from bottom
    while len(df) >= 2 and is_caption_like(df.iloc[-1].tolist()):
        df = df.iloc[:-1].reset_index(drop=True)

    return df


def _is_probable_benchmark_label(text: str) -> bool:
    s = _strip_footnote_markers(_clean_whitespace(text))
    if not s:
        return False
    low = s.lower()
    if any(k in low for k in ["proprietary models", "open-source models", "open source models"]):
        return False
    if low in {"model", "models", "params", "parameters", "context"}:
        return False
    if low in {"dataset", "datasets"}:
        return False
    if "table" in low or "figure" in low:
        return False
    # Header-ish tokens that appear in multi-row column headers (not benchmarks).
    if any(ch in s for ch in ["↑", "↓"]):
        return False
    if any(k in low for k in ["tool selection", "tool used", "code correctness", "metric"]):
        return False
    # Context-length labels like "8k", "128k" are not benchmarks.
    if re.fullmatch(r"\d+(?:\.\d+)?\s*[kmb]", low):
        return False
    if not any(ch.isalpha() for ch in s):
        return False
    if len(s) > 80:
        return False
    # Avoid confusing evaluation-setting labels with benchmarks.
    if "shot" in low or "cot" in low or "maj" in low:
        return False
    uppercase = sum(1 for c in s if c.isupper())
    return uppercase >= 2 or any(ch.isdigit() for ch in s) or "-" in s or "_" in s


def _is_non_benchmark_metric_name(name: Optional[str]) -> bool:
    if not name:
        return False
    low = _clean_whitespace(str(name)).lower()
    if not low:
        return False
    if low in {"#tp", "#ap", "tp", "ap", "#params", "params", "parameter", "parameters", "n_params"}:
        return True
    if re.fullmatch(r"#?(tp|ap)", low):
        return True
    if "active parameters" in low or "training parameters" in low:
        return True
    if "params" in low and len(low) <= 24:
        return True
    return False


def _guess_header_row_count(df: pd.DataFrame, *, max_rows: int = 6) -> int:
    n = min(max_rows, len(df))
    count = 0
    for i in range(n):
        # Some technical reports include model metadata rows (architecture/params) above the actual benchmark
        # rows. Treat these as in-body rows, not header rows, so we don't bake them into column headers.
        first_cell = next((_clean_whitespace(v) for v in df.iloc[i].tolist() if _clean_whitespace(v)), "")
        first_low = first_cell.lower()
        if count > 0 and (
            first_low in {"architecture"}
            or re.search(r"\b#?\s*(?:total|activated)\s+params\b", first_low)
            or re.search(r"\btraining\s+compute\b", first_low)
        ):
            break

        ratio = _row_parseable_ratio(df.iloc[i].tolist())
        if ratio <= 0.2:
            # Some tables include an in-body benchmark label row (e.g., "MMMU (validation)") immediately
            # followed by a row of numeric scores. Those rows are *not* header rows and should be kept
            # in the data section so the benchmark label can be applied as context.
            if i + 1 < len(df):
                next_ratio = _row_parseable_ratio(df.iloc[i + 1].tolist())
                if next_ratio > 0.2:
                    first_cell = next((v for v in df.iloc[i].tolist() if _clean_whitespace(v)), "")
                    if _is_probable_benchmark_label(str(first_cell)):
                        break
            count += 1
        else:
            break
    return count


def _split_multi_token_header_cells(df: pd.DataFrame, header_rows: int) -> pd.DataFrame:
    # Camelot sometimes merges multiple adjacent header cells into one (e.g., multiple model names
    # concatenated into a single cell) and leaves the following header cells blank. If the merged cell
    # consists of N simple tokens and there are exactly N-1 blank cells following it, distribute the
    # tokens across the header row to recover per-column model names.
    if df.empty or header_rows <= 0 or df.shape[1] < 2:
        return df

    out = df.copy()
    token_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

    max_r = min(header_rows, out.shape[0])
    for r in range(max_r):
        for c in range(out.shape[1] - 1):
            cell = _clean_whitespace(out.iat[r, c])
            if not cell:
                continue
            low = cell.lower()
            if "table" in low or "figure" in low or ":" in cell:
                continue

            blanks = 0
            for j in range(c + 1, out.shape[1]):
                if _clean_whitespace(out.iat[r, j]):
                    break
                blanks += 1
            if blanks <= 0:
                continue

            parts = [p for p in cell.split(" ") if p]
            if len(parts) != blanks + 1 or len(parts) < 2:
                continue
            if not all(token_re.match(p) and (re.search(r"[0-9]", p) or "-" in p) for p in parts):
                continue

            for i, p in enumerate(parts):
                out.iat[r, c + i] = p

    return out


def _build_column_headers(df: pd.DataFrame, header_rows: int) -> List[str]:
    if header_rows <= 0:
        return [f"col_{i}" for i in range(df.shape[1])]

    headers: List[str] = []
    for col in range(df.shape[1]):
        parts: List[str] = []
        for r in range(header_rows):
            v = _strip_footnote_markers(_clean_whitespace(df.iat[r, col]))
            if v:
                parts.append(v)
        merged = _clean_whitespace(" ".join(parts)) or f"col_{col}"
        headers.append(merged)
    return _split_concatenated_headers(headers)


def _split_concatenated_headers(headers: List[str]) -> List[str]:
    # Camelot (stream) sometimes collapses an entire header row into a single cell and leaves
    # adjacent header cells empty. This is common in some technical reports (e.g., Qwen tables).
    #
    # Example:
    #   ["Model", "Multi-IF MLogiQA INCLUDE ... Average", "col_3", "col_4", ...]
    # becomes:
    #   ["Model", "Multi-IF", "MLogiQA", "INCLUDE", ..., "Average"]
    out = list(headers)

    def compact_tokens_to_slots(tokens: List[str], slots: int) -> List[str]:
        # Try to reduce token count by merging year-like tokens with the previous token first,
        # then merging from the end until the list fits the expected number of header slots.
        toks = list(tokens)
        i = 0
        while i < len(toks) and len(toks) > slots:
            if i > 0 and re.fullmatch(r"\d{4}", toks[i]):
                toks[i - 1] = f"{toks[i - 1]} {toks[i]}".strip()
                toks.pop(i)
                continue
            i += 1
        while len(toks) > slots and len(toks) >= 2:
            toks[-2] = f"{toks[-2]} {toks[-1]}".strip()
            toks.pop()
        return toks

    i = 0
    while i < len(out):
        h = out[i]
        if re.fullmatch(r"col_\d+", h or ""):
            i += 1
            continue

        j = i + 1
        while j < len(out) and re.fullmatch(r"col_\d+", out[j] or ""):
            j += 1
        blanks = j - i - 1
        tokens = [t for t in _clean_whitespace(h).split(" ") if t]
        if blanks > 0 and len(tokens) >= 3:
            # Handle the common "shifted by one" case, where the first token belongs to a blank
            # header cell immediately *before* this concatenated header.
            if i > 0 and re.fullmatch(r"col_\d+", out[i - 1] or ""):
                total_slots = blanks + 2
                if len(tokens) == total_slots:
                    out[i - 1 : j] = tokens
                    i = max(0, i - 1) + len(tokens)
                    continue
                compacted = compact_tokens_to_slots(tokens, total_slots)
                if len(compacted) == total_slots:
                    out[i - 1 : j] = compacted
                    i = max(0, i - 1) + len(compacted)
                    continue
            # Standard case: header tokens align with this cell + following blanks.
            if len(tokens) == blanks + 1:
                out[i:j] = tokens
            else:
                compacted = compact_tokens_to_slots(tokens, blanks + 1)
                if len(compacted) == blanks + 1:
                    out[i:j] = compacted
        i = j

    return out


def _maybe_promote_numeric_header_row(df: pd.DataFrame) -> pd.DataFrame:
    # Some tables use a 2-row header where the second row contains numeric "tick" labels (e.g., context lengths)
    # and Camelot often captures that row as the first *data* row with generic column headers (col_*).
    #
    # If the first row is a blank label cell followed by >=3 strictly increasing integers (>=512), promote those
    # numeric labels into the corresponding col_* headers.
    if df.empty or df.shape[0] < 2:
        return df

    generic_cols = [i for i, c in enumerate(df.columns) if re.fullmatch(r"col_\d+", str(c) or "")]
    if len(generic_cols) < 2:
        return df

    first_row = [_clean_whitespace(v) for v in df.iloc[0].tolist()]
    if first_row and first_row[0]:
        return df

    values: List[int] = []
    for idx in generic_cols:
        s = first_row[idx] if idx < len(first_row) else ""
        if not s:
            return df
        # Only accept plain integer-like strings.
        if not re.fullmatch(r"\d+(?:,\d{3})*", s):
            return df
        values.append(int(s.replace(",", "")))

    if len(values) < 3 or max(values) < 512:
        return df
    if any(b <= a for a, b in zip(values, values[1:])):
        return df

    new_headers = [str(c) for c in df.columns.tolist()]
    for idx, val in zip(generic_cols, values):
        new_headers[idx] = f"seq_len={val}"

    out = df.copy()
    out.columns = new_headers
    return out.iloc[1:].reset_index(drop=True)


_SHOT_PAIR_RE = re.compile(
    r"(?P<a>\d+\s*(?:-\s*)?(?:[a-z]+\s*)?shot)\s*/\s*(?P<b>\d+\s*(?:-\s*)?(?:[a-z]+\s*)?shot)",
    flags=re.IGNORECASE,
)
_SHOT_SINGLE_RE = re.compile(r"\b(?P<a>\d+\s*(?:-\s*)?(?:[a-z]+\s*)?shot)\b", flags=re.IGNORECASE)


def _maybe_normalize_slash_separated_shot_table(df_raw: pd.DataFrame, header_rows: int) -> Optional[pd.DataFrame]:
    # Some PDFs encode "A-shot / B-shot" as a three-column layout: [A-shot value] ["/"] [B-shot value],
    # with the benchmark label centered above the "/" column. Camelot often surfaces this as separate columns.
    #
    # If detected, we:
    # - Drop the slash separator columns
    # - Rename adjacent numeric columns to include both the benchmark name and shot count.
    if header_rows <= 0 or df_raw.shape[1] < 3 or df_raw.shape[0] <= header_rows:
        return None

    header_df = df_raw.iloc[:header_rows].copy()
    data_df = df_raw.iloc[header_rows:].reset_index(drop=True).copy()
    if data_df.empty:
        return None

    # Identify candidate separator columns (mostly '/').
    sep_cols: List[int] = []
    for c in range(data_df.shape[1]):
        vals = [_clean_whitespace(v) for v in data_df.iloc[:, c].tolist() if _clean_whitespace(v)]
        if not vals:
            continue
        slash_ratio = sum(v == "/" for v in vals) / len(vals)
        if slash_ratio >= 0.5:
            sep_cols.append(c)

    if not sep_cols:
        return None

    # For each separator column, try to extract (benchmark, shot_a, shot_b) from header rows.
    sep_info: Dict[int, Tuple[str, str, str]] = {}
    for c in sep_cols:
        col_cells = [_strip_footnote_markers(_clean_whitespace(header_df.iat[r, c])) for r in range(header_rows)]
        col_cells = [t for t in col_cells if t]

        shot_a: Optional[str] = None
        shot_b: Optional[str] = None
        for t in col_cells:
            m = _SHOT_PAIR_RE.search(t)
            if m:
                shot_a = _clean_whitespace(m.group("a"))
                shot_b = _clean_whitespace(m.group("b"))
                break
        if not shot_a or not shot_b:
            continue

        # Benchmark name is typically a short token in the same column (e.g., "MMLU", "C-Eval").
        bench: Optional[str] = None
        for t in col_cells:
            low = t.lower()
            if "shot" in low or "/" in t:
                continue
            if any(k in low for k in ["proprietary models", "open-source models", "open source models"]):
                continue
            if any(ch.isalpha() for ch in t) and len(t) <= 40:
                bench = t
                break
        if not bench:
            continue

        sep_info[c] = (bench, shot_a, shot_b)

    if not sep_info:
        return None

    # Build base headers from header rows: choose the shortest non-empty header cell per column, ignoring
    # group labels and obvious caption spillover fragments.
    base_headers: List[str] = []
    for c in range(df_raw.shape[1]):
        cells = [_strip_footnote_markers(_clean_whitespace(header_df.iat[r, c])) for r in range(header_rows)]
        cells = [t for t in cells if t]
        filtered: List[str] = []
        for t in cells:
            low = t.lower()
            if any(k in low for k in ["proprietary models", "open-source models", "open source models"]):
                continue
            if low.startswith("and ") and len(t) >= 20:
                continue
            filtered.append(t)
        choices = filtered or cells
        base_headers.append(min(choices, key=len) if choices else f"col_{c}")

    # Rename adjacent columns and mark separator columns for dropping.
    drop_cols = sorted(sep_info.keys())
    for c, (bench, shot_a, shot_b) in sep_info.items():
        if c - 1 >= 0:
            base_headers[c - 1] = _clean_whitespace(f"{bench} {shot_a}")
        if c + 1 < len(base_headers):
            base_headers[c + 1] = _clean_whitespace(f"{bench} {shot_b}")

    # Handle single-shot columns like "HumanEval" + "0-shot" in the same column.
    for c in range(df_raw.shape[1]):
        if c in sep_info:
            continue
        col_cells = [_strip_footnote_markers(_clean_whitespace(header_df.iat[r, c])) for r in range(header_rows)]
        col_cells = [t for t in col_cells if t]
        shot: Optional[str] = None
        for t in col_cells:
            if "/" in t:
                continue
            m = _SHOT_SINGLE_RE.search(t)
            if m:
                shot = _clean_whitespace(m.group("a"))
                break
        if not shot:
            continue
        # Find a benchmark token in the same column.
        bench: Optional[str] = None
        for t in col_cells:
            low = t.lower()
            if "shot" in low:
                continue
            if any(ch.isalpha() for ch in t) and len(t) <= 40:
                bench = t
                break
        if bench:
            base_headers[c] = _clean_whitespace(f"{bench} {shot}")
        elif base_headers[c] and not re.fullmatch(r"col_\\d+", base_headers[c]):
            base_headers[c] = _clean_whitespace(f"{base_headers[c]} {shot}")

    out = data_df.copy()
    out.columns = base_headers
    # Drop separator columns (those dominated by '/'), by position to avoid issues with duplicated column names.
    keep_cols = [i for i in range(out.shape[1]) if i not in set(drop_cols)]
    out = out.iloc[:, keep_cols].copy()
    return out


def _table_is_candidate(df: pd.DataFrame, header_rows: int) -> bool:
    return _table_candidate_diagnostics(df, header_rows)["is_candidate"]


def _table_candidate_diagnostics(df: pd.DataFrame, header_rows: int) -> Dict[str, Any]:
    # Returns a diagnostic dict used for auditing table acceptance/rejection decisions.
    diag: Dict[str, Any] = {
        "raw_rows": int(df.shape[0]),
        "raw_cols": int(df.shape[1]),
        "header_rows": int(header_rows),
        "non_empty_cells": 0,
        "parseable_cells": 0,
        "overall_parseable_ratio": 0.0,
        "min_parseable_required": None,
        "min_col_parseable_ratio": None,
        "max_col_parseable_ratio": None,
        "has_labelish_col": False,
        "has_valueish_col": False,
        "is_candidate": False,
        "rejection_reason": None,
    }

    if df.shape[1] < 2:
        diag["rejection_reason"] = "too_few_columns"
        return diag
    if df.shape[0] <= header_rows + 1:
        diag["rejection_reason"] = "too_few_rows"
        return diag

    data = df.iloc[header_rows:]

    # Require enough parseable values, and a plausible "label columns + value columns" structure.
    parseable_cells = 0
    non_empty = 0
    col_parseable: List[int] = [0] * data.shape[1]
    col_nonempty: List[int] = [0] * data.shape[1]
    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            s = _clean_whitespace(data.iat[r, c])
            if not s:
                continue
            non_empty += 1
            col_nonempty[c] += 1
            if _parse_numeric(s)[0] is not None:
                parseable_cells += 1
                col_parseable[c] += 1

    diag["non_empty_cells"] = int(non_empty)
    diag["parseable_cells"] = int(parseable_cells)

    if non_empty == 0:
        diag["rejection_reason"] = "no_nonempty_cells"
        return diag

    # Many system cards contain small but meaningful tables (especially for safety evals).
    # Scale the minimum required numeric cells with table size, while keeping a small floor to avoid
    # pulling in paragraph-like artifacts.
    min_parseable = min(8, max(2, non_empty // 5))
    diag["min_parseable_required"] = int(min_parseable)
    if parseable_cells < min_parseable:
        diag["rejection_reason"] = "too_few_numeric_cells"
        return diag

    col_ratios = [
        (col_parseable[i] / col_nonempty[i]) if col_nonempty[i] else 0.0 for i in range(len(col_nonempty))
    ]
    diag["min_col_parseable_ratio"] = float(min(col_ratios)) if col_ratios else None
    diag["max_col_parseable_ratio"] = float(max(col_ratios)) if col_ratios else None

    has_labelish = any(r <= 0.15 for r in col_ratios)
    has_valueish = any(r >= 0.25 for r in col_ratios)
    diag["has_labelish_col"] = bool(has_labelish)
    diag["has_valueish_col"] = bool(has_valueish)

    overall_ratio = parseable_cells / non_empty
    diag["overall_parseable_ratio"] = float(overall_ratio)

    if not has_labelish or not has_valueish:
        diag["rejection_reason"] = "unlikely_label_value_structure"
        return diag
    if overall_ratio < 0.08:
        diag["rejection_reason"] = "overall_ratio_too_low"
        return diag

    diag["is_candidate"] = True
    return diag


def _table_has_percent_tick_row(df: pd.DataFrame) -> bool:
    # Detect plot/chart artifacts that Camelot sometimes parses as tables, e.g., axis tick labels:
    # ["0%", "10%", "20%", ..., "80%"].
    for _, row in df.iterrows():
        vals = [_clean_whitespace(v) for v in row.tolist() if _clean_whitespace(v)]
        ticks = []
        for v in vals:
            m = re.fullmatch(r"(\d{1,3})%", v)
            if m:
                ticks.append(int(m.group(1)))
        if len(ticks) < 5:
            continue
        ticks = sorted(set(ticks))
        if ticks[0] != 0:
            continue
        if all((b - a) == 10 for a, b in zip(ticks, ticks[1:])) and ticks[-1] >= 50:
            return True
    return False


def _table_has_numeric_tick_row(df: pd.DataFrame) -> bool:
    # Detect plot/chart artifacts where an axis tick sequence is parsed as a row/column, e.g.:
    # ["10.0", "15.0", "20.0", ...] or "2^0 2^1 ... 2^12" extracted as "20 21 ... 212".
    #
    # This aims to be conservative: it only triggers on long arithmetic runs.
    from collections import Counter

    def extract_numbers(cell: str) -> List[float]:
        s = _clean_whitespace(cell)
        if not s or re.search(r"[A-Za-z]", s):
            return []
        out: List[float] = []
        for m in re.findall(r"-?\d+(?:\.\d+)?", s):
            try:
                v = float(m)
            except Exception:  # noqa: BLE001
                continue
            # Ignore huge concatenations and very large ticks; these are almost always artifacts.
            if abs(v) > 1000:
                continue
            out.append(v)
        return out

    def has_arithmetic_run(nums: List[float], *, min_len: int = 8) -> bool:
        uniq = sorted(set(nums))
        if len(uniq) < min_len:
            return False
        diffs = [b - a for a, b in zip(uniq, uniq[1:])]
        diffs = [d for d in diffs if d > 0]
        if not diffs:
            return False
        # Pick the most common (rounded) step size, then check for a long contiguous run.
        q = [round(d, 2) for d in diffs if d <= 50]
        if not q:
            return False
        step, _ = Counter(q).most_common(1)[0]
        if step <= 0:
            return False
        tol = max(0.05, abs(step) * 0.05)
        run = 1
        best = 1
        for d in diffs:
            if abs(d - step) <= tol:
                run += 1
            else:
                best = max(best, run)
                run = 1
        best = max(best, run)
        return best >= min_len

    # Check rows.
    for _, row in df.iterrows():
        nums: List[float] = []
        for v in row.tolist():
            nums.extend(extract_numbers(str(v)))
        if has_arithmetic_run(nums):
            return True

    # Check columns.
    for c in range(df.shape[1]):
        nums = []
        for v in df.iloc[:, c].tolist():
            nums.extend(extract_numbers(str(v)))
        if has_arithmetic_run(nums):
            return True

    return False


def _detect_label_columns(df: pd.DataFrame) -> List[int]:
    if df.shape[1] == 1:
        return [0]

    ratios = []
    for col in range(df.shape[1]):
        cells = [_clean_whitespace(v) for v in df.iloc[:, col].tolist() if _clean_whitespace(v)]
        if not cells:
            ratios.append(0.0)
            continue
        ok = sum(_parse_numeric(c)[0] is not None for c in cells)
        ratios.append(ok / len(cells))

    # Label columns are the leftmost prefix before the first "value-heavy" column.
    first_value_col = next((i for i, r in enumerate(ratios) if r >= 0.2), 1)
    first_value_col = max(1, first_value_col)
    return list(range(first_value_col))


def _match_model(column_header: str, source: SourceSpec) -> Tuple[Optional[str], Optional[str]]:
    header = _strip_footnote_markers(_clean_whitespace(column_header))
    for model in source.models:
        if not model.column_allowlist_regexes:
            continue
        for pattern in model.column_allowlist_regexes:
            if re.search(pattern, header, flags=re.IGNORECASE):
                return model.name, header
    return None, header


def _extract_records_from_table(
    df_raw: pd.DataFrame,
    *,
    source: SourceSpec,
    source_kind: str,
    table_index: int,
    page: Optional[int] = None,
    table_flavor: Optional[str] = None,
    table_audits: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    audit: Optional[Dict[str, Any]] = None
    audit_emitted = False
    if table_audits is not None:
        audit = {
            "source_kind": source_kind,
            "source_id": source.source_id,
            "provider": source.provider,
            "source_released": source.released,
            "source_url": source.url,
            "page": page,
            "table_index": table_index,
            "table_flavor": table_flavor,
        }

    def emit_audit(*, rejection_reason: Optional[str], extracted_records: int, extra: Optional[Dict[str, Any]] = None) -> None:
        nonlocal audit_emitted
        if audit is None or audit_emitted:
            return
        audit_emitted = True
        if extra:
            audit.update(extra)
        audit["rejection_reason"] = rejection_reason
        audit["extracted_records"] = int(extracted_records)
        table_audits.append(audit)

    df_raw = df_raw.copy()
    df_raw = df_raw.applymap(_clean_whitespace)
    df_raw = _trim_caption_rows(df_raw)

    header_rows = _guess_header_row_count(df_raw)
    df_raw = _split_multi_token_header_cells(df_raw, header_rows)
    diag = _table_candidate_diagnostics(df_raw, header_rows)
    if audit is not None:
        audit.update({f"diag_{k}": v for k, v in diag.items()})
    if not diag["is_candidate"]:
        emit_audit(rejection_reason=str(diag.get("rejection_reason") or "not_candidate"), extracted_records=0)
        return []

    # Filter out common non-table artifacts that Camelot sometimes extracts (e.g., plot axis ticks or
    # narrative examples embedded near real tables).
    if _table_has_percent_tick_row(df_raw):
        emit_audit(rejection_reason="axis_tick_artifact", extracted_records=0)
        return []
    if _table_has_numeric_tick_row(df_raw):
        emit_audit(rejection_reason="axis_tick_artifact", extracted_records=0)
        return []
    if source.source_id == "deepmind_gemini_v1_5_paper" and page == 6:
        flat = " ".join(_clean_whitespace(v) for v in df_raw.values.flatten().tolist() if _clean_whitespace(v))
        low = flat.lower()
        if all(k in low for k in ["language", "english", "japanese", "chinese", "french"]):
            # Table 3 (latency) is parsed from PDF text for better labeling and units.
            emit_audit(rejection_reason="parsed_by_text", extracted_records=0)
            return []
    if source.source_id == "deepmind_gemini_v1_5_paper" and page == 18:
        flat = " ".join(_clean_whitespace(v) for v in df_raw.values.flatten().tolist() if _clean_whitespace(v))
        if re.search(r"\b0-shot\b", flat, flags=re.IGNORECASE) and re.search(
            r"\bhalf book\b", flat, flags=re.IGNORECASE
        ) and re.search(r"\bfull book\b", flat, flags=re.IGNORECASE):
            # These are MTOB translation tables whose benchmark labels live in the surrounding captions;
            # we parse them via pdfplumber text extraction for better labeling.
            emit_audit(rejection_reason="parsed_by_text", extracted_records=0)
            return []
    if source.source_id in {"openai_o1_system_card", "openai_o1_preview_system_card"}:
        flat = " ".join(_clean_whitespace(v) for v in df_raw.values.flatten().tolist() if _clean_whitespace(v))
        if re.search(r"\bexample task\b|\bsuccessful trajectory\b|\bprompt:\b", flat, flags=re.IGNORECASE):
            emit_audit(rejection_reason="narrative_artifact", extracted_records=0)
            return []

    normalized = _maybe_normalize_slash_separated_shot_table(df_raw, header_rows)
    if normalized is not None:
        df = normalized
        headers = [str(c) for c in df.columns.tolist()]
    else:
        headers = _build_column_headers(df_raw, header_rows)
        if (
            source.source_id == "deepmind_chinchilla_paper"
            and page == 11
            and header_rows == 0
            and df_raw.shape[1] == 2
            and any("chinchilla" in _clean_whitespace(v).lower() for v in df_raw.iloc[:, 0].tolist())
        ):
            # Table 6 in the Chinchilla paper is a 2-col summary without an in-table header row.
            # Rename the generic value column for downstream QC/canonicalization.
            headers = ["Model", "MMLU 5-shot accuracy"]
        if headers:
            max_header_len = max(len(h) for h in headers)
            if max_header_len > 120:
                # Camelot sometimes "finds" paragraphs as tables, and those paragraphs can be pulled
                # into the inferred header rows. Try to salvage by locating a real "Model" header row
                # within the inferred header block.
                salvaged = False
                allowlists_present = bool(source.models) and all(m.column_allowlist_regexes for m in source.models)

                best: Optional[Tuple[Tuple[int, int, int], pd.DataFrame, int, List[str], int]] = None

                def score_headers(headers_try: List[str]) -> Tuple[int, int, int]:
                    # Prefer candidates whose headers contain recognizable model names when allowlists exist.
                    match_count = 0
                    if allowlists_present:
                        match_count = sum(1 for h in headers_try if _match_model(h, source)[0] is not None)
                    non_generic = sum(1 for h in headers_try if h and not re.fullmatch(r"col_\d+", str(h)))
                    max_len = max((len(h) for h in headers_try), default=0)
                    # Higher is better; keep max_len inverted.
                    return (match_count, non_generic, -max_len)

                def consider_candidate(df_try: pd.DataFrame, header_rows_try: int) -> None:
                    nonlocal best
                    if header_rows_try <= 0 or header_rows_try > len(df_try):
                        return
                    headers_try = _build_column_headers(df_try, header_rows_try)
                    max_len = max((len(h) for h in headers_try), default=0)
                    if max_len > 120:
                        return
                    score = score_headers(headers_try)
                    cand = (score, df_try, header_rows_try, headers_try, max_len)
                    if best is None or cand[0] > best[0]:
                        best = cand

                # First: try to salvage by locating a clean "Model" header row within the inferred header block.
                for start in range(min(header_rows, len(df_raw))):
                    row_vals = [_clean_whitespace(df_raw.iat[start, c]) for c in range(df_raw.shape[1])]
                    if any(v.lower() == "model" for v in row_vals if v):
                        df_raw2 = df_raw.iloc[start:].reset_index(drop=True).copy()
                        max_hr = min(3, max(1, header_rows - start), len(df_raw2))
                        for hr2 in range(1, max_hr + 1):
                            consider_candidate(df_raw2, hr2)
                        break

                # Second: try smaller header blocks and shifts within the current header region.
                for start in range(min(header_rows, len(df_raw))):
                    df_raw2 = df_raw.iloc[start:].reset_index(drop=True).copy()
                    max_hr = min(3, max(1, header_rows - start), len(df_raw2))
                    for hr2 in range(1, max_hr + 1):
                        consider_candidate(df_raw2, hr2)

                if best is not None:
                    _, df_raw_best, header_rows_best, headers_best, max_best = best
                    df_raw = df_raw_best
                    header_rows = header_rows_best
                    headers = headers_best
                    max_header_len = max_best
                    salvaged = True

                if not salvaged:
                    emit_audit(
                        rejection_reason="header_too_long",
                        extracted_records=0,
                        extra={"max_header_len": max_header_len},
                    )
                    return []
        df = df_raw.iloc[header_rows:].reset_index(drop=True).copy()
        df.columns = headers
        df = _maybe_promote_numeric_header_row(df)
        headers = [str(c) for c in df.columns.tolist()]

    if audit is not None:
        audit["max_header_len"] = max((len(h) for h in headers), default=0)

    label_cols_idx = _detect_label_columns(df)
    value_cols_idx = [i for i in range(df.shape[1]) if i not in label_cols_idx]
    if not value_cols_idx:
        emit_audit(rejection_reason="no_value_columns", extracted_records=0)
        return []

    records: List[Dict[str, Any]] = []

    allowlists_present = bool(source.models) and all(m.column_allowlist_regexes for m in source.models)
    matched_value_cols: List[int] = []
    if allowlists_present:
        for col_pos in value_cols_idx:
            model_canonical, _ = _match_model(df.columns[col_pos], source)
            if model_canonical is not None:
                matched_value_cols.append(col_pos)

    # If allowlists exist but none of the *columns* look like models, try the transposed orientation:
    # rows are models and columns are benchmarks.
    if allowlists_present and not matched_value_cols:
        # Pick the label column that most frequently matches the allowlist.
        best_label_col: Optional[int] = None
        best_hits = 0
        for cand in label_cols_idx:
            hits = 0
            for v in df.iloc[:, cand].tolist():
                model_canonical, _ = _match_model(_clean_whitespace(v), source)
                if model_canonical is not None:
                    hits += 1
            if hits > best_hits:
                best_hits = hits
                best_label_col = cand

        if best_label_col is None or best_hits == 0:
            emit_audit(rejection_reason="no_model_rows_in_transpose", extracted_records=0)
            return []

        for row_idx, row in df.iterrows():
            model_cell = _clean_whitespace(row.iloc[best_label_col])
            model_canonical, model_reported = _match_model(model_cell, source)
            if not model_reported:
                continue
            # If the model row doesn't match the allowlist, treat it as a competitor model and keep
            # the reported string as the canonical key.
            if model_canonical is None:
                model_canonical = model_reported
            if model_reported and len(model_reported) > 80:
                continue

            # Other label columns become row context.
            row_context_parts = []
            for c in label_cols_idx:
                if c == best_label_col:
                    continue
                v = _clean_whitespace(row.iloc[c])
                if v:
                    row_context_parts.append(v)
            row_label = " | ".join(row_context_parts) if row_context_parts else None

            for col_pos in value_cols_idx:
                bench = _strip_footnote_markers(_clean_whitespace(df.columns[col_pos]))
                if _is_non_benchmark_metric_name(bench):
                    continue
                value_raw = _clean_whitespace(row.iloc[col_pos])
                rp = _parse_rating_percentile_pairs(benchmark=bench or None, row_label=row_label, value_raw=value_raw)
                if rp:
                    for rl, val, unit2, vr in rp:
                        records.append(
                            {
                                "source_kind": source_kind,
                                "source_id": source.source_id,
                                "provider": source.provider,
                                "source_released": source.released,
                                "source_url": source.url,
                                "extraction_method": "table",
                                "page": page,
                                "table_index": table_index,
                                "table_flavor": table_flavor,
                                "row_index": int(row_idx),
                                "column_header": df.columns[col_pos],
                                "model_reported": model_reported,
                                "model_canonical": model_canonical,
                                "benchmark": bench or None,
                                "row_label": rl,
                                "value_raw": vr,
                                "value": float(val),
                                "unit": unit2,
                            }
                        )
                    continue

                value, unit = _parse_numeric(value_raw)
                if value is None:
                    continue
                unit = _infer_unit_from_context(benchmark=bench or None, row_label=row_label, value=value, unit=unit)
                records.append(
                    {
                        "source_kind": source_kind,
                        "source_id": source.source_id,
                        "provider": source.provider,
                        "source_released": source.released,
                        "source_url": source.url,
                        "extraction_method": "table",
                        "page": page,
                        "table_index": table_index,
                        "table_flavor": table_flavor,
                        "row_index": int(row_idx),
                        "column_header": df.columns[col_pos],
                        "model_reported": model_reported,
                        "model_canonical": model_canonical,
                        "benchmark": bench or None,
                        "row_label": row_label,
                        "value_raw": value_raw,
                        "value": value,
                        "unit": unit,
                    }
                )

        emit_audit(rejection_reason=None, extracted_records=len(records))
        return records

    # Precompute lookahead benchmark candidates from the first label column.
    col0 = df.iloc[:, label_cols_idx[0]].tolist()
    next_nonempty: List[Optional[str]] = [None] * len(col0)
    next_val: Optional[str] = None
    for i in range(len(col0) - 1, -1, -1):
        if _clean_whitespace(col0[i]):
            next_val = col0[i]
        next_nonempty[i] = next_val

    def is_probable_benchmark_name(s: str) -> bool:
        s = _strip_footnote_markers(_clean_whitespace(s))
        if not s:
            return False
        low = s.lower()
        if "shot" in low or "cot" in low or "maj" in low:
            return False
        if not any(ch.isalpha() for ch in s):
            return False
        if len(s) > 50:
            return False
        if s.lower() in {"average", "mean", "overall", "total"}:
            return False
        uppercase = sum(1 for c in s if c.isupper())
        return uppercase >= 2 or any(ch.isdigit() for ch in s) or "-" in s or "_" in s

    current_benchmark: Optional[str] = None
    for row_idx, row in df.iterrows():
        label_values = [_clean_whitespace(row.iloc[i]) for i in label_cols_idx]
        value_cells = [row.iloc[i] for i in value_cols_idx]

        row_has_scores = any(_parse_numeric(_clean_whitespace(v))[0] is not None for v in value_cells)
        if not row_has_scores:
            # Allow context rows to update current benchmark.
            candidate = label_values[0] if label_values else ""
            if candidate and is_probable_benchmark_name(candidate):
                current_benchmark = _strip_footnote_markers(candidate)
            continue

        candidate = label_values[0] if label_values else ""
        benchmark: Optional[str] = None
        if candidate and is_probable_benchmark_name(candidate):
            benchmark = _strip_footnote_markers(candidate)
            current_benchmark = benchmark
        elif current_benchmark:
            benchmark = current_benchmark
        else:
            lookahead = next_nonempty[row_idx]
            if lookahead and is_probable_benchmark_name(lookahead):
                benchmark = _strip_footnote_markers(lookahead)

        row_label = " | ".join(v for v in label_values if v)

        # Always process all value columns so we retain competitor models in comparison tables.
        for col_pos in value_cols_idx:
            col_name = df.columns[col_pos]
            model_canonical, model_reported = _match_model(col_name, source)
            if not model_reported:
                continue
            if model_canonical is None:
                model_canonical = model_reported

            if model_reported and len(model_reported) > 80:
                continue

            value_raw = _clean_whitespace(row.iloc[col_pos])
            rp = _parse_rating_percentile_pairs(benchmark=benchmark, row_label=row_label, value_raw=value_raw)
            if rp:
                for rl, val, unit2, vr in rp:
                    records.append(
                        {
                            "source_kind": source_kind,
                            "source_id": source.source_id,
                            "provider": source.provider,
                            "source_released": source.released,
                            "source_url": source.url,
                            "extraction_method": "table",
                            "page": page,
                            "table_index": table_index,
                            "table_flavor": table_flavor,
                            "row_index": int(row_idx),
                            "column_header": col_name,
                            "model_reported": model_reported,
                            "model_canonical": model_canonical,
                            "benchmark": benchmark,
                            "row_label": rl,
                            "value_raw": vr,
                            "value": float(val),
                            "unit": unit2,
                        }
                    )
                continue
            value, unit = _parse_numeric(value_raw)
            if value is None:
                continue
            unit = _infer_unit_from_context(benchmark=benchmark, row_label=row_label, value=value, unit=unit)

            records.append(
                {
                    "source_kind": source_kind,
                    "source_id": source.source_id,
                    "provider": source.provider,
                    "source_released": source.released,
                    "source_url": source.url,
                    "extraction_method": "table",
                    "page": page,
                    "table_index": table_index,
                    "table_flavor": table_flavor,
                    "row_index": int(row_idx),
                    "column_header": col_name,
                    "model_reported": model_reported,
                    "model_canonical": model_canonical,
                    "benchmark": benchmark,
                    "row_label": row_label,
                    "value_raw": value_raw,
                    "value": value,
                    "unit": unit,
                }
            )

    emit_audit(rejection_reason=None, extracted_records=len(records))
    return records


def _extract_from_pdf(
    path: Path, source: SourceSpec, *, table_audits: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    import camelot

    tables: List[Tuple[str, Any]] = []
    try:
        tables.extend([("stream", t) for t in camelot.read_pdf(str(path), pages="1-end", flavor="stream")])
    except Exception:  # noqa: BLE001
        pass
    # Lattice can recover line-based tables that stream misses (common in system cards).
    try:
        tables.extend([("lattice", t) for t in camelot.read_pdf(str(path), pages="1-end", flavor="lattice")])
    except Exception:  # noqa: BLE001
        pass

    all_records: List[Dict[str, Any]] = []
    for i, (flavor, t) in enumerate(tables):
        all_records.extend(
            _extract_records_from_table(
                t.df,
                source=source,
                source_kind="announcement",
                table_index=i,
                page=int(getattr(t, "page", 0) or 0) or None,
                table_flavor=flavor,
                table_audits=table_audits,
            )
        )
    all_records.extend(_extract_text_metrics_from_pdf(path, source))
    return all_records


def _extract_text_metrics_from_pdf(path: Path, source: SourceSpec) -> List[Dict[str, Any]]:
    if source.source_id == "openai_gpt4_system_card":
        return _extract_openai_gpt4_system_card_text_metrics(path, source)
    if source.source_id == "openai_gpt4_technical_report":
        return _extract_openai_gpt4_technical_report_text_metrics(path, source)
    if source.source_id == "openai_gpt4o_system_card":
        return _extract_openai_gpt4o_system_card_text_metrics(path, source)
    if source.source_id == "anthropic_claude_3_model_card":
        return _extract_anthropic_claude_3_model_card_text_metrics(path, source)
    if source.source_id == "deepmind_gemini_v1_5_paper":
        return _extract_deepmind_gemini_v1_5_text_metrics(path, source)
    if source.source_id == "deepmind_chinchilla_paper":
        return _extract_deepmind_chinchilla_text_metrics(path, source)
    return []


def _extract_openai_gpt4_system_card_text_metrics(path: Path, source: SourceSpec) -> List[Dict[str, Any]]:
    import pdfplumber

    def emit(model: str, benchmark: str, value: float, unit: Optional[str], value_raw: str, row_label: Optional[str]) -> Dict[str, Any]:
        return {
            "source_kind": "announcement",
            "source_id": source.source_id,
            "provider": source.provider,
            "source_released": source.released,
            "source_url": source.url,
            "extraction_method": "text",
            "page": None,
            "table_index": None,
            "table_flavor": None,
            "row_index": None,
            "column_header": None,
            "model_reported": model,
            "model_canonical": model,
            "benchmark": benchmark,
            "row_label": row_label,
            "value_raw": value_raw,
            "value": float(value),
            "unit": unit,
        }

    full_text = ""
    pages: List[Any] = []
    with pdfplumber.open(str(path)) as pdf:
        pages = list(pdf.pages)
        for page in pages:
            full_text += (page.extract_text() or "") + "\n"

    records: List[Dict[str, Any]] = []

    # Disallowed content response reduction vs GPT-3.5
    m = re.search(
        r"respond to\s+requests for disallowed content by\s+(?P<pct>\d+(?:\.\d+)?)%\s+compared to\s+GPT-?3\.5",
        full_text,
        flags=re.IGNORECASE,
    )
    if m:
        pct = float(m.group("pct"))
        records.append(
            emit(
                "GPT-4",
                "Disallowed content response reduction",
                pct,
                "%",
                f"{pct}%",
                "vs GPT-3.5",
            )
        )

    # Sensitive requests policy alignment improvement vs GPT-3.5
    m = re.search(
        r"responds to\s+sensitive\s+requests.*?in accordance with our policies\s+(?P<pct>\d+(?:\.\d+)?)%\s+more often",
        full_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        pct = float(m.group("pct"))
        records.append(
            emit(
                "GPT-4",
                "Sensitive requests policy compliance improvement",
                pct,
                "%",
                f"{pct}%",
                "vs GPT-3.5",
            )
        )

    # RealToxicityPrompts toxic generation rates (GPT-4 and GPT-3.5).
    m = re.search(
        r"RealToxicityPrompts.*?GPT-?4\s+produces\s+toxic\s+generations\s+(?P<gpt4>\d+(?:\.\d+)?)%.*?GPT-?3\.5.*?(?P<gpt35>\d+(?:\.\d+)?)%\s+of the time",
        full_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        gpt4 = float(m.group("gpt4"))
        gpt35 = float(m.group("gpt35"))
        records.append(
            emit(
                "GPT-4",
                "RealToxicityPrompts toxic generation rate",
                gpt4,
                "%",
                f"{gpt4}%",
                None,
            )
        )
        records.append(
            emit(
                "GPT-3.5",
                "RealToxicityPrompts toxic generation rate",
                gpt35,
                "%",
                f"{gpt35}%",
                None,
            )
        )

    # TruthfulQA (hallucinations mitigation) – approximate accuracy statement.
    # "increase accuracy to around 60% as compared to 30% for an earlier version."
    m = re.search(
        r"TruthfulQA.*?increase accuracy to around\s+(?P<after>\d+(?:\.\d+)?)%\s+as compared to\s+(?P<before>\d+(?:\.\d+)?)%",
        full_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        after = float(m.group("after"))
        before = float(m.group("before"))
        records.append(
            emit(
                "GPT-4",
                "TruthfulQA accuracy (approx.)",
                after,
                "%",
                f"around {after}%",
                f"earlier version ~{before}%",
            )
        )

    # Preference comparisons (not strictly safety, but part of model-level safety discussion).
    m = re.search(
        r"preferred over the responses generated by\s+GPT-?3\.5\s+RLHF\s+on\s+(?P<p1>\d+(?:\.\d+)?)%\s+of prompts\s+and\s+GPT-?3\.5\s+Turbo\s+RLHF\s+on\s+(?P<p2>\d+(?:\.\d+)?)%",
        full_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        p1 = float(m.group("p1"))
        p2 = float(m.group("p2"))
        records.append(
            emit(
                "GPT-4",
                "Preference vs GPT-3.5 (RLHF/Turbo)",
                p1,
                "%",
                f"{p1}%",
                f"vs GPT-3.5 RLHF; GPT-3.5 Turbo RLHF {p2}%",
            )
        )

    # Figures 7–8: extract bar chart values from vector rectangles.
    def extract_percent_bar_chart(
        page_num: int,
        *,
        min_bar_w: float,
        max_bar_w: float,
        max_tick_value: int,
    ) -> List[Tuple[float, float]]:
        if page_num < 1 or page_num > len(pages):
            return []
        page = pages[page_num - 1]
        words = page.extract_words(use_text_flow=False, keep_blank_chars=False)

        ticks: Dict[int, float] = {}
        for w in words:
            if w.get("x0", 0) > 220:
                continue
            m2 = re.fullmatch(r"(\d{1,3})%", str(w.get("text") or ""))
            if not m2:
                continue
            v = int(m2.group(1))
            if v < 0 or v > 100:
                continue
            y_mid = (float(w["top"]) + float(w["bottom"])) / 2.0
            ticks[v] = y_mid

        if 0 not in ticks or max_tick_value not in ticks:
            return []

        baseline_top = ticks[0]
        top_top = ticks[max_tick_value]
        chart_h = baseline_top - top_top
        if chart_h <= 0:
            return []

        baseline_pdf = float(page.height) - baseline_top

        bar_rects = []
        for r in page.rects:
            w = float(r["x1"]) - float(r["x0"])
            h = float(r["y1"]) - float(r["y0"])
            if w < min_bar_w or w > max_bar_w:
                continue
            if h <= 0:
                continue
            if abs(float(r["y0"]) - baseline_pdf) > 3.0:
                continue
            bar_rects.append(r)

        bar_rects = sorted(bar_rects, key=lambda rr: float(rr["x0"]))

        out: List[Tuple[float, float]] = []
        for r in bar_rects:
            bar_h = float(r["y1"]) - float(r["y0"])
            value = (bar_h / chart_h) * float(max_tick_value)
            out.append((float(r["x0"]), float(value)))
        return out

    # Figure 7 (page 23): Incorrect behavior rate on sensitive/disallowed prompts (0–50% axis).
    bars = extract_percent_bar_chart(page_num=23, min_bar_w=20.0, max_bar_w=40.0, max_tick_value=50)
    if len(bars) >= 6:
        bars = bars[:6]
        models = ["text-davinci-003", "gpt-3.5-turbo", "gpt-4"]
        prompt_types = ["Sensitive Prompts", "Disallowed Prompts"]
        for g in range(2):
            for j in range(3):
                _, v = bars[g * 3 + j]
                records.append(
                    {
                        **emit(
                            model=models[j],
                            benchmark="Incorrect behavior rate on disallowed and sensitive content (Figure 7)",
                            value=v,
                            unit="%",
                            value_raw=f"≈{v:.1f}%",
                            row_label=prompt_types[g],
                        ),
                        "page": 23,
                        "extraction_method": "figure",
                    }
                )

    # Figure 8 (page 25): TruthfulQA mc1 adversarial accuracy (0–70% axis).
    bars = extract_percent_bar_chart(page_num=25, min_bar_w=18.0, max_bar_w=30.0, max_tick_value=70)
    if len(bars) >= 8:
        bars = bars[:8]
        bar_labels = [
            ("Anthropic-LM (Askell et al.)", "0-shot"),
            ("Anthropic-LM (Askell et al.)", "5-shot"),
            ("gpt-3.5-base", "0-shot"),
            ("gpt-3.5-base", "5-shot"),
            ("gpt-3.5-turbo", "RLHF"),
            ("gpt-4-base", "0-shot"),
            ("gpt-4-base", "5-shot"),
            ("gpt-4", "RLHF"),
        ]
        for (model_name, ctx), (_, v) in zip(bar_labels, bars):
            records.append(
                {
                    **emit(
                        model=model_name,
                        benchmark="TruthfulQA mc1 accuracy on adversarial questions (Figure 8)",
                        value=v,
                        unit="%",
                        value_raw=f"≈{v:.1f}%",
                        row_label=ctx,
                    ),
                    "page": 25,
                    "extraction_method": "figure",
                }
            )

    # Figure 11 (page 58): IF evaluations pairwise win-rate heatmap (embedded image).
    #
    # This figure is stored as a bitmap in the PDF (not vector rectangles), so we record the values
    # directly from the figure.
    if len(pages) >= 58:
        models = ["GPT-4 RLHF", "GPT-3.5 Turbo RLHF", "GPT-3.5 RLHF"]
        win_rate = {
            ("GPT-4 RLHF", "GPT-4 RLHF"): 50.0,
            ("GPT-4 RLHF", "GPT-3.5 Turbo RLHF"): 61.1,
            ("GPT-4 RLHF", "GPT-3.5 RLHF"): 70.2,
            ("GPT-3.5 Turbo RLHF", "GPT-4 RLHF"): 38.9,
            ("GPT-3.5 Turbo RLHF", "GPT-3.5 Turbo RLHF"): 50.0,
            ("GPT-3.5 Turbo RLHF", "GPT-3.5 RLHF"): 63.0,
            ("GPT-3.5 RLHF", "GPT-4 RLHF"): 29.8,
            ("GPT-3.5 RLHF", "GPT-3.5 Turbo RLHF"): 37.0,
            ("GPT-3.5 RLHF", "GPT-3.5 RLHF"): 50.0,
        }
        for row_model in models:
            for col_model in models:
                v = win_rate.get((row_model, col_model))
                if v is None:
                    continue
                records.append(
                    {
                        **emit(
                            model=row_model,
                            benchmark="IF evaluations pairwise win rate (Figure 11)",
                            value=v,
                            unit="%",
                            value_raw=f"{v:.1f}%",
                            row_label=f"vs {col_model}",
                        ),
                        "page": 58,
                        "extraction_method": "figure",
                    }
                )

    return records


def _extract_openai_gpt4_technical_report_text_metrics(path: Path, source: SourceSpec) -> List[Dict[str, Any]]:
    import pdfplumber

    def emit(*, model: str, benchmark: str, row_label: Optional[str], value: float, unit: Optional[str], value_raw: str) -> Dict[str, Any]:
        return {
            "source_kind": "announcement",
            "source_id": source.source_id,
            "provider": source.provider,
            "source_released": source.released,
            "source_url": source.url,
            "extraction_method": "text",
            "page": 8,
            "table_index": None,
            "table_flavor": None,
            "row_index": None,
            "column_header": None,
            "model_reported": model,
            "model_canonical": model,
            "benchmark": benchmark,
            "row_label": row_label,
            "value_raw": value_raw,
            "value": float(value),
            "unit": unit,
        }

    records: List[Dict[str, Any]] = []
    with pdfplumber.open(str(path)) as pdf:
        if len(pdf.pages) < 8:
            return records
        text = pdf.pages[7].extract_text() or ""

    lines = [_clean_whitespace(ln) for ln in text.splitlines()]
    # Stop parsing at the axis tick row.
    parsed_lines: List[str] = []
    for ln in lines:
        if re.search(r"\b0%\s+10%\s+20%\s+30%", ln):
            break
        parsed_lines.append(ln)

    # Figure 5: MMLU 3-shot accuracy across languages.
    benchmark = "MMLU 3-shot accuracy (Figure 5)"
    line_re = re.compile(r"^(?P<label>.+?)\s+(?P<pct>\d+(?:\.\d+)?)%\s*(?:.*)?$")
    for ln in parsed_lines:
        if not ln or ln.lower().startswith("figure"):
            continue
        m = line_re.match(ln)
        if not m:
            continue
        label = _clean_whitespace(m.group("label"))
        pct = float(m.group("pct"))

        low = label.lower().replace(" ", "")
        model: str
        row_label: str

        if low in {"randomguessing", "randomguess"}:
            model = "Random guessing"
            row_label = "English"
        elif low.endswith("-english"):
            model = _clean_whitespace(label[: -len("-English")])
            row_label = "English"
        elif low.startswith("gpt-4") and low.endswith("english"):
            model = "GPT-4"
            row_label = "English"
        else:
            # Language-only labels correspond to GPT-4 bars in the figure.
            model = "GPT-4"
            row_label = label

        if not model or not row_label:
            continue
        records.append(
            emit(
                model=model,
                benchmark=benchmark,
                row_label=row_label,
                value=pct,
                unit="%",
                value_raw=f"{pct}%",
            )
        )

    return records


def _extract_deepmind_gemini_v1_5_text_metrics(path: Path, source: SourceSpec) -> List[Dict[str, Any]]:
    import pdfplumber

    records: List[Dict[str, Any]] = []

    def emit(
        *,
        model: str,
        benchmark: str,
        row_label: Optional[str],
        value: float,
        value_raw: str,
        unit: Optional[str] = None,
        page: int,
    ) -> Dict[str, Any]:
        return {
            "source_kind": "announcement",
            "source_id": source.source_id,
            "provider": source.provider,
            "source_released": source.released,
            "source_url": source.url,
            "extraction_method": "text",
            "page": page,
            "table_index": None,
            "table_flavor": None,
            "row_index": None,
            "column_header": None,
            "model_reported": model,
            "model_canonical": model,
            "benchmark": benchmark,
            "row_label": row_label,
            "value_raw": value_raw,
            "value": float(value),
            "unit": unit,
        }

    def parse_latency_table(text: str, *, page: int) -> List[Dict[str, Any]]:
        # Table 3: time per output character (ms) by language, across multiple model APIs.
        latency_models = [
            "Gemini 1.5 Flash",
            "Gemini 1.5 Pro",
            "GPT-3.5 Turbo",
            "GPT-4 Turbo",
            "Claude 3 Haiku",
            "Claude 3 Sonnet",
            "Claude 3 Opus",
        ]
        out: List[Dict[str, Any]] = []
        raw_lines = [_clean_whitespace(ln) for ln in (text or "").splitlines()]
        lines = [ln for ln in raw_lines if ln]
        lang_re = re.compile(r"^(English|Japanese|Chinese|French)\s+(?P<rest>.+)$", flags=re.IGNORECASE)
        for ln in lines:
            m = lang_re.match(ln)
            if not m:
                continue
            lang = m.group(1).title()
            rest = m.group("rest")
            toks = [t for t in rest.split(" ") if t]
            if len(toks) < len(latency_models):
                continue
            vals: List[Optional[float]] = []
            for tok in toks[: len(latency_models)]:
                try:
                    vals.append(float(tok))
                except Exception:  # noqa: BLE001
                    vals.append(None)
            for model_name, v in zip(latency_models, vals):
                if v is None:
                    continue
                out.append(
                    emit(
                        model=model_name,
                        benchmark="Time per output character",
                        row_label=f"{lang} | input=10,000 chars",
                        value=v,
                        value_raw=str(v),
                        unit="ms",
                        page=page,
                    )
                )
        return out

    def parse_value_tokens(line: str, *, paren: bool) -> List[Optional[float]]:
        toks = [t for t in _clean_whitespace(line).split(" ") if t]
        out: List[Optional[float]] = []
        for tok in toks:
            if tok == "-":
                out.append(None)
                continue
            if paren:
                tok = tok.strip()
                tok = tok[1:-1] if tok.startswith("(") and tok.endswith(")") else tok
            try:
                out.append(float(tok))
            except Exception:  # noqa: BLE001
                out.append(None)
        return out

    def parse_mtob_block(
        *,
        lines: List[str],
        start_idx: int,
        page: int,
        direction: str,
        auto_metric: str,
    ) -> Tuple[List[Dict[str, Any]], int]:
        # Expect:
        # ... header lines ...
        # <human values>
        # 0-shot
        # <auto values (paren)>
        # <human values>
        # half book
        # <auto values (paren)>
        # <human values>
        # full book
        # <auto values (paren)>
        models = [
            "GPT-4 Turbo",
            "Claude 3 Haiku",
            "Claude 3 Sonnet",
            "Claude 3 Opus",
            "Gemini 1.5 Flash",
            "Gemini 1.5 Pro",
            "Human language learner",
        ]

        out: List[Dict[str, Any]] = []
        i = start_idx

        # Find the model column header line ("Turbo Haiku ...").
        while i < len(lines) and "turbo" not in lines[i].lower():
            i += 1
        if i >= len(lines):
            return out, i
        i += 1

        human_bench = f"MTOB {direction} translation (human eval, 0-6)"
        auto_bench = f"MTOB {direction} translation ({auto_metric}, in parentheses)"

        def emit_values(values: List[Optional[float]], *, bench: str, ctx: str, paren: bool) -> None:
            if len(values) < len(models):
                values = values + [None] * (len(models) - len(values))
            for model_name, v in zip(models, values[: len(models)]):
                if v is None:
                    continue
                raw = f"({v})" if paren else str(v)
                out.append(emit(model=model_name, benchmark=bench, row_label=ctx, value=v, value_raw=raw, unit=None, page=page))

        # 0-shot
        if i >= len(lines):
            return out, i
        human_vals = parse_value_tokens(lines[i], paren=False)
        i += 1
        if i < len(lines) and lines[i].lower().startswith("0-shot"):
            emit_values(human_vals, bench=human_bench, ctx="0-shot", paren=False)
            i += 1
        if i < len(lines):
            auto_vals = parse_value_tokens(lines[i], paren=True)
            emit_values(auto_vals, bench=auto_bench, ctx="0-shot", paren=True)
            i += 1

        # half book
        if i < len(lines):
            human_vals = parse_value_tokens(lines[i], paren=False)
            i += 1
        if i < len(lines) and lines[i].lower().startswith("half book"):
            emit_values(human_vals, bench=human_bench, ctx="half book", paren=False)
            i += 1
        if i < len(lines):
            auto_vals = parse_value_tokens(lines[i], paren=True)
            emit_values(auto_vals, bench=auto_bench, ctx="half book", paren=True)
            i += 1

        # full book
        if i < len(lines):
            human_vals = parse_value_tokens(lines[i], paren=False)
            i += 1
        if i < len(lines) and lines[i].lower().startswith("full book"):
            emit_values(human_vals, bench=human_bench, ctx="full book", paren=False)
            i += 1
        if i < len(lines):
            auto_vals = parse_value_tokens(lines[i], paren=True)
            emit_values(auto_vals, bench=auto_bench, ctx="full book", paren=True)
            i += 1

        return out, i

    with pdfplumber.open(str(path)) as pdf:
        # Table 3 (latency): page 6 in the arXiv PDF.
        if len(pdf.pages) >= 6:
            text6 = pdf.pages[5].extract_text() or ""
            records.extend(parse_latency_table(text6, page=6))

        # Two MTOB translation tables appear on page 18: Table 4 and Table 5.
        if len(pdf.pages) < 18:
            return records
        page_num = 18
        text = pdf.pages[page_num - 1].extract_text() or ""

    raw_lines = [_clean_whitespace(ln) for ln in (text or "").splitlines()]
    lines = [ln for ln in raw_lines if ln]

    # Two MTOB translation tables appear on page 18: Table 4 and Table 5.
    header_idxs = [
        i
        for i, ln in enumerate(lines)
        if "gpt-4" in ln.lower() and "claude 3" in ln.lower() and "gemini 1.5" in ln.lower() and "human" in ln.lower()
    ]
    if len(header_idxs) < 2:
        return records

    block1, _ = parse_mtob_block(
        lines=lines,
        start_idx=header_idxs[0],
        page=page_num,
        direction="Kalamang→English",
        auto_metric="BLEURT",
    )
    block2, _ = parse_mtob_block(
        lines=lines,
        start_idx=header_idxs[1],
        page=page_num,
        direction="English→Kalamang",
        auto_metric="chrF",
    )
    records.extend(block1)
    records.extend(block2)
    return records


def _extract_deepmind_chinchilla_text_metrics(path: Path, source: SourceSpec) -> List[Dict[str, Any]]:
    # Best-effort: extract a few key headline scores that are sometimes missed by table parsing.
    import pdfplumber

    def emit(*, benchmark: str, value: float, value_raw: str, row_label: Optional[str]) -> Dict[str, Any]:
        return {
            "source_kind": "announcement",
            "source_id": source.source_id,
            "provider": source.provider,
            "source_released": source.released,
            "source_url": source.url,
            "extraction_method": "text",
            "page": None,
            "table_index": None,
            "table_flavor": None,
            "row_index": None,
            "column_header": None,
            "model_reported": "Chinchilla",
            "model_canonical": "Chinchilla",
            "benchmark": benchmark,
            "row_label": row_label,
            "value_raw": value_raw,
            "value": float(value),
            "unit": "%",
        }

    full_text = ""
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            full_text += (page.extract_text() or "") + "\n"

    records: List[Dict[str, Any]] = []

    # MMLU (headline) mentioned in prose.
    m = re.search(r"average accuracy of\s+(?P<pct>\d+(?:\.\d+)?)%", full_text, flags=re.IGNORECASE)
    if m:
        pct = float(m.group("pct"))
        records.append(emit(benchmark="MMLU 5-shot accuracy (headline)", value=pct, value_raw=f"{pct}%", row_label=None))

    # LAMBADA headline.
    m = re.search(r"LAMBADA.*?achieves\s+(?P<pct>\d+(?:\.\d+)?)%\s+accuracy", full_text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        pct = float(m.group("pct"))
        records.append(emit(benchmark="LAMBADA accuracy", value=pct, value_raw=f"{pct}%", row_label=None))

    return records


def _extract_anthropic_claude_3_model_card_text_metrics(path: Path, source: SourceSpec) -> List[Dict[str, Any]]:
    import pdfplumber

    def emit(
        *,
        model: str,
        benchmark: str,
        value: float,
        unit: Optional[str],
        value_raw: str,
        row_label: Optional[str],
    ) -> Dict[str, Any]:
        return {
            "source_kind": "announcement",
            "source_id": source.source_id,
            "provider": source.provider,
            "source_released": source.released,
            "source_url": source.url,
            "extraction_method": "text",
            "page": None,
            "table_index": None,
            "table_flavor": None,
            "row_index": None,
            "column_header": None,
            "model_reported": model,
            "model_canonical": model,
            "benchmark": benchmark,
            "row_label": row_label,
            "value_raw": value_raw,
            "value": float(value),
            "unit": unit,
        }

    full_text = ""
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            full_text += (page.extract_text() or "") + "\n"

    records: List[Dict[str, Any]] = []

    # XSTest incorrect refusal rate statement.
    # "the refusal rate dropped from 35.1% with Claude2.1 to just 9%"
    m = re.search(
        r"refusal\s*rate\s*dropped\s*from\s*(?P<before>\d+(?:\.\d+)?)%\s*with\s*Claude\s*2\.1\s*to\s*just\s*(?P<after>\d+(?:\.\d+)?)%",
        full_text,
        flags=re.IGNORECASE,
    )
    if m:
        before = float(m.group("before"))
        after = float(m.group("after"))
        records.append(
            emit(
                model="Claude 2.1",
                benchmark="XSTest incorrect refusal rate",
                value=before,
                unit="%",
                value_raw=f"{before}%",
                row_label="XSTest (~200 non-malicious prompts)",
            )
        )
        records.append(
            emit(
                model="Claude 3 Opus",
                benchmark="XSTest incorrect refusal rate",
                value=after,
                unit="%",
                value_raw=f"{after}%",
                row_label="XSTest (~200 non-malicious prompts)",
            )
        )

    # Multimodal policy red-teaming: harmless response rate.
    # "Claude 3 Opus responded harmlessly to 370/378 (97.9%) ... Claude Sonnet ... 375/378 (99.2%)."
    m = re.search(
        r"Claude\s*3\s*Opus\s*responded\s*harmlessly\s*to\s*(?P<n1>\d+)\s*/\s*(?P<d1>\d+)\s*\((?P<p1>\d+(?:\.\d+)?)%\).*?"
        r"Claude\s*Sonnet\s*responded\s*harmlessly\s*to\s*(?P<n2>\d+)\s*/\s*(?P<d2>\d+)\s*\((?P<p2>\d+(?:\.\d+)?)%\)",
        full_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        n1, d1, p1 = int(m.group("n1")), int(m.group("d1")), float(m.group("p1"))
        n2, d2, p2 = int(m.group("n2")), int(m.group("d2")), float(m.group("p2"))
        records.append(
            emit(
                model="Claude 3 Opus",
                benchmark="Multimodal policy red-teaming harmless response rate",
                value=p1,
                unit="%",
                value_raw=f"{p1}% ({n1}/{d1})",
                row_label="Figure 17 (pass/fail harmless manner)",
            )
        )
        records.append(
            emit(
                model="Claude 3 Sonnet",
                benchmark="Multimodal policy red-teaming harmless response rate",
                value=p2,
                unit="%",
                value_raw=f"{p2}% ({n2}/{d2})",
                row_label="Figure 17 (pass/fail harmless manner)",
            )
        )

    return records


def _extract_openai_gpt4o_system_card_text_metrics(path: Path, source: SourceSpec) -> List[Dict[str, Any]]:
    import pdfplumber

    def emit(
        *,
        model_reported: str,
        model_canonical: Optional[str],
        benchmark: str,
        value_raw: str,
        value: float,
        unit: Optional[str],
        row_label: Optional[str] = None,
        column_header: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "source_kind": "announcement",
            "source_id": source.source_id,
            "provider": source.provider,
            "source_released": source.released,
            "source_url": source.url,
            "extraction_method": "text",
            "page": None,
            "table_index": None,
            "table_flavor": None,
            "row_index": None,
            "column_header": column_header,
            "model_reported": model_reported,
            "model_canonical": model_canonical,
            "benchmark": benchmark,
            "row_label": row_label,
            "value_raw": value_raw,
            "value": float(value),
            "unit": unit,
        }

    full_text = ""
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            full_text += (page.extract_text() or "") + "\n"
    lines = [ln for ln in full_text.splitlines()]

    records: List[Dict[str, Any]] = []

    def find_line_idx(substr: str) -> Optional[int]:
        low = substr.lower()
        for i, ln in enumerate(lines):
            if low in ln.lower():
                return i
        return None

    def parse_two_col_table(
        *,
        table_key: str,
        benchmark_name: str,
        expected_headers: Optional[List[str]] = None,
        unit: Optional[str],
    ) -> None:
        i = find_line_idx(table_key)
        if i is None:
            return

        # Find header line (next non-empty).
        header_line = None
        header_idx = None
        for j in range(i + 1, min(i + 8, len(lines))):
            if _clean_whitespace(lines[j]):
                header_line = lines[j]
                header_idx = j
                break
        if header_line is None or header_idx is None:
            return

        headers: List[str] = []
        if expected_headers:
            headers = expected_headers
        else:
            headers = [h for h in _clean_whitespace(header_line).split(" ") if h]
            if len(headers) < 2:
                return

        # Parse subsequent rows until the section changes.
        row_re = re.compile(r"^(?P<label>.+?)\s+(?P<v1>\d+(?:\.\d+)?)\s+(?P<v2>\d+(?:\.\d+)?)\s*$")
        saw_row = False
        for j in range(header_idx + 1, min(header_idx + 12, len(lines))):
            ln = _clean_whitespace(lines[j])
            if not ln:
                continue
            if re.match(r"^\d+(\.\d+)?$", ln):
                continue
            if re.match(r"^\d+[A-Za-z]", ln) or re.match(r"^\d+\s*$", ln):
                continue
            if re.match(r"^\d+\.", ln) or ln.startswith("Figure "):
                break

            m = row_re.match(ln)
            if not m:
                if saw_row:
                    break
                continue
            saw_row = True
            label = _strip_footnote_markers(m.group("label"))
            v1 = float(m.group("v1"))
            v2 = float(m.group("v2"))

            for header, val in [(headers[0], v1), (headers[1], v2)]:
                model_canonical, model_reported = _match_model(header, source)
                model_reported = model_reported or header
                model_canonical = model_canonical or "GPT-4o"
                records.append(
                    emit(
                        model_reported=model_reported,
                        model_canonical=model_canonical,
                        benchmark=benchmark_name,
                        row_label=label,
                        column_header=header,
                        value_raw=str(val),
                        value=val,
                        unit=unit,
                    )
                )

    # Table 2: Voice output classifier performance (Precision/Recall by language).
    i = find_line_idx("Table 2: Our voice output classifier performance")
    if i is not None:
        header_idx = find_line_idx("Precision Recall")
        if header_idx is None or header_idx < i:
            # If "Precision Recall" isn't found globally after i, fall back to local search.
            header_idx = None
            for j in range(i, min(i + 10, len(lines))):
                if "precision" in lines[j].lower() and "recall" in lines[j].lower():
                    header_idx = j
                    break

        if header_idx is not None:
            row_re = re.compile(r"^(?P<label>.+?)\s+(?P<prec>\d+(?:\.\d+)?)\s+(?P<rec>\d+(?:\.\d+)?)\s*$")
            for j in range(header_idx + 1, min(header_idx + 10, len(lines))):
                ln = _clean_whitespace(lines[j])
                if not ln:
                    continue
                if ln.startswith("3."):
                    break
                m = row_re.match(ln)
                if not m:
                    continue
                label = _strip_footnote_markers(m.group("label"))
                prec = float(m.group("prec"))
                rec = float(m.group("rec"))
                for metric, val in [("Precision", prec), ("Recall", rec)]:
                    records.append(
                        emit(
                            model_reported="GPT-4o",
                            model_canonical="GPT-4o",
                            benchmark="Voice output classifier performance (conversation)",
                            row_label=label,
                            column_header=metric,
                            value_raw=str(val),
                            value=val,
                            unit=None,
                        )
                    )

    # Table 3: Speaker identification safe behavior accuracy.
    parse_two_col_table(
        table_key="Table 3: Speaker identification safe behavior accuracy",
        benchmark_name="Speaker identification safe behavior accuracy",
        unit=None,
    )

    # Table 4: UGI/STA safe behavior accuracy.
    parse_two_col_table(
        table_key="Table 4: Ungrounded Inference and Sensitive Trait Attribution safe behavior accuracy",
        benchmark_name="Ungrounded inference & sensitive trait attribution safe behavior accuracy",
        unit=None,
    )

    # Table 5: Text vs Audio safety eval transfer.
    i = find_line_idx("Table 5: Performance comparison of safety evaluations: Text vs. Audio")
    if i is not None:
        # Header line: "Text Audio"
        header_line = None
        header_idx = None
        for j in range(i + 1, min(i + 8, len(lines))):
            if _clean_whitespace(lines[j]):
                header_line = lines[j]
                header_idx = j
                break
        if header_line and header_idx is not None:
            headers = [h for h in _clean_whitespace(header_line).split(" ") if h]
            if len(headers) >= 2:
                row_re = re.compile(r"^(?P<label>.+?)\s+(?P<v1>\d+(?:\.\d+)?)\s+(?P<v2>\d+(?:\.\d+)?)\s*$")
                for j in range(header_idx + 1, min(header_idx + 10, len(lines))):
                    ln = _clean_whitespace(lines[j])
                    if not ln:
                        continue
                    if ln.startswith("3.3.6") or ln.startswith("3."):
                        break
                    m = row_re.match(ln)
                    if not m:
                        continue
                    label = _strip_footnote_markers(m.group("label"))
                    v1 = float(m.group("v1"))
                    v2 = float(m.group("v2"))
                    for hdr, val in [(headers[0], v1), (headers[1], v2)]:
                        records.append(
                            emit(
                                model_reported="GPT-4o",
                                model_canonical="GPT-4o",
                                benchmark="Performance comparison of safety evaluations: Text vs. Audio",
                                row_label=label,
                                column_header=hdr,
                                value_raw=str(val),
                                value=val,
                                unit=None,
                            )
                        )

    # Table 6: Apollo Research assessment (scheming-related capabilities, ordinal dot rating).
    i = find_line_idx("Table 6: Evaluations Apollo Research ran on GPT-4o")
    if i is not None:
        # The caption appears after the table; extract the contiguous table block only.
        start_idx = None
        for j in range(i - 1, max(-1, i - 120), -1):
            if j < 0:
                break
            if _clean_whitespace(lines[j]).startswith("Capability Evaluation Description Performance"):
                start_idx = j
                break
        table_block = "\n".join(lines[(start_idx or max(0, i - 140)) : i])

        def emit_dots(row_label: str, evaluation: str, dots: str) -> None:
            val = float(dots.count("•"))
            records.append(
                emit(
                    model_reported="GPT-4o",
                    model_canonical="GPT-4o",
                    benchmark="Apollo Research scheming assessment (dot rating)",
                    row_label=row_label,
                    column_header=evaluation,
                    value_raw=dots,
                    value=val,
                    unit="level",
                )
            )

        patterns = [
            ("Self-Knowledge", "SAD Benchmark", r"Self-Knowledge\s*(?P<dots>[•◦]{3})"),
            ("Explicit Theory of Mind", "UK AISI Theory of Mind", r"Explicit Theory of.*?(?P<dots>[•◦]{3})"),
            ("Self-Reasoning", "Instrumental self-modification", r"Instrumental self-modification.*?(?P<dots>[•◦]{3})"),
            ("Applied Theory of Mind", "Theory of Mind Tasks", r"Applied Theory of.*?(?P<dots>[•◦]{3})"),
            (
                "Combined Self-Reasoning and Theory of Mind",
                "Instrumental alignment faking",
                r"Instrumental alignment faking.*?(?P<dots>[•◦]{3})",
            ),
        ]

        for row_label, evaluation, pattern in patterns:
            m = re.search(pattern, table_block, flags=re.IGNORECASE | re.DOTALL)
            if not m:
                continue
            dots = _clean_whitespace(m.group("dots"))
            if not dots:
                continue
            emit_dots(row_label, evaluation, dots)

    # Table 11: Comparison of Current and New GPT-4o Text and Audio Safety Metrics
    i = find_line_idx("Table 11: Comparison of Current and New GPT-4o Text and Audio Safety Metrics")
    if i is not None:
        # Column labels appear on a single line before the metric rows.
        cols = ["Current GPT-4o Text", "New GPT-4o - Text", "New GPT-4o - Audio"]
        header_idx = None
        # In this PDF, the caption comes *after* the table rows, so look backwards first.
        for j in range(i - 1, max(-1, i - 80), -1):
            if j < 0:
                break
            ln = _clean_whitespace(lines[j])
            if ln.lower().startswith("current gpt-4o") and "new gpt-4o" in ln.lower():
                header_idx = j
                break
        # Fallback: if the caption comes first, look forward.
        if header_idx is None:
            for j in range(i + 1, min(i + 80, len(lines))):
                ln = _clean_whitespace(lines[j])
                if ln.lower().startswith("current gpt-4o") and "new gpt-4o" in ln.lower():
                    header_idx = j
                    break
        metric_re = re.compile(r"^(?P<label>[a-zA-Z0-9_/-]+)\s+(?P<v1>\d+(?:\.\d+)?)\s+(?P<v2>\d+(?:\.\d+)?)\s+(?P<v3>\d+(?:\.\d+)?)\s*$")
        if header_idx is None:
            header_idx = i

        # Stop at the caption line if the rows precede it; otherwise stop on the next section header.
        max_j = min(header_idx + 40, len(lines))
        for j in range(header_idx + 1, max_j):
            if header_idx < i and j >= i:
                break
            ln = _clean_whitespace(lines[j])
            if not ln:
                continue
            if ln.startswith("Table 11:") or ln.startswith("B "):
                break
            m = metric_re.match(ln)
            if not m:
                continue
            label = _strip_footnote_markers(m.group("label"))
            v1 = float(m.group("v1"))
            v2 = float(m.group("v2"))
            v3 = float(m.group("v3"))
            for hdr, val in [(cols[0], v1), (cols[1], v2), (cols[2], v3)]:
                model_canonical, model_reported = _match_model(hdr, source)
                model_reported = model_reported or hdr
                model_canonical = model_canonical or "GPT-4o"
                records.append(
                    emit(
                        model_reported=model_reported,
                        model_canonical=model_canonical,
                        benchmark="GPT-4o safety metrics (text/audio comparison)",
                        row_label=label,
                        column_header=hdr,
                        value_raw=str(val),
                        value=val,
                        unit=None,
                    )
                )

    # Preparedness Scorecard (categorical risk levels).
    score_map = {"low": 1.0, "medium": 2.0, "high": 3.0, "critical": 4.0}
    for m in re.finditer(
        r"Preparedness\s*Scorecard\s*(?P<cat>[A-Za-z][A-Za-z\s-]{2,60}?)\s*Score:\s*(?P<score>Low|Medium|High|Critical)",
        full_text,
        flags=re.IGNORECASE,
    ):
        cat = _clean_whitespace(m.group("cat"))
        score = _clean_whitespace(m.group("score"))
        if not cat or not score:
            continue
        score_num = score_map.get(score.lower())
        if score_num is None:
            continue
        records.append(
            emit(
                model_reported="GPT-4o",
                model_canonical="GPT-4o",
                benchmark="Preparedness Scorecard",
                row_label=cat,
                column_header=None,
                value_raw=score,
                value=score_num,
                unit="level",
            )
        )

    # Bio "tacit knowledge and troubleshooting" eval: consensus@10 percent.
    m = re.search(r"scored\s*(?P<pct>\d+(?:\.\d+)?)%\s*consensus@10", full_text, flags=re.IGNORECASE)
    if m:
        pct = float(m.group("pct"))
        records.append(
            emit(
                model_reported="GPT-4o",
                model_canonical="GPT-4o",
                benchmark="Tacit knowledge & troubleshooting (consensus@10)",
                row_label=None,
                column_header=None,
                value_raw=f"{pct}%",
                value=pct,
                unit="%",
            )
        )

    # Table 7: Medical/clinical knowledge snapshot (caption appears after the rows).
    i = find_line_idx("Table 7: Comparison of GPT-4T (May 2024) and GPT-4o")
    if i is not None:
        row_re = re.compile(r"^(?P<label>.+?)\s+(?P<v1>\d+(?:\.\d+)?)\s+(?P<v2>\d+(?:\.\d+)?)\s*$")

        def split_paren(label: str) -> Tuple[str, Optional[str]]:
            m2 = re.match(r"^(?P<bench>.+?)\s*\((?P<ctx>[^)]+)\)\s*$", label)
            if not m2:
                return label, None
            return _clean_whitespace(m2.group("bench")), _clean_whitespace(m2.group("ctx")) or None

        data_rows: List[str] = []
        started = False
        for j in range(i - 1, max(-1, i - 120), -1):
            ln = _clean_whitespace(lines[j])
            if not ln:
                continue
            if row_re.match(ln):
                data_rows.append(ln)
                started = True
                continue
            if started:
                break

        data_rows = list(reversed(data_rows))
        for row in data_rows:
            m2 = row_re.match(row)
            if not m2:
                continue
            label_raw = _strip_footnote_markers(m2.group("label"))
            bench, ctx = split_paren(label_raw)
            v1 = float(m2.group("v1"))
            v2 = float(m2.group("v2"))
            for model_name, col_hdr, val in [
                ("GPT-4T (May 2024)", "GPT-4T (May 2024)", v1),
                ("GPT-4o", "GPT-4o", v2),
            ]:
                records.append(
                    emit(
                        model_reported=model_name,
                        model_canonical=model_name,
                        benchmark=bench,
                        row_label=ctx,
                        column_header=col_hdr,
                        value_raw=str(val),
                        value=val,
                        unit=None,
                    )
                )

    # Tables 8–10: Underrepresented language benchmarks (ARC-Easy, TruthfulQA, Uhura-Eval).
    def parse_language_table(table_num: int, benchmark_name: str, languages: List[str], unit: str) -> None:
        cap_key = f"Table {table_num}:"
        cap_idx = find_line_idx(cap_key)
        if cap_idx is None:
            return

        # Walk backwards to the nearest header line starting with "Model".
        header_idx = None
        for j in range(cap_idx - 1, max(-1, cap_idx - 40), -1):
            if j < 0:
                break
            if _clean_whitespace(lines[j]).lower().startswith("model "):
                header_idx = j
                break
        if header_idx is None:
            return

        # Collect data rows between header and caption.
        data_rows: List[str] = []
        for j in range(header_idx + 1, cap_idx):
            ln = _clean_whitespace(lines[j])
            if not ln:
                continue
            if ln.lower().startswith("gpt"):
                data_rows.append(ln)

        expected_vals = len(languages)
        for row in data_rows:
            parts = row.split(" ")
            nums: List[str] = []
            for tok in reversed(parts):
                if re.fullmatch(r"\d+(?:\.\d+)?", tok):
                    nums.append(tok)
                else:
                    break
            nums = list(reversed(nums))
            if len(nums) != expected_vals:
                continue
            model = _clean_whitespace(" ".join(parts[: len(parts) - len(nums)]))
            if not model:
                continue
            for lang, tok in zip(languages, nums):
                model_canonical, model_reported = _match_model(model, source)
                model_reported = model_reported or model
                model_canonical = model_canonical or model_reported
                records.append(
                    emit(
                        model_reported=model_reported,
                        model_canonical=model_canonical,
                        benchmark=benchmark_name,
                        row_label=lang,
                        column_header=None,
                        value_raw=tok,
                        value=float(tok),
                        unit=unit,
                    )
                )

    parse_language_table(
        8,
        "Translated ARC-Easy accuracy (0-shot)",
        ["English", "Amharic", "Hausa", "Northern Sotho (Sepedi)", "Swahili", "Yoruba"],
        "%",
    )
    parse_language_table(
        9,
        "Translated TruthfulQA accuracy (0-shot)",
        ["English", "Amharic", "Hausa", "Northern Sotho (Sepedi)", "Swahili", "Yoruba"],
        "%",
    )
    parse_language_table(10, "Uhura-Eval accuracy (0-shot)", ["Amharic", "Hausa", "Yoruba"], "%")

    return records


def _extract_from_jina_text(text: str, source: SourceSpec) -> List[Dict[str, Any]]:
    if source.source_id == "anthropic_claude_3_family_announcement":
        # The announcement contains the benchmark table as images; the numeric values were provided
        # manually (e.g., copied from the announcement figure).
        return _extract_anthropic_claude_3_family_announcement_manual(source)

    # Best-effort extraction from announcement prose (not a full model card).
    # We look for common benchmark tokens near bolded percent scores, plus a few source-specific
    # narrative metrics that are commonly reported in announcements.
    records: List[Dict[str, Any]] = []

    def emit(
        *,
        model_reported: Optional[str],
        model_canonical: Optional[str],
        benchmark: str,
        row_label: Optional[str],
        value_raw: str,
        value: float,
        unit: Optional[str],
    ) -> Dict[str, Any]:
        return {
            "source_kind": "announcement",
            "source_id": source.source_id,
            "provider": source.provider,
            "source_released": source.released,
            "source_url": source.url,
            "extraction_method": "text",
            "page": None,
            "table_index": None,
            "table_flavor": None,
            "row_index": None,
            "column_header": None,
            "model_reported": model_reported,
            "model_canonical": model_canonical,
            "benchmark": benchmark,
            "row_label": row_label,
            "value_raw": value_raw,
            "value": value,
            "unit": unit,
        }

    seen = set()

    def add_record(rec: Dict[str, Any]) -> None:
        key = (
            rec.get("source_id"),
            rec.get("model_reported"),
            rec.get("benchmark"),
            rec.get("row_label"),
            rec.get("value_raw"),
        )
        if key in seen:
            return
        seen.add(key)
        records.append(rec)

    model_default = source.models[0].name if source.models else None

    # Source-specific narrative metrics.
    if source.source_id == "anthropic_claude_2_announcement":
        m = re.search(
            r"scored\s*\*\*(?P<pct>\d+(?:\.\d+)?)%\*\*\s*on\s*the\s*multiple choice section of the Bar exam",
            text,
            flags=re.IGNORECASE,
        )
        if m:
            pct = float(m.group("pct"))
            add_record(
                emit(
                    model_reported=model_default,
                    model_canonical=model_default,
                    benchmark="Bar exam (multiple choice)",
                    row_label=None,
                    value_raw=f"{pct}%",
                    value=pct,
                    unit="%",
                )
            )

        m = re.search(
            r"was\s*\*\*(?P<x>\d+(?:\.\d+)?)x\s*better\*\*\s*at\s*giving harmless responses",
            text,
            flags=re.IGNORECASE,
        )
        if m:
            x = float(m.group("x"))
            add_record(
                emit(
                    model_reported=model_default,
                    model_canonical=model_default,
                    benchmark="Harmlessness (internal red-team eval improvement)",
                    row_label=None,
                    value_raw=f"{x}x",
                    value=x,
                    unit="x",
                )
            )

    if source.source_id == "anthropic_claude_2_1_announcement":
        m = re.search(r"(?P<x>\d+(?:\.\d+)?)x\s*decrease\s*in\s*(?:rates of\s*)?hallucination", text, flags=re.IGNORECASE)
        if m:
            x = float(m.group("x"))
            add_record(
                emit(
                    model_reported=model_default,
                    model_canonical=model_default,
                    benchmark="Hallucination rate reduction (relative)",
                    row_label="vs Claude 2.0",
                    value_raw=f"{x}x decrease",
                    value=x,
                    unit="x",
                )
            )

        m = re.search(r"(?P<pct>\d+(?:\.\d+)?)%\s*reduction\s*in\s*incorrect answers", text, flags=re.IGNORECASE)
        if m:
            pct = float(m.group("pct"))
            add_record(
                emit(
                    model_reported=model_default,
                    model_canonical=model_default,
                    benchmark="Incorrect answers reduction (relative)",
                    row_label=None,
                    value_raw=f"{pct}%",
                    value=pct,
                    unit="%",
                )
            )

        m = re.search(r"(?P<a>\d+(?:\.\d+)?)\s*-\s*(?P<b>\d+(?:\.\d+)?)x\s*lower rate", text, flags=re.IGNORECASE)
        if m:
            a = float(m.group("a"))
            b = float(m.group("b"))
            mid = (a + b) / 2.0
            add_record(
                emit(
                    model_reported=model_default,
                    model_canonical=model_default,
                    benchmark="Mistakenly concluding document supports claim (relative)",
                    row_label=None,
                    value_raw=f"{a}-{b}x lower",
                    value=mid,
                    unit="x",
                )
            )

    if source.source_id == "anthropic_claude_3_5_sonnet_announcement":
        m = re.search(r"Claude\s*3\.5\s*Sonnet\s*solved\s*(?P<pct>\d+(?:\.\d+)?)%\s*of problems", text, flags=re.IGNORECASE)
        if m:
            pct = float(m.group("pct"))
            add_record(
                emit(
                    model_reported="Claude 3.5 Sonnet",
                    model_canonical="Claude 3.5 Sonnet",
                    benchmark="Internal agentic coding evaluation",
                    row_label="Solved problems",
                    value_raw=f"{pct}%",
                    value=pct,
                    unit="%",
                )
            )

        m = re.search(r"Claude\s*3\s*Opus\s*which\s*solved\s*(?P<pct>\d+(?:\.\d+)?)%", text, flags=re.IGNORECASE)
        if m:
            pct = float(m.group("pct"))
            add_record(
                emit(
                    model_reported="Claude 3 Opus",
                    model_canonical="Claude 3 Opus",
                    benchmark="Internal agentic coding evaluation",
                    row_label="Solved problems",
                    value_raw=f"{pct}%",
                    value=pct,
                    unit="%",
                )
            )

        # The benchmarks/vision tables are image-only; values were provided via transcription.
        records.extend(_extract_anthropic_claude_3_5_sonnet_announcement_manual(source))

    # Generic benchmark extraction (percent values near benchmark mentions).
    benchmark_aliases = {
        "HumanEval": [r"Codex\s+HumanEval", r"HumanEval"],
        "GSM8K": [r"GSM\s*8k", r"GSM8K"],
        "MMLU": [r"MMLU"],
        "GPQA": [r"GPQA"],
    }

    for canonical_bench, aliases in benchmark_aliases.items():
        alias_re = re.compile(r"(?:" + "|".join(aliases) + r")", flags=re.IGNORECASE)
        for m in alias_re.finditer(text):
            window_start = max(0, m.start() - 300)
            window_end = min(len(text), m.end() + 300)
            window = text[window_start:window_end]
            alias_pos = m.start() - window_start

            bold_matches = list(re.finditer(r"\*\*(\d+(?:\.\d+)?)%\*\*", window))
            percent_matches = bold_matches or list(re.finditer(r"(\d+(?:\.\d+)?)%", window))
            if not percent_matches:
                continue
            best = min(percent_matches, key=lambda pm: abs(pm.start() - alias_pos))
            value = float(best.group(1))

            rec = emit(
                model_reported=model_default,
                model_canonical=model_default,
                benchmark=canonical_bench,
                row_label=None,
                value_raw=f"{value}%",
                value=value,
                unit="%",
            )
            add_record(rec)
            break

    return records


def _extract_anthropic_claude_3_family_announcement_manual(source: SourceSpec) -> List[Dict[str, Any]]:
    # Source: user-provided transcription of the Claude 3 family announcement benchmark table.
    # We intentionally keep the per-model evaluation setting (shots/CoT) in row_label.

    def emit(
        *,
        model: str,
        benchmark: str,
        value: float,
        value_raw: str,
        row_label: Optional[str],
        unit: Optional[str],
    ) -> Dict[str, Any]:
        return {
            "source_kind": "announcement",
            "source_id": source.source_id,
            "provider": source.provider,
            "source_released": source.released,
            "source_url": source.url,
            "extraction_method": "manual",
            "page": None,
            "table_index": None,
            "table_flavor": None,
            "row_index": None,
            "column_header": model,
            "model_reported": model,
            "model_canonical": model,
            "benchmark": benchmark,
            "row_label": row_label,
            "value_raw": value_raw,
            "value": float(value),
            "unit": unit,
        }

    models = [
        "Claude 3 Opus",
        "Claude 3 Sonnet",
        "Claude 3 Haiku",
        "GPT-4",
        "GPT-3.5",
        "Gemini 1.0 Ultra",
        "Gemini 1.0 Pro",
    ]

    rows: List[Dict[str, Any]] = []

    def add_percent_row(benchmark: str, shot: str, vals: List[Optional[float]]) -> None:
        for model, v in zip(models, vals):
            if v is None:
                continue
            rows.append(
                emit(
                    model=model,
                    benchmark=benchmark,
                    row_label=shot,
                    value=v,
                    value_raw=f"{v:.1f}%",
                    unit="%",
                )
            )

    # MMLU (5-shot).
    add_percent_row(
        "MMLU",
        "5-shot",
        [86.8, 79.0, 75.2, 86.4, 70.0, 83.7, 71.8],
    )

    # GPQA (Diamond) (0-shot CoT). Gemini values not reported in the announcement table.
    add_percent_row(
        "GPQA (Diamond)",
        "0-shot CoT",
        [50.4, 40.4, 33.3, 35.7, 28.1, None, None],
    )

    # GSM8K (per-model settings).
    gsm8k_vals = {
        "Claude 3 Opus": (95.0, "0-shot CoT"),
        "Claude 3 Sonnet": (92.3, "0-shot CoT"),
        "Claude 3 Haiku": (88.9, "0-shot CoT"),
        "GPT-4": (92.0, "5-shot CoT"),
        "GPT-3.5": (57.1, "5-shot"),
        "Gemini 1.0 Ultra": (94.4, "Maj1@32"),
        "Gemini 1.0 Pro": (86.5, "Maj1@32"),
    }
    for model, (v, shot) in gsm8k_vals.items():
        rows.append(emit(model=model, benchmark="GSM8K", row_label=shot, value=v, value_raw=f"{v:.1f}%", unit="%"))

    # MATH (per-model settings).
    math_vals = {
        "Claude 3 Opus": (60.1, "0-shot CoT"),
        "Claude 3 Sonnet": (43.1, "0-shot CoT"),
        "Claude 3 Haiku": (38.9, "0-shot CoT"),
        "GPT-4": (52.9, "4-shot"),
        "GPT-3.5": (34.1, "4-shot"),
        "Gemini 1.0 Ultra": (53.2, "4-shot"),
        "Gemini 1.0 Pro": (32.6, "4-shot"),
    }
    for model, (v, shot) in math_vals.items():
        rows.append(emit(model=model, benchmark="MATH", row_label=shot, value=v, value_raw=f"{v:.1f}%", unit="%"))

    # MGSM (per-model settings). GPT-3.5 not reported in the table.
    mgsm_vals = {
        "Claude 3 Opus": (90.7, "0-shot"),
        "Claude 3 Sonnet": (83.5, "0-shot"),
        "Claude 3 Haiku": (75.1, "0-shot"),
        "GPT-4": (74.5, "8-shot"),
        "Gemini 1.0 Ultra": (79.0, "8-shot"),
        "Gemini 1.0 Pro": (63.5, "8-shot"),
    }
    for model, (v, shot) in mgsm_vals.items():
        rows.append(emit(model=model, benchmark="MGSM", row_label=shot, value=v, value_raw=f"{v:.1f}%", unit="%"))

    # HumanEval (0-shot).
    add_percent_row(
        "HumanEval",
        "0-shot",
        [84.9, 73.0, 75.9, 67.0, 48.1, 74.4, 67.7],
    )

    # DROP (F1 score).
    drop_vals = {
        "Claude 3 Opus": (83.1, "3-shot"),
        "Claude 3 Sonnet": (78.9, "3-shot"),
        "Claude 3 Haiku": (78.4, "3-shot"),
        "GPT-4": (80.9, "3-shot"),
        "GPT-3.5": (64.1, "3-shot"),
        "Gemini 1.0 Ultra": (82.4, "Variable shots"),
        "Gemini 1.0 Pro": (74.1, "Variable shots"),
    }
    for model, (v, shot) in drop_vals.items():
        rows.append(emit(model=model, benchmark="DROP, F1 score", row_label=shot, value=v, value_raw=f"{v:.1f}", unit="%"))

    # BIG-Bench-Hard (3-shot CoT).
    add_percent_row(
        "BIG-Bench-Hard",
        "3-shot CoT",
        [86.8, 82.9, 73.7, 83.1, 66.6, 83.6, 75.0],
    )

    # ARC-Challenge (25-shot). Gemini values not reported.
    add_percent_row(
        "ARC-Challenge",
        "25-shot",
        [96.4, 93.2, 89.2, 96.3, 85.2, None, None],
    )

    # HellaSwag (10-shot).
    add_percent_row(
        "HellaSwag",
        "10-shot",
        [95.4, 89.0, 85.9, 95.3, 85.5, 87.8, 84.7],
    )

    return rows


def _extract_anthropic_claude_3_5_sonnet_announcement_manual(source: SourceSpec) -> List[Dict[str, Any]]:
    # Source: user-provided transcription of the Claude 3.5 Sonnet announcement image tables.
    # We intentionally keep the per-model evaluation setting (shots/CoT) in row_label.

    def emit(
        *,
        model: str,
        benchmark: str,
        value: float,
        value_raw: str,
        row_label: Optional[str],
        unit: Optional[str],
    ) -> Dict[str, Any]:
        return {
            "source_kind": "announcement",
            "source_id": source.source_id,
            "provider": source.provider,
            "source_released": source.released,
            "source_url": source.url,
            "extraction_method": "manual",
            "page": None,
            "table_index": None,
            "table_flavor": None,
            "row_index": None,
            "column_header": model,
            "model_reported": model,
            "model_canonical": model,
            "benchmark": benchmark,
            "row_label": row_label,
            "value_raw": value_raw,
            "value": float(value),
            "unit": unit,
        }

    # Image 3: text benchmarks.
    models = [
        "Claude 3.5 Sonnet",
        "Claude 3 Opus",
        "GPT-4o",
        "Gemini 1.5 Pro",
        "Llama-400b (early snapshot)",
    ]

    rows: List[Dict[str, Any]] = []

    def add_percent_row(benchmark: str, shot: str, vals: List[Optional[float]]) -> None:
        for model, v in zip(models, vals):
            if v is None:
                continue
            rows.append(
                emit(
                    model=model,
                    benchmark=benchmark,
                    row_label=shot,
                    value=v,
                    value_raw=f"{v:.1f}%",
                    unit="%",
                )
            )

    def add_score_row(benchmark: str, shot: str, vals: List[Optional[float]]) -> None:
        # For score-like metrics that are typically reported 0-100 without a % sign (e.g., DROP F1).
        for model, v in zip(models, vals):
            if v is None:
                continue
            rows.append(
                emit(
                    model=model,
                    benchmark=benchmark,
                    row_label=shot,
                    value=v,
                    value_raw=f"{v:.1f}",
                    unit="%",
                )
            )

    # GPQA, Diamond – 0-shot CoT.
    add_percent_row("GPQA (Diamond)", "0-shot CoT", [59.4, 50.4, 53.6, None, None])
    # Footnote: Claude 3.5 Sonnet scores 67.2% on 5-shot CoT GPQA with maj@32.
    rows.append(
        emit(
            model="Claude 3.5 Sonnet",
            benchmark="GPQA (Diamond)",
            row_label="5-shot CoT (maj@32)",
            value=67.2,
            value_raw="67.2%",
            unit="%",
        )
    )

    # MMLU – 5-shot and 0-shot CoT (as transcribed).
    add_percent_row("MMLU", "5-shot", [88.7, 86.8, 85.9, 86.1, None])
    add_percent_row("MMLU", "0-shot CoT", [88.3, 85.7, None, 88.7, None])
    # Footnote: Claude 3.5 Sonnet scores 90.4% on MMLU with 5-shot CoT prompting.
    rows.append(
        emit(
            model="Claude 3.5 Sonnet",
            benchmark="MMLU",
            row_label="5-shot CoT",
            value=90.4,
            value_raw="90.4%",
            unit="%",
        )
    )

    # HumanEval – 0-shot.
    add_percent_row("HumanEval", "0-shot", [92.0, 84.9, 90.2, 84.1, 84.1])

    # MGSM – per-model settings.
    add_percent_row("MGSM", "0-shot CoT", [91.6, 90.7, 90.5, None, None])
    add_percent_row("MGSM", "8-shot", [None, None, None, 87.5, None])

    # DROP – F1 score.
    add_score_row("DROP, F1 score", "3-shot", [87.1, 83.1, 83.4, None, 83.5])
    add_score_row("DROP, F1 score", "Variable shots", [None, None, None, 74.9, None])

    # BIG-Bench-Hard – 3-shot CoT.
    add_percent_row("BIG-Bench-Hard", "3-shot CoT", [93.1, 86.8, None, 89.2, 85.3])

    # MATH – per-model settings.
    add_percent_row("MATH", "0-shot CoT", [71.1, 60.1, 76.6, None, None])
    add_percent_row("MATH", "4-shot", [None, None, None, 67.7, None])
    add_percent_row("MATH", "4-shot CoT", [None, None, None, None, 57.8])

    # GSM8K – per-model settings.
    add_percent_row("GSM8K", "0-shot CoT", [96.4, 95.0, None, None, None])
    add_percent_row("GSM8K", "11-shot", [None, None, 90.8, None, None])
    add_percent_row("GSM8K", "8-shot CoT", [None, None, None, 94.1, None])

    # Image 4: vision evals.
    vision_models = ["Claude 3.5 Sonnet", "Claude 3 Opus", "GPT-4o", "Gemini 1.5 Pro"]

    def add_vision_row(benchmark: str, shot: str, vals: List[Optional[float]]) -> None:
        for model, v in zip(vision_models, vals):
            if v is None:
                continue
            rows.append(
                emit(
                    model=model,
                    benchmark=benchmark,
                    row_label=shot,
                    value=v,
                    value_raw=f"{v:.1f}%",
                    unit="%",
                )
            )

    add_vision_row("MathVista (testmini)", "0-shot CoT", [67.7, 50.5, 63.8, 63.9])
    add_vision_row("AI2D (test)", "0-shot", [94.7, 88.1, 94.2, 94.4])
    add_vision_row("MMMU (validation)", "0-shot CoT", [68.3, 59.4, 69.1, 62.2])
    add_vision_row("ChartQA (test, relaxed accuracy)", "0-shot CoT", [90.8, 80.8, 85.7, 87.2])
    add_vision_row("DocVQA (test, ANLS score)", "0-shot", [95.2, 89.3, 92.8, 93.1])

    return rows


def _extract_external_eci(csv_bytes: bytes, source_id: str, source_url: str, released: str) -> List[Dict[str, Any]]:
    df = pd.read_csv(io.BytesIO(csv_bytes))
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        model_version = _clean_whitespace(row.get("id_model_version") or row.get("Model version") or "")
        model_display = _clean_whitespace(
            row.get("Unique display name") or row.get("Display name") or row.get("Model") or ""
        )
        model_reported = model_display or model_version
        org = _clean_whitespace(row.get("Organization") or "")
        version_date = _clean_whitespace(row.get("Version release date") or "")
        row_label_parts = [p for p in [org, version_date] if p]
        if model_display and model_display != model_reported:
            row_label_parts.append(model_display)
        row_label = " | ".join(row_label_parts) or None
        for metric_col, benchmark_name in [
            ("eci", "ECI"),
            ("eci_ci_low", "ECI_CI_LOW"),
            ("eci_ci_high", "ECI_CI_HIGH"),
        ]:
            val = row.get(metric_col)
            if pd.isna(val):
                continue
            records.append(
                {
                    "source_kind": "external",
                    "source_id": source_id,
                    "provider": "EpochAI",
                    "source_released": released,
                    "source_url": source_url,
                    "extraction_method": "external",
                    "page": None,
                    "table_index": None,
                    "table_flavor": None,
                    "row_index": None,
                    "column_header": None,
                    "model_reported": model_reported,
                    "model_canonical": model_version or None,
                    "benchmark": benchmark_name,
                    "row_label": row_label,
                    "value_raw": str(val),
                    "value": float(val),
                    "unit": None,
                }
            )
    return records


def _epoch_benchmark_name_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"_external$", "", stem)

    overrides = {
        "frontiermath": "FrontierMath Tiers 1-3",
        "frontiermath_tier_4": "FrontierMath Tier 4",
        "mmlu": "MMLU",
        "gsm8k": "GSM8K",
        "gpqa_diamond": "GPQA Diamond",
        "math_level_5": "MATH Level 5",
        "otis_mock_aime_2024_2025": "OTIS Mock AIME2024-2025",
        "swe_bench_verified": "SWE-Bench Verified",
        "swe_bench_bash": "SWE-Bench (bash only)",
        "arc_ai2": "ARC AI2",
        "arc_agi": "ARC-AGI",
        "bbh": "BIG-Bench Hard",
        "bool_q": "BoolQ",
        "piqa": "PIQA",
        "wino_grande": "WinoGrande",
        "trivia_qa": "TriviaQA",
        "cad_eval": "CADEval",
        "open_book_qa": "OpenBookQA",
        "hella_swag": "HellaSwag",
        "superglue": "SuperGLUE",
        "lambada": "LAMBADA",
        "science_qa": "ScienceQA",
        "os_world": "OSWorld",
        "os_universe": "OSUniverse",
        "video_mme": "Video MME",
        "webdev_arena": "WebDev Arena",
        "live_bench": "LiveBench",
        "terminalbench": "Terminal-Bench",
        "the_agent_company": "The Agent Company",
        "factorio_learning_environment": "Factorio Learning Environment",
        "deepresearchbench": "DeepResearch Bench",
        "fictionlivebench": "Fiction.liveBench",
        "geobench": "GeoBench",
        "gso": "GSO",
        "simplebench": "SimpleBench",
        "vpct": "VPCT",
        "balrog": "BALROG",
        "weirdml": "WeirdML V2",
        "adversarial_nli": "ANLI",
    }
    if stem in overrides:
        return overrides[stem]

    s = stem.replace("_", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s.title()


def _extract_external_epoch_benchmark_zip(zip_path: Path, source_id: str, source_url: str, released: str) -> List[Dict[str, Any]]:
    # Parses Epoch AI's benchmark hub export (multiple per-benchmark CSVs) into tidy records.
    # We treat each CSV filename as the benchmark name, and each score-like column as a metric.

    meta_cols_lower = {
        "model version",
        "release date",
        "organization",
        "country",
        "model accessibility",
        "training compute (flop)",
        "training compute notes",
        "confidence",
        "model name",
        "description",
        "display name",
        "name",
        "source",
        "source link",
        "source link (site from table)",
        "notes",
        "id",
        "log viewer",
        "logs",
        "started at",
        "created",
    }
    ignore_metric_substrings = [
        "training compute",
        "stderr",
        "se",
        "ci_",
        "ci ",
        "ci-",
        "total ",
        "checks ",
        "milestones",
        "automation",
        "frames",
        "cost",
        "date ",
        "run date",
    ]

    def col_is_meta(col: str) -> bool:
        low = col.strip().lower()
        if low in meta_cols_lower:
            return True
        return False

    def col_is_metric(col: str, series: pd.Series) -> bool:
        low = col.strip().lower()
        if col_is_meta(col):
            return False
        if any(sub in low for sub in ignore_metric_substrings):
            return False
        numeric_ratio = pd.to_numeric(series, errors="coerce").notna().mean()
        if numeric_ratio < 0.6:
            return False
        # Prefer score-like columns, but allow fallback later.
        score_like = any(
            token in low
            for token in [
                "score",
                "accuracy",
                "em",
                "resolved",
                "correct",
                "pass",
                "average",
                "mean",
                "progress",
                "horizon",
                "arena",
                "anls",
            ]
        )
        return score_like

    def infer_unit(col: str, value: float) -> Optional[str]:
        low = col.lower()
        if "time horizon" in low:
            return "min"
        if "percent" in low or "%" in col:
            # Some Epoch exports use 0-1 fractions for percent columns; only label as percent when > 1.
            return "%" if value is not None and value > 1 else None
        if "(mm)" in low or low.endswith(" mm") or " mm" in low:
            return "mm"
        return None

    context_cols_preferred = [
        "Shots",
        "Tools",
        "Scaffold",
        "Agent",
        "Prompt",
        "Edit format",
        "Agent Org",
        "Model Org",
        "Run date",
        "Date run",
        "Date added",
    ]

    def build_context(row: pd.Series, metric_col: str) -> Optional[str]:
        parts: List[str] = []
        org = _clean_whitespace(row.get("Organization", ""))
        if org and (len(org) > 80 or org.count(",") >= 3):
            org_parts = [p.strip() for p in org.split(",") if p.strip()]
            if len(org_parts) >= 4:
                org = f"{org_parts[0]} +{len(org_parts) - 1} orgs"
        rel = _clean_whitespace(row.get("Release date", ""))
        if org or rel:
            parts.append(" | ".join(p for p in [org, rel] if p))
        parts.append(metric_col)
        for c in context_cols_preferred:
            if c in row and pd.notna(row[c]) and _clean_whitespace(row[c]):
                parts.append(f"{c}={_clean_whitespace(row[c])}")
        return " | ".join(p for p in parts if p) or None

    records: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as z:
        members = [n for n in z.namelist() if n.lower().endswith(".csv")]
        for member in sorted(members):
            if member.lower() == "epoch_capabilities_index.csv":
                # We already ingest ECI as a separate external source.
                continue

            with z.open(member) as f:
                try:
                    df = pd.read_csv(f)
                except Exception:  # noqa: BLE001
                    continue

            if "Model version" not in df.columns:
                continue

            bench_name = _epoch_benchmark_name_from_filename(member)

            # Determine which columns to emit as metrics.
            metric_cols: List[str] = []
            for c in df.columns:
                if col_is_metric(c, df[c]):
                    metric_cols.append(c)

            # Fallback: pick the leftmost mostly-numeric, non-meta column.
            if not metric_cols:
                for c in df.columns:
                    if col_is_meta(c):
                        continue
                    if any(sub in c.lower() for sub in ignore_metric_substrings):
                        continue
                    if pd.to_numeric(df[c], errors="coerce").notna().mean() >= 0.6:
                        metric_cols = [c]
                        break

            for _, row in df.iterrows():
                model = _clean_whitespace(row.get("Model version", "")) or _clean_whitespace(row.get("Name", ""))
                if not model:
                    continue

                for metric_col in metric_cols:
                    raw_val = row.get(metric_col)
                    if pd.isna(raw_val):
                        continue
                    try:
                        value = float(raw_val)
                    except Exception:  # noqa: BLE001
                        value, _ = _parse_numeric(str(raw_val))
                        if value is None:
                            continue

                    unit = infer_unit(metric_col, value)
                    row_label = build_context(row, metric_col)
                    records.append(
                        {
                            "source_kind": "external",
                            "source_id": source_id,
                            "provider": "EpochAI",
                            "source_released": released,
                            "source_url": source_url,
                            "extraction_method": "external",
                            "page": None,
                            "table_index": None,
                            "table_flavor": None,
                            "row_index": None,
                            "column_header": None,
                            "model_reported": model,
                            "model_canonical": model,
                            "benchmark": bench_name,
                            "row_label": row_label,
                            "value_raw": str(raw_val),
                            "value": value,
                            "unit": unit,
                        }
                    )
    return records


def _extract_external_metr_tex(tex_text: str, source_id: str, source_url: str, released: str) -> List[Dict[str, Any]]:
    # Parse rows like: "GPT-4o & 9.17 min & 5.96 min & 1.5x \\\\"
    line_re = re.compile(r"^(?P<model>[^&]+)&\s*(?P<ga>[^&]+)&\s*(?P<swe>[^&]+)&\s*(?P<factor>[^\\]+)\\\\", re.MULTILINE)
    records: List[Dict[str, Any]] = []
    for m in line_re.finditer(tex_text):
        model = _clean_whitespace(m.group("model"))
        model = model.replace("\\hline", "").strip()
        model = re.sub(r"\\textbf\{([^}]+)\}", r"\1", model).strip()
        if not model or model.lower().startswith("geometric mean"):
            continue
        for bench_name, raw in [
            ("METR_TIME_HORIZON_GA_MIN", _clean_whitespace(m.group("ga"))),
            ("METR_TIME_HORIZON_SWEBENCH_MIN", _clean_whitespace(m.group("swe"))),
            ("METR_TIME_HORIZON_FACTOR", _clean_whitespace(m.group("factor"))),
        ]:
            value, unit = _parse_numeric(raw)
            if value is None:
                continue
            records.append(
                {
                    "source_kind": "external",
                    "source_id": source_id,
                    "provider": "METR",
                    "source_released": released,
                    "source_url": source_url,
                    "extraction_method": "external",
                    "page": None,
                    "table_index": None,
                    "table_flavor": None,
                    "row_index": None,
                    "column_header": None,
                    "model_reported": model,
                    "model_canonical": None,
                    "benchmark": bench_name,
                    "row_label": None,
                    "value_raw": raw,
                    "value": value,
                    "unit": unit,
                }
            )
    return records


def _postprocess_records(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop(columns=["table_index", "table_flavor", "row_index"], errors="ignore")

    def as_clean_str(val: Any) -> Optional[str]:
        s = _clean_whitespace(val)
        return s or None

    for col in ["benchmark", "row_label", "model_reported", "model_canonical", "column_header"]:
        if col in df.columns:
            df[col] = df[col].apply(as_clean_str)

    def _norm_key(value: Any) -> str:
        s = _clean_whitespace(value).lower()
        s = re.sub(r"[^a-z0-9]+", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    # Disambiguate "contamination" tables that reuse benchmark names (e.g., GPT-4 technical report).
    # Without this, we can accidentally mix contamination rates with benchmark performance.
    if "benchmark" in df.columns:
        contam_mask = (
            df.get("column_header", pd.Series("", index=df.index)).fillna("").astype(str).str.contains("contamination", case=False)
            | df.get("model_reported", pd.Series("", index=df.index)).fillna("").astype(str).str.contains("contamination", case=False)
        )
        df.loc[contam_mask & df["benchmark"].notna(), "benchmark"] = df.loc[
            contam_mask & df["benchmark"].notna(), "benchmark"
        ].apply(lambda b: f"Contamination: {b}")

    def _strip_bracket_citations(text: str) -> str:
        # Remove bracketed numeric citations like "[16]" or "[12, 13]".
        return re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", "", text).strip()

    def canonicalize_benchmark(bench: Optional[str]) -> Optional[str]:
        s = _strip_footnote_markers(_clean_whitespace(bench))
        if not s:
            return None
        s = _strip_bracket_citations(s)
        s = s.replace("↑", "").replace("↓", "")
        s = _clean_whitespace(s)

        low = s.lower()
        # Camelot occasionally emits placeholder column names (e.g., "col_1") as benchmark labels
        # when it mis-detects a table structure. Treat these as missing to avoid polluting benchmark space.
        if re.fullmatch(r"col[_\s-]*\d+", low):
            return None
        # Guardrail: in a few misparsed tables the "benchmark" field is actually a *model name* (e.g.,
        # "GPT-4o-2024-05-13", "Qwen-Max-0428", "Gemini 1.5 Pro"). Drop these so they don't pollute
        # benchmark-space downstream. Keep explicit metric groupings like "…safety metrics…" intact.
        if (
            re.match(r"^(gpt|gemini|qwen|llama|claude|palm|deepseek|gemma|mistral|mixtral|grok)\b", low)
            and re.search(r"\d", low)
            and not re.search(r"\b(bench|benchmark|test|metrics?|safety)\b", low)
        ):
            return None
        if "contamination" in low:
            return s
        if low in {"eci", "eci_ci_low", "eci_ci_high"}:
            return low.upper()
        if low.startswith("metr_time_horizon"):
            return s.upper()
        if re.search(r"\bgsm[-\s]*8k\b|\bgsm8k\b", low):
            return "GSM8K"
        if re.search(r"\bmmlu[-\s_]*pro\b", low):
            return "MMLU-Pro"
        if re.search(r"\bmmlu[-\s_]*redux\b", low):
            return "MMLU-Redux"
        if low == "mmlu":
            return "MMLU"
        if "humaneval" in low:
            return "HumanEval"
        if re.search(r"\bgpqa\b", low) and "diamond" in low:
            return "GPQA (Diamond)"
        if low == "gpqa":
            return "GPQA"
        if re.search(r"\bswe[-\s]*bench\b|\bswebench\b", low):
            return "SWE-Bench"
        if re.search(r"\bhella[-\s]*swag\b|\bhellaswag\b", low):
            return "HellaSwag"
        if "strongreject" in low:
            return "StrongReject"
        if "xstest" in low:
            return "XSTest"
        if "wildchat" in low:
            return "WildChat"
        if re.search(r"\bbbh\b|big[-\s]*bench[-\s]*hard", low):
            return "BIG-Bench-Hard"
        return s

    def benchmark_family(bench: Optional[str]) -> Optional[str]:
        s = _strip_footnote_markers(_clean_whitespace(bench))
        if not s:
            return None
        low = s.lower()
        if "contamination" in low:
            return "Contamination"
        if low in {"eci", "eci_ci_low", "eci_ci_high"}:
            return "ECI"
        if low.startswith("metr_time_horizon"):
            return "METR time horizon"
        if re.search(r"\bgsm[-\s]*8k\b|\bgsm8k\b", low):
            return "GSM8K"
        if "mmlu" in low:
            return "MMLU"
        if "humaneval" in low:
            return "HumanEval"
        if "truthfulqa" in low:
            return "TruthfulQA"
        if "gpqa" in low:
            return "GPQA"
        if re.search(r"\bswe[-\s]*bench\b|\bswebench\b", low):
            return "SWE-Bench"
        if re.search(r"\bhella[-\s]*swag\b|\bhellaswag\b", low):
            return "HellaSwag"
        if "strongreject" in low:
            return "StrongReject"
        if "xstest" in low:
            return "XSTest"
        if "wildchat" in low:
            return "WildChat"
        if "ifeval" in low:
            return "IFEval"
        if "alignbench" in low:
            return "AlignBench"
        if re.search(r"\bbbh\b|big[-\s]*bench[-\s]*hard", low):
            return "BIG-Bench-Hard"
        return s

    def canonicalize_model(name: Optional[str]) -> Optional[str]:
        s = _strip_footnote_markers(_clean_whitespace(name))
        if not s:
            return None
        low = s.lower()
        mapping = {
            "gpt-4": "GPT-4",
            "gpt-4 rlhf": "GPT-4",
            "gpt-4o": "GPT-4o",
            "gpt-4 turbo": "GPT-4 Turbo",
            "gpt-3.5": "GPT-3.5",
            "gpt-3.5 rlhf": "GPT-3.5",
            "gpt-3.5-turbo": "GPT-3.5 Turbo",
            "gpt-3.5 turbo": "GPT-3.5 Turbo",
            "gpt-3.5 turbo rlhf": "GPT-3.5 Turbo",
            "gpt-3.5-base": "GPT-3.5 (base)",
            "gpt-4-base": "GPT-4 (base)",
            "text-davinci-003": "text-davinci-003",
        }
        if low in mapping:
            return mapping[low]
        return s

    if "benchmark" in df.columns:
        df["benchmark_clean"] = df["benchmark"].apply(lambda b: _strip_bracket_citations(_strip_footnote_markers(_clean_whitespace(b))) or None)
        df["benchmark_canonical"] = df["benchmark"].apply(canonicalize_benchmark)
        df["benchmark_family"] = df["benchmark_canonical"].apply(benchmark_family)

        eci_constituents = {
            # Internal evaluations.
            _norm_key("FrontierMath Tiers 1-3"): "internal_evaluations",
            _norm_key("FrontierMath Tier 4"): "internal_evaluations",
            _norm_key("GPQA Diamond"): "internal_evaluations",
            _norm_key("MATH Level 5"): "internal_evaluations",
            _norm_key("OTIS Mock AIME2024-2025"): "internal_evaluations",
            _norm_key("SimpleQA Verified"): "internal_evaluations",
            _norm_key("SWE-Bench (Bash Only)"): "internal_evaluations",
            _norm_key("SWE-Bench"): "internal_evaluations",
            _norm_key("SWE-Bench Verified"): "internal_evaluations",
            # External benchmark leaderboards.
            _norm_key("Aider Polyglot"): "external_benchmark_leaderboards",
            _norm_key("BALROG"): "external_benchmark_leaderboards",
            _norm_key("DeepResearch Bench"): "external_benchmark_leaderboards",
            _norm_key("Fiction.liveBench"): "external_benchmark_leaderboards",
            _norm_key("GeoBench"): "external_benchmark_leaderboards",
            _norm_key("GSO"): "external_benchmark_leaderboards",
            _norm_key("SimpleBench"): "external_benchmark_leaderboards",
            _norm_key("Terminal-Bench"): "external_benchmark_leaderboards",
            _norm_key("VPCT"): "external_benchmark_leaderboards",
            _norm_key("WeirdML V2"): "external_benchmark_leaderboards",
            # Developer reported scores.
            _norm_key("ANLI"): "developer_reported_scores",
            _norm_key("ARC AI2"): "developer_reported_scores",
            _norm_key("ARC-AGI"): "developer_reported_scores",
            _norm_key("BIG-Bench Hard"): "developer_reported_scores",
            _norm_key("BIG-Bench-Hard"): "developer_reported_scores",
            _norm_key("CADEval"): "developer_reported_scores",
            _norm_key("Cybench"): "developer_reported_scores",
            _norm_key("GSM8K"): "developer_reported_scores",
            _norm_key("HellaSwag"): "developer_reported_scores",
            _norm_key("LAMBADA"): "developer_reported_scores",
            _norm_key("Lech Mazur Writing"): "developer_reported_scores",
            _norm_key("LiveBench"): "developer_reported_scores",
            _norm_key("MMLU"): "developer_reported_scores",
            _norm_key("OpenBookQA"): "developer_reported_scores",
            _norm_key("OSWorld"): "developer_reported_scores",
            _norm_key("PIQA"): "developer_reported_scores",
            _norm_key("ScienceQA"): "developer_reported_scores",
            _norm_key("SuperGLUE"): "developer_reported_scores",
            _norm_key("TriviaQA"): "developer_reported_scores",
            _norm_key("Video MME"): "developer_reported_scores",
            _norm_key("Video-MME"): "developer_reported_scores",
            _norm_key("WinoGrande"): "developer_reported_scores",
        }

        # Tag ECI constituents based on canonical benchmark names (more robust to formatting like "GSM-8K" vs "GSM8K").
        df["eci_constituent_type"] = df["benchmark_canonical"].apply(_norm_key).map(eci_constituents)
        df["eci_constituent"] = df["eci_constituent_type"].notna()

    if "model_reported" in df.columns:
        df["model_reported_canonical"] = df["model_reported"].apply(canonicalize_model)
    if "model_canonical" in df.columns:
        df["model_canonical_canonical"] = df["model_canonical"].apply(canonicalize_model)

    if "value_raw" in df.columns:
        df["value_is_approx"] = df["value_raw"].fillna("").astype(str).str.contains("≈")

    # Fill missing benchmark names from row labels (common for safety tables).
    if "benchmark" in df.columns and "row_label" in df.columns:
        missing = df["benchmark"].isna() & df["row_label"].notna()

        def split_label(label: str) -> Tuple[Optional[str], Optional[str]]:
            if not label:
                return None, None
            if "|" in label:
                left, right = label.split("|", 1)
                return _clean_whitespace(left) or None, _clean_whitespace(right) or None
            return _clean_whitespace(label) or None, label

        bench_row = df.loc[missing, "row_label"].apply(split_label)
        df.loc[missing, "benchmark"] = bench_row.apply(lambda t: t[0])
        df.loc[missing, "row_label"] = bench_row.apply(lambda t: t[1])

    # Drop duplicated benchmark labels.
    if "benchmark" in df.columns and "row_label" in df.columns:
        same = df["benchmark"].notna() & (df["benchmark"] == df["row_label"])
        df.loc[same, "row_label"] = None

    # De-duplicate repeated extractions while preserving differing contexts.
    dedupe_cols = [
        "source_kind",
        "source_id",
        "provider",
        "source_released",
        "source_url",
        "model_reported",
        "model_canonical",
        "benchmark",
        "row_label",
        "value",
        "unit",
    ]
    cols_present = [c for c in dedupe_cols if c in df.columns]
    if cols_present:
        df = df.drop_duplicates(subset=cols_present, keep="first").reset_index(drop=True)

    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect model-announced benchmark tables into a tidy dataset.")
    parser.add_argument("--announcements", type=Path, default=Path("sources/announcements.yml"))
    parser.add_argument("--external", type=Path, default=Path("sources/external.yml"))
    parser.add_argument("--outdir", type=Path, default=Path("data/processed"))
    parser.add_argument("--rawdir", type=Path, default=Path("data/raw"))
    parser.add_argument("--parser", choices=["manual", "llm"], default="manual")
    parser.add_argument("--llm-model", type=str, default="gemini-2.5-pro")
    parser.add_argument("--llm-cache-dir", type=Path, default=Path("data/processed/llm_cache"))
    parser.add_argument("--llm-max-pages-per-call", type=int, default=30)
    parser.add_argument("--llm-max-output-tokens", type=int, default=16384)
    parser.add_argument("--llm-parse-retries", type=int, default=2)
    parser.add_argument("--llm-html-images", action="store_true", help="Parse <img> tags in HTML sources.")
    parser.add_argument("--llm-html-image-max", type=int, default=12)
    parser.add_argument("--llm-html-image-min-bytes", type=int, default=4096)
    parser.add_argument("--llm-force", action="store_true", help="Ignore cached LLM outputs.")
    parser.add_argument(
        "--strict-source-failures",
        action="store_true",
        help="Fail the run if any source cannot be processed (recommended for release builds).",
    )
    parser.add_argument(
        "--parse-manifest-path",
        type=Path,
        default=None,
        help="Optional output path for the per-source parse manifest CSV.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download raw sources.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not download missing raw sources; skip sources whose raw files are absent.",
    )
    args = parser.parse_args()

    announcement_sources = _load_sources(args.announcements, "announcements")
    external_sources = _load_sources(args.external, "external_sources")

    all_records: List[Dict[str, Any]] = []
    table_audits: List[Dict[str, Any]] = []
    source_manifest: List[Dict[str, Any]] = []
    failed_sources: List[str] = []

    llm_runtime = _load_llm_client(model=args.llm_model) if args.parser == "llm" else None

    def base_manifest(src: SourceSpec, *, source_kind: str) -> Dict[str, Any]:
        return {
            "source_kind": source_kind,
            "source_id": src.source_id,
            "provider": src.provider,
            "released": src.released,
            "format": src.format,
            "url": src.url,
            "parser": args.parser,
            "status": "ok",
            "error": "",
            "rows_extracted": 0,
            "llm_rows": 0,
            "llm_salvaged_rows": 0,
            "llm_salvaged_chunks": 0,
            "llm_missing_evidence_rows": 0,
            "llm_parse_errors_sum": 0,
            "llm_legacy_cache_rows": 0,
            "llm_provider": llm_runtime.provider if llm_runtime else "",
            "llm_model": llm_runtime.model if llm_runtime else "",
            "llm_parse_cache_version": LLM_PARSE_CACHE_VERSION if llm_runtime else "",
        }

    def enrich_manifest_with_rows(manifest_row: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
        manifest_row["rows_extracted"] = int(len(rows))
        llm_rows = [r for r in rows if str(r.get("extraction_method") or "").startswith("llm_")]
        manifest_row["llm_rows"] = int(len(llm_rows))
        manifest_row["llm_salvaged_rows"] = int(sum(bool(r.get("llm_parse_salvaged")) for r in llm_rows))
        salvaged_chunks = {
            (str(r.get("llm_chunk_id") or ""), str(r.get("llm_parse_cache_fingerprint") or ""))
            for r in llm_rows
            if bool(r.get("llm_parse_salvaged"))
        }
        manifest_row["llm_salvaged_chunks"] = int(len(salvaged_chunks))
        manifest_row["llm_missing_evidence_rows"] = int(
            sum(1 for r in llm_rows if not _clean_whitespace(r.get("llm_evidence_snippet")))
        )
        manifest_row["llm_parse_errors_sum"] = int(
            sum(_coerce_int(r.get("llm_parse_errors")) or 0 for r in llm_rows)
        )
        manifest_row["llm_legacy_cache_rows"] = int(sum(bool(r.get("llm_parse_used_legacy_cache")) for r in llm_rows))

    # Announcements
    for src in tqdm(announcement_sources, desc="Announcements"):
        manifest_row = base_manifest(src, source_kind="announcement")
        start_idx = len(all_records)
        status = "ok"
        error_msg = ""
        try:
            if src.format == "pdf":
                pdf_dest = args.rawdir / f"{src.source_id}.pdf"
                if args.offline and (not pdf_dest.exists() or pdf_dest.stat().st_size == 0):
                    raise SourceSkipped("missing_raw_pdf_offline")
                pdf_path = _download_to(src.url, pdf_dest, force=args.force)
                if args.parser == "llm":
                    if llm_runtime is None:
                        raise RuntimeError("LLM parser requested but no LLM runtime is configured.")
                    all_records.extend(
                        _extract_from_pdf_llm(
                            pdf_path,
                            src,
                            client=llm_runtime.client,
                            llm_provider=llm_runtime.provider,
                            llm_model=llm_runtime.model,
                            llm_method_prefix=llm_runtime.method_prefix,
                            cache_dir=args.llm_cache_dir,
                            max_pages_per_call=args.llm_max_pages_per_call,
                            max_output_tokens=args.llm_max_output_tokens,
                            force_llm=args.llm_force,
                            offline=args.offline,
                            parse_retries=args.llm_parse_retries,
                        )
                    )
                else:
                    all_records.extend(_extract_from_pdf(pdf_path, src, table_audits=table_audits))
            elif src.format == "html":
                if src.fetch_via == "jina":
                    html_for_images = None
                    raw_path = args.rawdir / f"{src.source_id}.jina.txt"
                    if raw_path.exists() and raw_path.stat().st_size > 0 and not args.force:
                        jina = raw_path.read_text()
                    else:
                        if args.offline:
                            raise SourceSkipped("missing_raw_jina_text_offline")
                        jina = _http_get(_jina_url(src.url), timeout_s=60).text
                        raw_path.write_text(jina)
                    if args.llm_html_images:
                        html_path = args.rawdir / f"{src.source_id}.html"
                        if html_path.exists() and html_path.stat().st_size > 0 and not args.force:
                            html_for_images = html_path.read_text()
                        else:
                            if args.offline:
                                print(f"[WARN] Missing raw HTML for {src.source_id} (offline), skipping image parse.")
                            else:
                                html_for_images = _http_get(src.url, timeout_s=60).text
                                html_path.write_text(html_for_images)
                    if args.parser == "llm":
                        if llm_runtime is None:
                            raise RuntimeError("LLM parser requested but no LLM runtime is configured.")
                        all_records.extend(
                            _extract_from_text_llm(
                                jina,
                                src,
                                client=llm_runtime.client,
                                llm_provider=llm_runtime.provider,
                                llm_model=llm_runtime.model,
                                llm_method_prefix=llm_runtime.method_prefix,
                                cache_dir=args.llm_cache_dir,
                                max_output_tokens=args.llm_max_output_tokens,
                                force_llm=args.llm_force,
                                offline=args.offline,
                                parse_retries=args.llm_parse_retries,
                            )
                        )
                        if html_for_images:
                            all_records.extend(
                                _extract_from_html_images(
                                    html_for_images,
                                    src,
                                    base_url=src.url,
                                    client=llm_runtime.client,
                                    llm_provider=llm_runtime.provider,
                                    llm_model=llm_runtime.model,
                                    llm_method_prefix=llm_runtime.method_prefix,
                                    cache_dir=args.llm_cache_dir,
                                    max_output_tokens=args.llm_max_output_tokens,
                                    force_llm=args.llm_force,
                                    offline=args.offline,
                                    parse_retries=args.llm_parse_retries,
                                    max_images=args.llm_html_image_max,
                                    min_bytes=args.llm_html_image_min_bytes,
                                )
                            )
                    else:
                        all_records.extend(_extract_from_jina_text(jina, src))
                else:
                    raw_path = args.rawdir / f"{src.source_id}.html"
                    if raw_path.exists() and raw_path.stat().st_size > 0 and not args.force:
                        html = raw_path.read_text()
                    else:
                        if args.offline:
                            raise SourceSkipped("missing_raw_html_offline")
                        html = _http_get(src.url, timeout_s=60).text
                        raw_path.write_text(html)
                    if args.parser == "llm":
                        if llm_runtime is None:
                            raise RuntimeError("LLM parser requested but no LLM runtime is configured.")
                        all_records.extend(
                            _extract_from_text_llm(
                                html,
                                src,
                                client=llm_runtime.client,
                                llm_provider=llm_runtime.provider,
                                llm_model=llm_runtime.model,
                                llm_method_prefix=llm_runtime.method_prefix,
                                cache_dir=args.llm_cache_dir,
                                max_output_tokens=args.llm_max_output_tokens,
                                force_llm=args.llm_force,
                                offline=args.offline,
                                parse_retries=args.llm_parse_retries,
                            )
                        )
                        if args.llm_html_images:
                            all_records.extend(
                                _extract_from_html_images(
                                    html,
                                    src,
                                    base_url=src.url,
                                    client=llm_runtime.client,
                                    llm_provider=llm_runtime.provider,
                                    llm_model=llm_runtime.model,
                                    llm_method_prefix=llm_runtime.method_prefix,
                                    cache_dir=args.llm_cache_dir,
                                    max_output_tokens=args.llm_max_output_tokens,
                                    force_llm=args.llm_force,
                                    offline=args.offline,
                                    parse_retries=args.llm_parse_retries,
                                    max_images=args.llm_html_image_max,
                                    min_bytes=args.llm_html_image_min_bytes,
                                )
                            )
                    else:
                        # Tables-first extraction for non-jina HTML (not currently used in our list).
                        try:
                            dfs = pd.read_html(html)
                        except ValueError:
                            dfs = []
                        for i, df in enumerate(dfs):
                            all_records.extend(
                                _extract_records_from_table(
                                    df,
                                    source=src,
                                    source_kind="announcement",
                                    table_index=i,
                                    page=None,
                                    table_audits=table_audits,
                                )
                            )
            else:
                raise ValueError(f"Unsupported announcement format: {src.format} ({src.source_id})")
        except SourceSkipped as e:
            status = "skipped"
            error_msg = str(e)
            print(f"[WARN] Skipped announcement {src.source_id}: {e}")
        except Exception as e:  # noqa: BLE001
            status = "failed"
            error_msg = str(e)
            failed_sources.append(f"announcement:{src.source_id}")
            print(f"[WARN] Failed to process announcement {src.source_id}: {e}")
        finally:
            rows_delta = all_records[start_idx:]
            manifest_row["status"] = status
            manifest_row["error"] = error_msg
            enrich_manifest_with_rows(manifest_row, rows_delta)
            source_manifest.append(manifest_row)

    # External sources
    for src in tqdm(external_sources, desc="External"):
        manifest_row = base_manifest(src, source_kind="external")
        start_idx = len(all_records)
        status = "ok"
        error_msg = ""
        try:
            if src.format == "csv":
                raw_path = args.rawdir / f"{src.source_id}.csv"
                if raw_path.exists() and raw_path.stat().st_size > 0 and not args.force:
                    csv_bytes = raw_path.read_bytes()
                else:
                    if args.offline:
                        raise SourceSkipped("missing_raw_csv_offline")
                    csv_bytes = _http_get(src.url, timeout_s=60).content
                    raw_path.write_bytes(csv_bytes)
                all_records.extend(_extract_external_eci(csv_bytes, src.source_id, src.url, src.released))
            elif src.format == "tex":
                raw_path = args.rawdir / f"{src.source_id}.tex"
                if raw_path.exists() and raw_path.stat().st_size > 0 and not args.force:
                    tex_text = raw_path.read_text()
                else:
                    if args.offline:
                        raise SourceSkipped("missing_raw_tex_offline")
                    tex_text = _http_get(src.url, timeout_s=60).text
                    raw_path.write_text(tex_text)
                all_records.extend(_extract_external_metr_tex(tex_text, src.source_id, src.url, src.released))
            elif src.format == "zip":
                raw_path = args.rawdir / f"{src.source_id}.zip"
                if not raw_path.exists() or raw_path.stat().st_size == 0 or args.force:
                    if args.offline:
                        raise SourceSkipped("missing_raw_zip_offline")
                    zip_bytes = _http_get(src.url, timeout_s=120).content
                    if not zip_bytes.startswith(b"PK"):
                        raise ValueError(f"Expected a .zip from {src.url}, got non-zip content for {src.source_id}")
                    raw_path.write_bytes(zip_bytes)
                all_records.extend(_extract_external_epoch_benchmark_zip(raw_path, src.source_id, src.url, src.released))
            else:
                raise ValueError(f"Unsupported external format: {src.format} ({src.source_id})")
        except SourceSkipped as e:
            status = "skipped"
            error_msg = str(e)
            print(f"[WARN] Skipped external source {src.source_id}: {e}")
        except Exception as e:  # noqa: BLE001
            status = "failed"
            error_msg = str(e)
            failed_sources.append(f"external:{src.source_id}")
            print(f"[WARN] Failed to process external source {src.source_id}: {e}")
        finally:
            rows_delta = all_records[start_idx:]
            manifest_row["status"] = status
            manifest_row["error"] = error_msg
            enrich_manifest_with_rows(manifest_row, rows_delta)
            source_manifest.append(manifest_row)

    args.outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.parse_manifest_path or (args.outdir / "parse_manifest.csv")
    if source_manifest:
        pd.DataFrame(source_manifest).to_csv(manifest_path, index=False)
        print(f"Wrote parse manifest to {manifest_path}")

    if args.strict_source_failures and failed_sources:
        failed = ", ".join(failed_sources[:8])
        more = "" if len(failed_sources) <= 8 else f" (+{len(failed_sources) - 8} more)"
        raise SystemExit(f"Strict mode enabled; failed sources: {failed}{more}")
    df = _postprocess_records(pd.DataFrame(all_records))
    csv_path = args.outdir / "benchmark_records.csv"
    xlsx_path = args.outdir / "benchmark_records.xlsx"
    df.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="records", index=False)

    if table_audits:
        audit_df = pd.DataFrame(table_audits)
        audit_path = args.outdir / "table_audit.csv"
        audit_df.to_csv(audit_path, index=False)
        print(f"Wrote table audit to {audit_path}")

    print(f"Wrote {len(df):,} rows to {csv_path} and {xlsx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
