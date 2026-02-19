#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

try:
    from scripts.llm_gemini import GeminiClient, GeminiConfig, text_part
    from scripts.llm_openai import OpenAIClient, OpenAIConfig
    from scripts.llm_prompts import build_normalize_prompt
    from scripts.collect_benchmarks import _clean_whitespace, _strip_footnote_markers
except ModuleNotFoundError:  # pragma: no cover
    from llm_gemini import GeminiClient, GeminiConfig, text_part
    from llm_openai import OpenAIClient, OpenAIConfig
    from llm_prompts import build_normalize_prompt
    from collect_benchmarks import _clean_whitespace, _strip_footnote_markers

NORMALIZE_CACHE_VERSION = "v2"


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:  # noqa: BLE001
        pass
    return _clean_whitespace(_strip_footnote_markers(str(value)))


def _norm_key(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _load_existing_map(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _write_cache(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2))


def _cache_path_for_batch(
    *,
    cache_dir: Path,
    kind: str,
    model: str,
    prompt: str,
    items: List[Dict[str, Any]],
) -> Path:
    payload = {
        "version": NORMALIZE_CACHE_VERSION,
        "kind": kind,
        "model": model,
        "prompt": prompt,
        "items": items,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return cache_dir / kind / f"batch_{digest}.json"


def _load_llm_client(*, model: str, timeout_s: int) -> Any:
    model_key = (model or "").lower()
    if model_key.startswith(("gpt", "o")):
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise SystemExit("Missing OPENAI_API_KEY environment variable for OpenAI normalization.")
        return OpenAIClient(OpenAIConfig(api_key=api_key, model=model, timeout_s=timeout_s))

    api_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.")
    return GeminiClient(GeminiConfig(api_key=api_key, model=model, timeout_s=timeout_s))


def _run_batch(
    *,
    client: Any,
    prompt: str,
    items: List[Dict[str, Any]],
    max_output_tokens: int,
) -> List[Dict[str, Any]]:
    payload = {"items": items}
    parts = [
        text_part(prompt),
        text_part(json.dumps(payload, ensure_ascii=True)),
    ]
    parsed, _ = client.generate_json(parts=parts, max_output_tokens=max_output_tokens)
    mappings = parsed.get("mappings") or []
    if not isinstance(mappings, list):
        raise ValueError("Gemini normalize response did not include mappings list.")
    return mappings


def _fallback_mapping(item: Dict[str, Any], *, kind: str) -> Dict[str, Any]:
    text = _clean_text(item.get("text"))
    return {"id": item.get("id"), "normalized": text or None, "_fallback": True}


def _run_batch_with_retry(
    *,
    client: Any,
    prompt: str,
    items: List[Dict[str, Any]],
    max_output_tokens: int,
    max_retries: int,
    kind: str,
) -> List[Dict[str, Any]]:
    last_err: Optional[Exception] = None
    for _ in range(max_retries + 1):
        try:
            return _run_batch(
                client=client,
                prompt=prompt,
                items=items,
                max_output_tokens=max_output_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if len(items) == 1:
                break

    if len(items) == 1:
        return [_fallback_mapping(items[0], kind=kind)]

    mid = len(items) // 2
    left = _run_batch_with_retry(
        client=client,
        prompt=prompt,
        items=items[:mid],
        max_output_tokens=max_output_tokens,
        max_retries=max_retries,
        kind=kind,
    )
    right = _run_batch_with_retry(
        client=client,
        prompt=prompt,
        items=items[mid:],
        max_output_tokens=max_output_tokens,
        max_retries=max_retries,
        kind=kind,
    )
    if last_err:
        print(f"[WARN] LLM normalize batch split due to error: {last_err}")
    return left + right


def _build_items(df: pd.DataFrame, *, kind: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        items.append({"id": str(idx), "text": _clean_text(row.get("text"))})
    return items


def _run_kind(
    *,
    kind: str,
    client: Any,
    model: str,
    prompt: str,
    unique: pd.DataFrame,
    map_out: Path,
    cache_dir: Path,
    batch_size: int,
    max_output_tokens: int,
    max_retries: int,
    force: bool,
) -> pd.DataFrame:
    existing = _load_existing_map(map_out)
    if not existing.empty:
        for col in existing.columns:
            existing[col] = existing[col].map(_clean_text)
    if not force and not existing.empty:
        merge_cols = [c for c in unique.columns if c in existing.columns]
        if not merge_cols:
            to_map = unique
            mapped = pd.DataFrame()
        else:
            merged = unique.merge(existing, on=merge_cols, how="left", indicator=True)
            to_map = merged[merged["_merge"] == "left_only"][unique.columns].reset_index(drop=True)
            mapped = existing.copy()
    else:
        to_map = unique
        mapped = pd.DataFrame()

    if to_map.empty:
        out_map = existing if not existing.empty else mapped
    else:
        new_rows: List[Dict[str, Any]] = []
        items = _build_items(to_map, kind=kind)
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            cache_path = _cache_path_for_batch(
                cache_dir=cache_dir,
                kind=kind,
                model=model,
                prompt=prompt,
                items=batch,
            )
            if cache_path.exists() and not force:
                cached = json.loads(cache_path.read_text())
                mappings = cached.get("mappings", [])
            else:
                mappings = _run_batch_with_retry(
                    client=client,
                    prompt=prompt,
                    items=batch,
                    max_output_tokens=max_output_tokens,
                    max_retries=max_retries,
                    kind=kind,
                )
                _write_cache(
                    cache_path,
                    {
                        "mappings": mappings,
                        "normalize_cache_version": NORMALIZE_CACHE_VERSION,
                        "kind": kind,
                        "model": model,
                    },
                )

            by_id = {str(m.get("id")): m for m in mappings if isinstance(m, dict)}
            for item in batch:
                mid = item["id"]
                mapping = by_id.get(mid)
                normalized = None
                if mapping and "normalized" in mapping:
                    normalized = mapping.get("normalized")
                if isinstance(normalized, str):
                    normalized = _norm_key(normalized)
                    if not normalized:
                        normalized = None
                row = to_map.loc[int(mid)].to_dict()
                row["normalized"] = normalized
                new_rows.append(row)

        out_map = pd.concat([mapped, pd.DataFrame(new_rows)], ignore_index=True)
        out_map.to_csv(map_out, index=False)
    return out_map


def _apply_map(
    df: pd.DataFrame,
    *,
    map_df: pd.DataFrame,
    key_cols: List[str],
    out_col: str,
    fallback_col: str,
) -> pd.DataFrame:
    if map_df.empty:
        df[out_col] = df[fallback_col].map(_norm_key)
        return df
    working = df.merge(map_df[key_cols + ["normalized"]], on=key_cols, how="left")
    working[out_col] = working["normalized"]
    working[out_col] = working[out_col].fillna(working[fallback_col])
    working[out_col] = working[out_col].map(_norm_key)
    return working.drop(columns=["normalized"])


def _apply_text_map(
    df: pd.DataFrame,
    *,
    map_df: pd.DataFrame,
    df_col: str,
    out_col: str,
    fallback_col: str,
) -> pd.DataFrame:
    if df_col not in df.columns:
        return df
    renamed = df.rename(columns={df_col: "text"})
    renamed = _apply_map(
        renamed,
        map_df=map_df,
        key_cols=["text"],
        out_col=out_col,
        fallback_col=fallback_col if fallback_col != df_col else "text",
    )
    return renamed.rename(columns={"text": df_col})


def _dedupe_llm(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    df = df.copy()
    if "model_reported_llm" not in df.columns:
        df["model_reported_llm"] = df.get("model_reported")
    if "benchmark_llm" not in df.columns:
        df["benchmark_llm"] = df.get("benchmark")
    if "row_label_llm" not in df.columns:
        df["row_label_llm"] = df.get("row_label")

    key_cols = ["source_id", "model_reported_llm", "benchmark_llm", "value", "unit"]
    if "row_label_llm" in df.columns:
        has_label = df.groupby(key_cols)["row_label_llm"].transform(lambda s: s.notna().any())
        df = df[~(df["row_label_llm"].isna() & has_label)]

    dedupe_cols = [
        "source_kind",
        "source_id",
        "provider",
        "source_released",
        "model_reported_llm",
        "benchmark_llm",
        "row_label_llm",
        "value",
        "unit",
        "llm_metric",
    ]
    cols_present = [c for c in dedupe_cols if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=cols_present, keep="first").reset_index(drop=True)
    return df, before - len(df)


def main() -> int:
    ap = argparse.ArgumentParser(description="LLM normalization for model/benchmark/row_label strings.")
    ap.add_argument("--input", type=Path, default=Path("data/processed/benchmark_records.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/benchmark_records_llm_normalized.csv"))
    ap.add_argument("--cache-dir", type=Path, default=Path("data/processed/llm_cache/normalize"))
    ap.add_argument("--map-out-dir", type=Path, default=Path("data/processed/llm_normalize_maps"))
    ap.add_argument("--model", type=str, default="gemini-2.5-flash")
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--timeout-s", type=int, default=180)
    ap.add_argument(
        "--kinds",
        type=str,
        default="model,benchmark",
        help="Comma-separated normalization kinds: model,benchmark,row_label",
    )
    ap.add_argument("--force", action="store_true", help="Re-run LLM normalization even if cache exists.")
    ap.add_argument("--dedupe", action="store_true", help="Deduplicate after normalization.")
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.map_out_dir.mkdir(parents=True, exist_ok=True)

    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()}
    valid_kinds = {"model", "benchmark", "row_label"}
    invalid = kinds - valid_kinds
    if not kinds:
        raise SystemExit("Normalization kinds are empty.")
    if invalid:
        raise SystemExit(f"Unsupported normalization kinds: {', '.join(sorted(invalid))}")
    do_model = "model" in kinds
    do_benchmark = "benchmark" in kinds
    do_row_label = "row_label" in kinds

    df = pd.read_csv(args.input)
    for col in ["model_reported", "benchmark", "benchmark_canonical", "row_label", "unit"]:
        if col in df.columns:
            df[col] = df[col].map(_clean_text)

    if do_model:
        if "model_reported" not in df.columns:
            raise SystemExit("Missing model_reported column for normalization.")
        models_unique = pd.DataFrame(
            {"text": df["model_reported"].dropna().drop_duplicates().reset_index(drop=True)}
        )
    else:
        models_unique = pd.DataFrame()

    bench_key_col = None
    if do_benchmark or do_row_label:
        if "benchmark_canonical" in df.columns:
            bench_key_col = "benchmark_canonical"
        elif "benchmark" in df.columns:
            bench_key_col = "benchmark"
        if bench_key_col is None:
            raise SystemExit("Missing benchmark column for normalization.")

    if do_benchmark:
        bench_unique = pd.DataFrame(
            {"text": df[bench_key_col].dropna().drop_duplicates().reset_index(drop=True)}
        )
    else:
        bench_unique = pd.DataFrame()

    if do_row_label:
        if "row_label" not in df.columns:
            raise SystemExit("Missing row_label column for normalization.")
        row_label_unique = pd.DataFrame(
            {"text": df["row_label"].dropna().drop_duplicates().reset_index(drop=True)}
        )
    else:
        row_label_unique = pd.DataFrame()

    client = _load_llm_client(model=args.model, timeout_s=args.timeout_s)

    if do_model:
        model_map = _run_kind(
            kind="model",
            client=client,
            model=args.model,
            prompt=build_normalize_prompt(kind="model"),
            unique=models_unique,
            map_out=args.map_out_dir / "model_map.csv",
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            max_output_tokens=args.max_output_tokens,
            max_retries=args.max_retries,
            force=args.force,
        )
    else:
        model_map = pd.DataFrame()

    if do_benchmark:
        bench_map = _run_kind(
            kind="benchmark",
            client=client,
            model=args.model,
            prompt=build_normalize_prompt(kind="benchmark"),
            unique=bench_unique,
            map_out=args.map_out_dir / "benchmark_map.csv",
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            max_output_tokens=args.max_output_tokens,
            max_retries=args.max_retries,
            force=args.force,
        )
    else:
        bench_map = pd.DataFrame()

    if do_row_label:
        row_label_map = _run_kind(
            kind="row_label",
            client=client,
            model=args.model,
            prompt=build_normalize_prompt(kind="row_label"),
            unique=row_label_unique,
            map_out=args.map_out_dir / "row_label_map.csv",
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            max_output_tokens=args.max_output_tokens,
            max_retries=args.max_retries,
            force=args.force,
        )
    else:
        row_label_map = pd.DataFrame()

    if do_model:
        df = _apply_text_map(
            df,
            map_df=model_map,
            df_col="model_reported",
            out_col="model_reported_llm",
            fallback_col="model_reported",
        )
    else:
        if "model_reported" in df.columns:
            df["model_reported_llm"] = df["model_reported"].map(_norm_key)

    if do_benchmark and bench_key_col is not None:
        df = _apply_text_map(
            df,
            map_df=bench_map,
            df_col=bench_key_col,
            out_col="benchmark_llm",
            fallback_col=bench_key_col,
        )
    elif bench_key_col is not None:
        df["benchmark_llm"] = df[bench_key_col].map(_norm_key)

    if do_row_label:
        df = _apply_text_map(
            df,
            map_df=row_label_map,
            df_col="row_label",
            out_col="row_label_llm",
            fallback_col="row_label",
        )
    elif "row_label" in df.columns:
        df["row_label_llm"] = df["row_label"].map(_norm_key)

    deduped = df
    dropped = 0
    if args.dedupe:
        deduped, dropped = _dedupe_llm(df)

    deduped.to_csv(args.out, index=False)
    print(f"Wrote {len(deduped):,} rows to {args.out} (dropped {dropped:,} duplicates).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
