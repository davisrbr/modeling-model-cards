#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

try:
    from scripts.llm_gemini import GeminiClient, GeminiConfig
    from scripts.llm_openai import OpenAIClient, OpenAIConfig
    from scripts.llm_prompts import build_join_prompt
except ModuleNotFoundError:  # pragma: no cover
    from llm_gemini import GeminiClient, GeminiConfig
    from llm_openai import OpenAIClient, OpenAIConfig
    from llm_prompts import build_join_prompt


JOIN_BENCH_COL = "benchmark_join_input"
JOIN_ROW_LABEL_COL = "row_label_join_input"
JOIN_UNIT_COL = "unit"
JOIN_KEY_COLS = [JOIN_BENCH_COL, JOIN_ROW_LABEL_COL, JOIN_UNIT_COL]
TOKEN_EST_CHARS_PER_TOKEN = 4
OUTPUT_TOKEN_BUFFER = 128
JOIN_CACHE_VERSION = "v2"


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:  # noqa: BLE001
        pass
    return str(value).strip()


def _norm_key(value: str) -> str:
    return " ".join(str(value or "").strip().split())


def _load_existing_map(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def text_part(text: str) -> dict[str, Any]:
    return {"text": text}


def _load_llm_client(*, model: str) -> Any:
    model_key = (model or "").lower()
    if model_key.startswith(("gpt", "o")):
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise SystemExit("Missing OPENAI_API_KEY environment variable for OpenAI LLM join.")
        return OpenAIClient(OpenAIConfig(api_key=api_key, model=model))

    api_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable for Gemini LLM join.")
    return GeminiClient(GeminiConfig(api_key=api_key, model=model))


def _pick_join_cols(df: pd.DataFrame) -> tuple[str, Optional[str]]:
    bench_col = None
    for cand in ["benchmark_llm", "benchmark_canonical", "benchmark"]:
        if cand in df.columns:
            bench_col = cand
            break
    if bench_col is None:
        raise ValueError("Input missing benchmark columns (expected benchmark_llm/benchmark_canonical/benchmark).")

    row_label_col = None
    for cand in ["row_label_llm", "row_label"]:
        if cand in df.columns:
            row_label_col = cand
            break

    return bench_col, row_label_col


def _prepare_join_inputs(df: pd.DataFrame) -> pd.DataFrame:
    bench_col, row_label_col = _pick_join_cols(df)
    working = df.copy()
    working[JOIN_BENCH_COL] = working[bench_col].map(_clean_text)
    if row_label_col:
        working[JOIN_ROW_LABEL_COL] = working[row_label_col].map(_clean_text)
    else:
        working[JOIN_ROW_LABEL_COL] = ""
    if JOIN_UNIT_COL not in working.columns:
        working[JOIN_UNIT_COL] = ""
    working[JOIN_UNIT_COL] = working[JOIN_UNIT_COL].map(_clean_text)
    return working


def _normalize_existing_map(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    fixed = df.copy()
    if JOIN_BENCH_COL not in fixed.columns:
        for cand in ["benchmark_join_input", "benchmark_canonical", "benchmark"]:
            if cand in fixed.columns:
                fixed[JOIN_BENCH_COL] = fixed[cand].map(_clean_text)
                break
        if JOIN_BENCH_COL not in fixed.columns:
            fixed[JOIN_BENCH_COL] = ""
    if JOIN_ROW_LABEL_COL not in fixed.columns:
        if "row_label" in fixed.columns:
            fixed[JOIN_ROW_LABEL_COL] = fixed["row_label"].map(_clean_text)
        else:
            fixed[JOIN_ROW_LABEL_COL] = ""
    if JOIN_UNIT_COL not in fixed.columns:
        fixed[JOIN_UNIT_COL] = ""
    for col in JOIN_KEY_COLS:
        fixed[col] = fixed[col].map(_clean_text)
    return fixed


def _build_items(df: pd.DataFrame) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        items.append(
            {
                "id": str(idx),
                "benchmark": _clean_text(row.get(JOIN_BENCH_COL)),
                "row_label": _clean_text(row.get(JOIN_ROW_LABEL_COL)),
                "unit": _clean_text(row.get(JOIN_UNIT_COL)),
            }
        )
    return items


def _apply_normalization(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["dataset_base", "dataset_variant", "elicitation_type", "metric", "dataset_key", "eval_key"]:
        if col in df.columns:
            df[col] = df[col].map(_norm_key)
    return df


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / TOKEN_EST_CHARS_PER_TOKEN))


def _estimate_output_tokens(item: Dict[str, Any]) -> int:
    bench = _clean_text(item.get("benchmark")) or "Unknown"
    sample = {
        "id": _clean_text(item.get("id")),
        "dataset_base": bench,
        "dataset_variant": None,
        "elicitation_type": "unknown",
        "elicitation_shots": None,
        "metric": None,
        "dataset_key": bench,
        "eval_key": bench,
    }
    return _estimate_tokens(json.dumps(sample, ensure_ascii=True))


def _batch_items(
    items: List[Dict[str, Any]],
    *,
    prompt: str,
    max_output_tokens: int,
    batch_size: int,
    token_threshold: int,
) -> Iterable[List[Dict[str, Any]]]:
    if token_threshold <= 0:
        input_budget = None
    else:
        input_budget = token_threshold - max_output_tokens - OUTPUT_TOKEN_BUFFER
        if input_budget < 1:
            raise ValueError(
                "token-threshold too small for max-output-tokens; "
                "increase --token-threshold or lower --max-output-tokens."
            )

    output_budget = max(1, max_output_tokens - OUTPUT_TOKEN_BUFFER)
    overhead_tokens = _estimate_tokens('{"items":[]}')
    output_overhead = _estimate_tokens('{"mappings":[]}')
    prompt_tokens = _estimate_tokens(prompt)

    batch: List[Dict[str, Any]] = []
    batch_tokens = prompt_tokens + overhead_tokens
    batch_output_tokens = output_overhead

    for item in items:
        item_tokens = _estimate_tokens(json.dumps(item, ensure_ascii=True))
        item_output_tokens = _estimate_output_tokens(item)
        if batch and (
            (input_budget is not None and (batch_tokens + item_tokens) > input_budget)
            or (batch_output_tokens + item_output_tokens) > output_budget
        ):
            yield batch
            batch = []
            batch_tokens = prompt_tokens + overhead_tokens
            batch_output_tokens = output_overhead
        batch.append(item)
        batch_tokens += item_tokens
        batch_output_tokens += item_output_tokens
        if batch_size and len(batch) >= batch_size:
            yield batch
            batch = []
            batch_tokens = prompt_tokens + overhead_tokens
            batch_output_tokens = output_overhead

    if batch:
        yield batch


def _cache_path_for_items(cache_dir: Path, *, items: List[Dict[str, Any]], prompt: str, model: str) -> Path:
    payload = json.dumps(
        {"version": JOIN_CACHE_VERSION, "model": model, "prompt": prompt, "items": items},
        ensure_ascii=True,
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"batch_{digest}.json"


def _write_cache(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2))


def _merge_maps(existing: pd.DataFrame, new_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    if not new_rows:
        return existing
    new_map = pd.DataFrame(new_rows)
    out_map = pd.concat([existing, new_map], ignore_index=True) if not existing.empty else new_map
    for col in JOIN_KEY_COLS:
        if col in out_map.columns:
            out_map[col] = out_map[col].map(_clean_text)
    out_map = _apply_normalization(out_map)
    return out_map.drop_duplicates(subset=JOIN_KEY_COLS, keep="last")


def _write_map(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _apply_join_map(df: pd.DataFrame, out_map: pd.DataFrame) -> pd.DataFrame:
    merged = df.merge(out_map, on=JOIN_KEY_COLS, how="left")
    merged = merged.rename(
        columns={
            "dataset_key": "benchmark_join_llm_dataset",
            "eval_key": "benchmark_join_llm_eval",
            "elicitation_type": "llm_elicitation_type",
            "elicitation_shots": "llm_elicitation_shots",
            "metric": "llm_metric",
        }
    )
    merged["benchmark_join_llm_dataset"] = merged["benchmark_join_llm_dataset"].fillna(merged[JOIN_BENCH_COL])
    merged["benchmark_join_llm_eval"] = merged["benchmark_join_llm_eval"].fillna(merged[JOIN_BENCH_COL])
    return merged


def _run_join_iteration(
    *,
    df_map: pd.DataFrame,
    existing: pd.DataFrame,
    client: Any,
    model: str,
    prompt: str,
    cache_dir: Path,
    batch_size: int,
    max_output_tokens: int,
    token_threshold: int,
    max_retries: int,
    fallback_on_error: bool,
    map_write_every: int,
    force: bool,
    map_out: Path,
) -> pd.DataFrame:
    unique = df_map[JOIN_KEY_COLS].drop_duplicates().reset_index(drop=True)
    existing = _normalize_existing_map(existing)
    if not force and not existing.empty:
        merged = unique.merge(existing, on=JOIN_KEY_COLS, how="left", indicator=True)
        to_map = merged[merged["_merge"] == "left_only"][JOIN_KEY_COLS].reset_index(drop=True)
        mapped = existing.copy()
    else:
        to_map = unique
        mapped = pd.DataFrame()

    if to_map.empty:
        return existing if not existing.empty else mapped

    new_rows: List[Dict[str, Any]] = []
    items = _build_items(to_map)
    batches = list(
        _batch_items(
            items,
            prompt=prompt,
            max_output_tokens=max_output_tokens,
            batch_size=batch_size,
            token_threshold=token_threshold,
        )
    )
    total_batches = len(batches)
    for idx, batch in enumerate(batches, start=1):
        print(f"[JOIN] Batch {idx}/{total_batches} ({len(batch)} items)")
        cache_path = _cache_path_for_items(cache_dir, items=batch, prompt=prompt, model=model)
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
                fallback_on_error=fallback_on_error,
            )
            _write_cache(
                cache_path,
                {"mappings": mappings, "join_cache_version": JOIN_CACHE_VERSION, "model": model},
            )

        by_id = {str(m.get("id")): m for m in mappings if isinstance(m, dict)}
        for item in batch:
            mid = item["id"]
            mapped_row = by_id.get(mid, {})
            row = {
                JOIN_BENCH_COL: item.get("benchmark", ""),
                JOIN_ROW_LABEL_COL: item.get("row_label", ""),
                JOIN_UNIT_COL: item.get("unit", ""),
                "dataset_base": mapped_row.get("dataset_base"),
                "dataset_variant": mapped_row.get("dataset_variant"),
                "elicitation_type": mapped_row.get("elicitation_type"),
                "elicitation_shots": mapped_row.get("elicitation_shots"),
                "metric": mapped_row.get("metric"),
                "dataset_key": mapped_row.get("dataset_key"),
                "eval_key": mapped_row.get("eval_key"),
                "llm_join_fallback": bool(mapped_row.get("_fallback")),
            }
            new_rows.append(row)

        if map_write_every and idx % map_write_every == 0:
            mapped = _merge_maps(mapped, new_rows)
            _write_map(map_out, mapped)
            new_rows = []

    return _merge_maps(mapped, new_rows)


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
        raise ValueError("Gemini join response did not include mappings list.")
    return mappings


def _fallback_mapping(item: Dict[str, Any]) -> Dict[str, Any]:
    bench = _clean_text(item.get("benchmark")) or "Unknown"
    return {
        "id": item.get("id"),
        "dataset_base": bench,
        "dataset_variant": None,
        "elicitation_type": "unknown",
        "elicitation_shots": None,
        "metric": None,
        "dataset_key": bench,
        "eval_key": bench,
        "_fallback": True,
    }


def _run_batch_with_retry(
    *,
    client: Any,
    prompt: str,
    items: List[Dict[str, Any]],
    max_output_tokens: int,
    max_retries: int,
    fallback_on_error: bool,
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
            if fallback_on_error:
                print(f"[WARN] LLM join falling back after error: {exc}")
                return [_fallback_mapping(item) for item in items]
            if len(items) == 1:
                break

    if len(items) == 1:
        return [_fallback_mapping(items[0])]

    mid = len(items) // 2
    left = _run_batch_with_retry(
        client=client,
        prompt=prompt,
        items=items[:mid],
        max_output_tokens=max_output_tokens,
        max_retries=max_retries,
        fallback_on_error=fallback_on_error,
    )
    right = _run_batch_with_retry(
        client=client,
        prompt=prompt,
        items=items[mid:],
        max_output_tokens=max_output_tokens,
        max_retries=max_retries,
        fallback_on_error=fallback_on_error,
    )
    if last_err:
        print(f"[WARN] LLM join batch split due to error: {last_err}")
    return left + right


def main() -> int:
    ap = argparse.ArgumentParser(description="LLM join mapping for benchmark names + elicitation settings.")
    ap.add_argument("--input", type=Path, default=Path("data/processed/benchmark_records.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/benchmark_records_llm_joined.csv"))
    ap.add_argument("--map-out", type=Path, default=Path("data/processed/benchmark_join_llm_map.csv"))
    ap.add_argument("--cache-dir", type=Path, default=Path("data/processed/llm_cache/join"))
    ap.add_argument("--model", type=str, default="gemini-2.5-flash")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--map-write-every", type=int, default=1, help="Write map file every N batches.")
    ap.add_argument(
        "--token-threshold",
        type=int,
        default=0,
        help="Approximate total token budget (prompt + input + output). When set, batches are sized to fit.",
    )
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument(
        "--fallback-on-error",
        action="store_true",
        help="On JSON errors, skip retries/splits and fall back to heuristic mapping for the batch.",
    )
    ap.add_argument("--scope", choices=["all", "announcements"], default="all")
    ap.add_argument("--force", action="store_true", help="Re-run LLM join even if cache exists.")
    ap.add_argument(
        "--filter-eci",
        action="store_true",
        help="Only map rows whose benchmark matches an ECI benchmark via heuristic normalization.",
    )
    ap.add_argument(
        "--benchmark-only",
        action="store_true",
        help="Ignore row_label/unit when building join inputs (map by benchmark only).",
    )
    ap.add_argument(
        "--greedy",
        action="store_true",
        help="Iteratively normalize join inputs by feeding dataset_key back into the join input.",
    )
    ap.add_argument("--greedy-max-iters", type=int, default=3, help="Maximum greedy iterations.")
    ap.add_argument(
        "--keep-join-inputs",
        action="store_true",
        help="Keep join input columns in the output CSV.",
    )
    args = ap.parse_args()

    df = _prepare_join_inputs(pd.read_csv(args.input))
    if args.benchmark_only:
        df[JOIN_ROW_LABEL_COL] = ""
        df[JOIN_UNIT_COL] = ""
    missing = [c for c in JOIN_KEY_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"Input missing required columns: {missing}")

    def select_map_df(frame: pd.DataFrame) -> pd.DataFrame:
        if args.scope == "announcements" and "source_kind" in frame.columns:
            return frame[frame["source_kind"] == "announcement"].copy()
        return frame

    def apply_filter(frame: pd.DataFrame) -> pd.DataFrame:
        if not args.filter_eci:
            return frame
        try:
            from analysis.lib.eci import ECI_BENCHMARKS
            from analysis.lib.normalization import benchmark_join
        except Exception:  # noqa: BLE001
            import sys

            sys.path.append(str(Path(__file__).resolve().parents[1]))
            try:
                from analysis.lib.eci import ECI_BENCHMARKS
                from analysis.lib.normalization import benchmark_join
            except Exception as exc:  # noqa: BLE001
                raise SystemExit(f"Failed to import ECI benchmarks for --filter-eci: {exc}")
        bench_join = frame[JOIN_BENCH_COL].map(benchmark_join)
        return frame[bench_join.isin(ECI_BENCHMARKS)].copy()

    existing = pd.DataFrame() if args.force else _load_existing_map(args.map_out)
    prompt = build_join_prompt()
    client = _load_llm_client(model=args.model)

    max_iters = args.greedy_max_iters if args.greedy else 1
    final = None
    for iteration in range(1, max_iters + 1):
        df_map = apply_filter(select_map_df(df))
        force_iteration = args.force and iteration == 1
        out_map = _run_join_iteration(
            df_map=df_map,
            existing=existing,
            client=client,
            model=args.model,
            prompt=prompt,
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            max_output_tokens=args.max_output_tokens,
            token_threshold=args.token_threshold,
            max_retries=args.max_retries,
            fallback_on_error=args.fallback_on_error,
            map_write_every=args.map_write_every,
            force=force_iteration,
            map_out=args.map_out,
        )
        _write_map(args.map_out, out_map)

        merged = _apply_join_map(df, out_map)
        if not args.greedy:
            final = merged
            break

        prev_bench = df[JOIN_BENCH_COL].map(_norm_key)
        next_bench = (
            merged["benchmark_join_llm_dataset"]
            .fillna(df[JOIN_BENCH_COL])
            .map(_norm_key)
        )
        changed = int((prev_bench != next_bench).sum())
        unique_before = int(prev_bench.nunique(dropna=False))
        unique_after = int(next_bench.nunique(dropna=False))
        unique_inputs = int(df_map[JOIN_KEY_COLS].drop_duplicates().shape[0])
        print(
            f"[JOIN] Iter {iteration}/{max_iters}: {unique_inputs} unique inputs, "
            f"{changed} rows changed, unique {unique_before}->{unique_after}"
        )

        if changed == 0:
            final = merged
            break
        if iteration >= max_iters:
            print("[JOIN] Max greedy iterations reached; join inputs still changing.")
            final = merged
            break

        df[JOIN_BENCH_COL] = next_bench
        existing = out_map

    if final is None:
        final = merged

    if not args.keep_join_inputs:
        final = final.drop(columns=[JOIN_BENCH_COL, JOIN_ROW_LABEL_COL], errors="ignore")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(args.out, index=False)
    print(f"Wrote join map to {args.map_out} and joined records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
