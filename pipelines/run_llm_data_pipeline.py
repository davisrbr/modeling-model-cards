#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], *, cwd: Path) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=str(cwd))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the LLM ingestion pipeline: parse docs, normalize benchmark text, "
            "join benchmark identities, and compile analysis matrices."
        )
    )
    parser.add_argument("--llm-model", default="gemini-2.5-pro")
    parser.add_argument("--outdir", default="data/processed/llm_flash_full")
    parser.add_argument("--analysis-outdir", default="data/processed/analysis")

    parser.add_argument("--scope", choices=["announcements", "all"], default="announcements")
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--token-threshold", type=int, default=20000)
    parser.add_argument("--max-output-tokens", type=int, default=8192)

    parser.add_argument("--parse-cache-dir", default="data/processed/llm_cache_flash")
    parser.add_argument("--join-cache-dir", default="data/processed/llm_cache_join")
    parser.add_argument("--normalize-cache-dir", default="data/processed/llm_cache/normalize")
    parser.add_argument("--normalize-map-out-dir", default="data/processed/llm_normalize_maps")

    parser.add_argument(
        "--skip-parse",
        action="store_true",
        help="Skip LLM document parsing and reuse an existing benchmark_records.csv in --outdir.",
    )
    parser.add_argument(
        "--skip-normalize",
        action="store_true",
        help="Skip LLM normalization and join directly from benchmark_records.csv.",
    )
    parser.add_argument("--skip-join", action="store_true", help="Skip LLM benchmark joining.")
    parser.add_argument("--skip-compile", action="store_true", help="Skip compile_reporting_matrix.")

    parser.add_argument(
        "--llm-force",
        action="store_true",
        help="Force refresh of cached LLM parsing/join outputs where supported.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached sources only during parsing (no network fetch).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    python = sys.executable
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    records_csv = outdir / "benchmark_records.csv"
    normalized_csv = outdir / "benchmark_records_llm_normalized.csv"
    joined_csv = outdir / "benchmark_records_llm_joined.csv"
    join_map_csv = outdir / "benchmark_join_llm_map.csv"

    if not args.skip_parse:
        cmd = [
            python,
            str(repo_root / "scripts" / "collect_benchmarks.py"),
            "--parser",
            "llm",
            "--llm-model",
            args.llm_model,
            "--outdir",
            str(outdir),
            "--llm-cache-dir",
            args.parse_cache_dir,
            "--llm-html-images",
            "--strict-source-failures",
            "--parse-manifest-path",
            str(outdir / "parse_manifest.csv"),
        ]
        if args.llm_force:
            cmd.append("--llm-force")
        if args.offline:
            cmd.append("--offline")
        _run(cmd, cwd=repo_root)

    join_input = records_csv
    if not args.skip_normalize:
        cmd = [
            python,
            str(repo_root / "scripts" / "llm_normalize_records.py"),
            "--input",
            str(records_csv),
            "--out",
            str(normalized_csv),
            "--model",
            args.llm_model,
            "--cache-dir",
            args.normalize_cache_dir,
            "--map-out-dir",
            args.normalize_map_out_dir,
            "--dedupe",
            "--kinds",
            "benchmark",
        ]
        if args.llm_force:
            cmd.append("--force")
        _run(cmd, cwd=repo_root)
        join_input = normalized_csv

    if not args.skip_join:
        cmd = [
            python,
            str(repo_root / "scripts" / "llm_join_benchmarks.py"),
            "--input",
            str(join_input),
            "--out",
            str(joined_csv),
            "--map-out",
            str(join_map_csv),
            "--cache-dir",
            args.join_cache_dir,
            "--model",
            args.llm_model,
            "--scope",
            args.scope,
            "--batch-size",
            str(args.batch_size),
            "--token-threshold",
            str(args.token_threshold),
            "--max-output-tokens",
            str(args.max_output_tokens),
            "--benchmark-only",
            "--greedy",
            "--greedy-max-iters",
            "1",
        ]
        if args.llm_force:
            cmd.append("--force")
        _run(cmd, cwd=repo_root)

    if not args.skip_compile:
        compile_input = joined_csv if not args.skip_join else join_input
        cmd = [
            python,
            str(repo_root / "scripts" / "compile_reporting_matrix.py"),
            "--input",
            str(compile_input),
            "--outdir",
            args.analysis_outdir,
            "--join-mode",
            "llm_dataset",
        ]
        _run(cmd, cwd=repo_root)


if __name__ == "__main__":
    main()
