from __future__ import annotations

from pathlib import Path


CANONICAL_BENCHMARK_RECORDS = Path("data/processed/llm_flash_full/benchmark_records_llm_joined.csv")
LEGACY_BENCHMARK_RECORDS = Path("data/processed/llm_flash_full/benchmark_records_llm_joined_with_external.csv")


def resolve_benchmark_records_path(repo_root: Path, requested: str | Path | None = None) -> Path:
    root = Path(repo_root).resolve()
    canonical = root / CANONICAL_BENCHMARK_RECORDS
    legacy = root / LEGACY_BENCHMARK_RECORDS

    if requested is None:
        if canonical.exists():
            return canonical
        if legacy.exists():
            return legacy
        raise FileNotFoundError(
            "Could not find benchmark records CSV at either "
            f"{canonical} or {legacy}."
        )

    req = Path(requested)
    if not req.is_absolute():
        req = root / req
    if req.exists():
        return req

    if req.name == LEGACY_BENCHMARK_RECORDS.name and canonical.exists():
        return canonical
    if req.name == CANONICAL_BENCHMARK_RECORDS.name and legacy.exists():
        return legacy

    raise FileNotFoundError(f"Benchmark records CSV not found: {req}")
