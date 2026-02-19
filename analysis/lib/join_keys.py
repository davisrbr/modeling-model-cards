from __future__ import annotations

import pandas as pd

from analysis.lib.normalization import benchmark_join, normalize_benchmark_key


def select_benchmark_key(
    df: pd.DataFrame, *, mode: str = "auto", normalize: bool = True
) -> pd.Series:
    if mode == "auto":
        for col in ["benchmark_join_key", "benchmark_join_llm_eval", "benchmark_join_llm_dataset"]:
            if col in df.columns:
                series = df[col]
                break
        else:
            series = df["benchmark_canonical"].map(benchmark_join)
    elif mode == "llm_eval":
        if "benchmark_join_llm_eval" in df.columns:
            series = df["benchmark_join_llm_eval"]
        elif "benchmark_join_key" in df.columns:
            series = df["benchmark_join_key"]
        else:
            raise ValueError("Missing benchmark_join_llm_eval column for join mode.")
    elif mode == "llm_dataset":
        if "benchmark_join_llm_dataset" in df.columns:
            series = df["benchmark_join_llm_dataset"]
        elif "benchmark_join_key" in df.columns:
            series = df["benchmark_join_key"]
        else:
            raise ValueError("Missing benchmark_join_llm_dataset column for join mode.")
    elif mode == "canonical":
        series = df["benchmark_canonical"]
    elif mode == "heuristic":
        series = df["benchmark_canonical"].map(benchmark_join)
    else:
        raise ValueError(f"Unknown join mode: {mode}")

    if normalize:
        return series.map(normalize_benchmark_key)
    return series
