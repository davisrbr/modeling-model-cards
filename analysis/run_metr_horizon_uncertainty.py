from __future__ import annotations

import argparse
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover
    yaml = None

try:
    from analysis.lib.benchmark_tags import add_agentic_composites, add_tag_features, is_tag_feature
    from analysis.lib.dataset_paths import resolve_benchmark_records_path
    from analysis.lib.feature_matrix import add_missingness_indicators
    from analysis.lib.join_keys import select_benchmark_key
    from analysis.lib.normalization import normalize_epoch_model_version, normalize_score
    from analysis.lib.stats_utils import metric_summary
except ModuleNotFoundError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from analysis.lib.benchmark_tags import add_agentic_composites, add_tag_features, is_tag_feature
    from analysis.lib.dataset_paths import resolve_benchmark_records_path
    from analysis.lib.feature_matrix import add_missingness_indicators
    from analysis.lib.join_keys import select_benchmark_key
    from analysis.lib.normalization import normalize_epoch_model_version, normalize_score
    from analysis.lib.stats_utils import metric_summary


_METR_MAIN_TABLE_MODEL_VERSIONS = {
    # data/raw/metr_time_horizon_table.tex models (GA Task Suite horizon column)
    "claude-3-opus-20240229",
    "gpt-4-1106-preview",
    "gpt-4o-2024-11-20",
    "claude-3-5-sonnet-20240620",
    "claude-3-5-sonnet-20241022",
    "o1-2024-12-17_medium",
}

_METR_HORIZON_ID_SNAPS = {
    # Requested analysis-time snaps (treat as approximate in write-ups).
    # Rationale: METR horizon table omits these exact variants, but includes a very close sibling.
    "gpt-4-32k-0314": ("gpt-4-0314", True, "No METR horizon row for GPT-4-32k; snapping to gpt-4-0314"),
    "o1-pro-2025-03-19_low": (
        "o1-2024-12-17_medium",
        True,
        "No METR horizon row for o1-pro; snapping to o1-2024-12-17_medium",
    ),
}


_META_COLS = {
    "epoch_id_model_version",
    "time_horizon_min",
    "time_horizon_min_ci_low",
    "time_horizon_min_ci_high",
    "log_time_horizon_min",
    "aligned_is_approx",
    "n_doc_benchmarks_with_scores",
}

_PROVIDER_ALIASES = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "meta": "Meta",
    "deepmind": "Google",
    "google deepmind": "Google",
    "google": "Google",
    "alibaba": "Qwen",
    "qwen": "Qwen",
    "deepseek": "DeepSeek",
    "xai": "xAI",
    "moonshot": "Moonshot",
}


def _normalize_provider_name(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    key = re.sub(r"\s+", " ", text.lower())
    return _PROVIDER_ALIASES.get(key, text)


def _slugify_feature_token(value: object) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")
    return token or "unknown"


def _metric_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return metric_summary(y_true, y_pred)


def _read_metr_horizons_external(epoch_zip: Path) -> pd.DataFrame:
    with zipfile.ZipFile(epoch_zip) as zf:
        with zf.open("metr_time_horizons_external.csv") as f:
            metr = pd.read_csv(f)

    rename = {
        "Model version": "epoch_id_model_version",
        "Organization": "organization",
        "Release date": "release_date",
        "Time horizon": "time_horizon_min",
        "CI_low": "time_horizon_min_ci_low",
        "CI_high": "time_horizon_min_ci_high",
        "Source": "source",
        "Source link": "source_link",
        "average_score": "average_score",
        "id": "metr_row_id",
    }
    metr = metr.rename(columns=rename)

    keep = [
        "epoch_id_model_version",
        "organization",
        "release_date",
        "time_horizon_min",
        "time_horizon_min_ci_low",
        "time_horizon_min_ci_high",
        "source",
        "source_link",
        "average_score",
        "metr_row_id",
    ]
    metr = metr[[c for c in keep if c in metr.columns]].copy()
    metr["epoch_id_model_version"] = metr["epoch_id_model_version"].astype(str).str.strip()
    metr["epoch_id_model_version"] = metr["epoch_id_model_version"].map(normalize_epoch_model_version)

    for col in ["time_horizon_min", "time_horizon_min_ci_low", "time_horizon_min_ci_high", "average_score"]:
        if col in metr.columns:
            metr[col] = pd.to_numeric(metr[col], errors="coerce")
    metr["release_date"] = pd.to_datetime(metr.get("release_date"), errors="coerce")
    metr = metr.dropna(subset=["epoch_id_model_version", "time_horizon_min"])
    metr["log_time_horizon_min"] = np.log(metr["time_horizon_min"])
    metr["in_metr_main_table"] = metr["epoch_id_model_version"].isin(_METR_MAIN_TABLE_MODEL_VERSIONS)

    # Deduplicate wrapper prefixes like "chutes/" if present in the Epoch export.
    metr["_is_wrapper"] = metr["epoch_id_model_version"].astype(str).str.startswith("chutes/").astype(int)
    metr = (
        metr.sort_values(["epoch_id_model_version", "_is_wrapper"], ascending=[True, True])
        .drop_duplicates(subset=["epoch_id_model_version"], keep="first")
        .drop(columns=["_is_wrapper"])
    )

    return metr


def _read_metr_horizons_from_yaml(metr_yaml_path: Path, epoch_eci_path: Path) -> pd.DataFrame:
    if not metr_yaml_path.exists() or yaml is None:
        return pd.DataFrame()

    payload = yaml.safe_load(metr_yaml_path.read_text())
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, dict):
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for metr_model_id, entry in results.items():
        if not isinstance(entry, dict):
            continue
        metrics = entry.get("metrics")
        if not isinstance(metrics, dict):
            continue

        p50 = metrics.get("p50_horizon_length")
        if not isinstance(p50, dict):
            continue

        avg = metrics.get("average_score")
        avg_est = avg.get("estimate") if isinstance(avg, dict) else None

        rows.append(
            {
                "metr_model_id": str(metr_model_id).strip(),
                "release_date": entry.get("release_date"),
                "time_horizon_min": p50.get("estimate"),
                "time_horizon_min_ci_low": p50.get("ci_low"),
                "time_horizon_min_ci_high": p50.get("ci_high"),
                "average_score": avg_est,
            }
        )

    metr_yaml = pd.DataFrame(rows)
    if metr_yaml.empty:
        return metr_yaml

    metr_yaml["release_date"] = pd.to_datetime(metr_yaml.get("release_date"), errors="coerce")
    for col in ["time_horizon_min", "time_horizon_min_ci_low", "time_horizon_min_ci_high", "average_score"]:
        metr_yaml[col] = pd.to_numeric(metr_yaml.get(col), errors="coerce")
    metr_yaml = metr_yaml.dropna(subset=["metr_model_id", "time_horizon_min"]).copy()

    if not epoch_eci_path.exists():
        return pd.DataFrame()

    eci = pd.read_csv(epoch_eci_path)
    if not {"slug", "id_model_version", "Organization"}.issubset(eci.columns):
        return pd.DataFrame()

    eci = eci[["slug", "id_model_version", "Organization"]].copy()
    eci["slug"] = eci["slug"].astype(str).str.strip()
    eci["id_model_version"] = eci["id_model_version"].astype(str).str.strip()
    eci["id_model_version"] = eci["id_model_version"].map(normalize_epoch_model_version)
    eci = eci.dropna(subset=["slug", "id_model_version"]).copy()

    # Map METR YAML IDs to Epoch slugs by a conservative underscore->hyphen transform.
    # We only keep rows that successfully land in the Epoch ECI table.
    metr_yaml["epoch_slug"] = metr_yaml["metr_model_id"].astype(str).str.replace("_", "-", regex=False)
    merged = metr_yaml.merge(eci, left_on="epoch_slug", right_on="slug", how="inner", validate="many_to_many")
    if merged.empty:
        return pd.DataFrame()

    out = pd.DataFrame(
        {
            "epoch_id_model_version": merged["id_model_version"],
            "organization": merged["Organization"],
            "release_date": merged["release_date"],
            "time_horizon_min": merged["time_horizon_min"],
            "time_horizon_min_ci_low": merged["time_horizon_min_ci_low"],
            "time_horizon_min_ci_high": merged["time_horizon_min_ci_high"],
            "source": "METR benchmark_results.yaml",
            "source_link": "https://metr.org/assets/benchmark_results.yaml",
            "average_score": merged["average_score"],
            "metr_row_id": merged["metr_model_id"],
        }
    )
    out["epoch_id_model_version"] = out["epoch_id_model_version"].astype(str).str.strip()
    out["epoch_id_model_version"] = out["epoch_id_model_version"].map(normalize_epoch_model_version)
    out = out.dropna(subset=["epoch_id_model_version", "time_horizon_min"]).copy()
    out["log_time_horizon_min"] = np.log(out["time_horizon_min"])
    out["in_metr_main_table"] = out["epoch_id_model_version"].isin(_METR_MAIN_TABLE_MODEL_VERSIONS)
    return out.drop_duplicates(subset=["epoch_id_model_version"], keep="first")


def _snap_epoch_model_to_metr_horizon(
    model_version: str, horizon_models: set[str]
) -> tuple[str, bool, Optional[str]]:
    if model_version in horizon_models:
        return model_version, False, None

    if model_version in _METR_HORIZON_ID_SNAPS:
        aligned, is_approx, note = _METR_HORIZON_ID_SNAPS[model_version]
        if aligned in horizon_models:
            return aligned, is_approx, note

    if model_version.endswith("-Base"):
        candidate = model_version[: -len("-Base")]
        if candidate in horizon_models:
            return candidate, False, f"Snapped {model_version} -> {candidate} (drop -Base)"

    if model_version.endswith("-vision-preview"):
        candidate = model_version.replace("-vision-preview", "-preview")
        if candidate in horizon_models:
            return candidate, False, f"Snapped {model_version} -> {candidate} (-vision-preview -> -preview)"

    return model_version, False, None


def _is_plausible_benchmark_key(name: str) -> bool:
    text = str(name).strip()
    if not text:
        return False
    return any(ch.isalpha() for ch in text)


def _dedup_doc_models(doc_models: pd.DataFrame) -> pd.DataFrame:
    dedup = doc_models.copy()
    dedup["_provider_model_sort"] = dedup["provider_model"].astype(int)
    dedup = (
        dedup.sort_values(["source_id", "model_reported", "_provider_model_sort"], ascending=[True, True, False])
        .drop_duplicates(subset=["source_id", "model_reported"], keep="first")
        .drop(columns=["_provider_model_sort"])
    )
    return dedup


def _rescale_percent_like_benchmarks(
    df: pd.DataFrame,
    *,
    value_col: str = "value_norm",
    bench_col: str = "benchmark_join",
    high_threshold: float = 2.0,
    max_percent_value: float = 100.0,
) -> pd.DataFrame:
    if df.empty or value_col not in df.columns or bench_col not in df.columns:
        return df

    out = df.copy()
    for _, sub in out.groupby(bench_col):
        vals = sub[value_col].dropna()
        if vals.empty:
            continue
        nonneg_vals = vals[vals >= 0]
        if nonneg_vals.empty:
            continue
        max_val = nonneg_vals.max()
        has_fraction = (nonneg_vals <= 1.0).any()
        has_large = (nonneg_vals > high_threshold).any()
        if max_val > max_percent_value:
            continue
        if not (has_fraction and has_large):
            continue
        mask = sub[value_col] > high_threshold
        if mask.any():
            out.loc[sub.index[mask], value_col] = sub.loc[mask, value_col] / 100.0
    return out


def _standardize_benchmark_values(
    df: pd.DataFrame,
    *,
    bench_col: str,
    value_col: str,
) -> pd.DataFrame:
    if df.empty or value_col not in df.columns or bench_col not in df.columns:
        return df

    out = df.copy()
    for _, sub in out.groupby(bench_col):
        vals = sub[value_col].to_numpy(dtype=float)
        mean = float(np.nanmean(vals)) if vals.size else 0.0
        std = float(np.nanstd(vals, ddof=0)) if vals.size else 0.0
        if not np.isfinite(mean) or not np.isfinite(std) or std == 0.0:
            continue
        out.loc[sub.index, value_col] = (vals - mean) / std
    return out


def _build_doc_benchmark_features(
    benchmark_records: pd.DataFrame,
    doc_models: pd.DataFrame,
    epoch_matches: pd.DataFrame,
    *,
    match_policy: str,
    provider_model_filter: bool | None,
    join_mode: str,
    standardize_benchmarks: bool = False,
    tag_features: bool = False,
    tag_agg: str = "median",
    tag_include_counts: bool = True,
    agentic_features: bool = False,
    agentic_agg: str = "median",
    agentic_include_counts: bool = True,
) -> pd.DataFrame:
    doc_models_dedup = _dedup_doc_models(doc_models)

    ann = benchmark_records[benchmark_records["source_kind"] == "announcement"].copy()
    joined = ann.merge(
        doc_models_dedup[["source_id", "model_reported", "model_global", "provider_model"]],
        on=["source_id", "model_reported"],
        how="inner",
        validate="many_to_one",
    )
    if provider_model_filter is not None:
        joined = joined[joined["provider_model"] == provider_model_filter].copy()

    joined["benchmark_join"] = select_benchmark_key(joined, mode=join_mode)
    joined = joined[joined["benchmark_join"].notna()].copy()
    joined = joined[joined["benchmark_join"].map(_is_plausible_benchmark_key)].copy()

    joined["value_norm"] = joined.apply(lambda r: normalize_score(r["value"], r["unit"]), axis=1)

    pct_benchmarks = set(
        joined.loc[joined["unit"].astype(str).str.strip() == "%", "benchmark_join"].unique()
    )
    pct_like = (joined["benchmark_join"].isin(pct_benchmarks)) & (joined["value_norm"] > 2.0)
    joined.loc[pct_like, "value_norm"] = joined.loc[pct_like, "value_norm"] / 100.0
    joined = _rescale_percent_like_benchmarks(joined)
    if standardize_benchmarks:
        joined = _standardize_benchmark_values(
            joined, bench_col="benchmark_join", value_col="value_norm"
        )

    agg = joined.groupby(
        ["source_id", "model_global", "provider_model", "benchmark_join"], as_index=False
    )["value_norm"].max()

    selected = epoch_matches[
        [
            "source_id",
            "model_global",
            "provider_model",
            "epoch_id_model_version_timewindow",
            "epoch_id_model_version_full",
        ]
    ].copy()
    if provider_model_filter is not None:
        selected = selected[selected["provider_model"] == provider_model_filter].copy()

    if match_policy == "full":
        selected["epoch_id_model_version_selected"] = selected["epoch_id_model_version_full"]
    elif match_policy == "timewindow":
        selected["epoch_id_model_version_selected"] = selected["epoch_id_model_version_timewindow"]
    elif match_policy == "timewindow_or_full":
        selected["epoch_id_model_version_selected"] = selected["epoch_id_model_version_timewindow"]
        missing = selected["epoch_id_model_version_selected"].isna()
        selected.loc[missing, "epoch_id_model_version_selected"] = selected.loc[
            missing, "epoch_id_model_version_full"
        ]
    else:
        raise ValueError(f"Unknown match_policy={match_policy!r}")

    selected["epoch_id_model_version_norm"] = selected["epoch_id_model_version_selected"].map(
        normalize_epoch_model_version
    )
    selected = selected.dropna(subset=["epoch_id_model_version_norm"])

    agg = agg.merge(
        selected[["source_id", "model_global", "provider_model", "epoch_id_model_version_norm"]],
        on=["source_id", "model_global", "provider_model"],
        how="left",
        validate="many_to_one",
    )
    agg = agg.dropna(subset=["epoch_id_model_version_norm"])

    # Aggregate across documents: "best doc report" per epoch model version.
    agg2 = agg.groupby(["epoch_id_model_version_norm", "benchmark_join"], as_index=False)["value_norm"].max()
    wide = agg2.pivot(index="epoch_id_model_version_norm", columns="benchmark_join", values="value_norm").reset_index()
    wide = wide.rename(columns={"epoch_id_model_version_norm": "epoch_id_model_version"})

    if tag_features:
        tag_df, _tag_cols = add_tag_features(
            agg2,
            id_cols=["epoch_id_model_version_norm"],
            benchmark_col="benchmark_join",
            value_col="value_norm",
            agg=tag_agg,
            include_counts=tag_include_counts,
        )
        if not tag_df.empty:
            tag_df = tag_df.rename(columns={"epoch_id_model_version_norm": "epoch_id_model_version"})
            wide = wide.merge(tag_df, on="epoch_id_model_version", how="left")

    if agentic_features:
        agentic_df, _agentic_cols = add_agentic_composites(
            agg2,
            id_cols=["epoch_id_model_version_norm"],
            benchmark_col="benchmark_join",
            value_col="value_norm",
            agg=agentic_agg,
            include_counts=agentic_include_counts,
        )
        if not agentic_df.empty:
            agentic_df = agentic_df.rename(columns={"epoch_id_model_version_norm": "epoch_id_model_version"})
            wide = wide.merge(agentic_df, on="epoch_id_model_version", how="left")

    bench_cols = [c for c in wide.columns if c != "epoch_id_model_version" and not is_tag_feature(c)]
    wide["n_doc_benchmarks_with_scores"] = wide[bench_cols].notna().sum(axis=1)
    return wide


def _build_epoch_benchmark_features(
    benchmark_records: pd.DataFrame,
    *,
    join_mode: str,
    standardize_benchmarks: bool = False,
    tag_features: bool = False,
    tag_agg: str = "median",
    tag_include_counts: bool = True,
    agentic_features: bool = False,
    agentic_agg: str = "median",
    agentic_include_counts: bool = True,
) -> pd.DataFrame:
    epoch_cols = ["model_canonical", "benchmark_canonical", "value", "unit"]
    for extra in ["benchmark_join_llm_dataset", "benchmark_join_llm_eval", "benchmark_join_key"]:
        if extra in benchmark_records.columns:
            epoch_cols.append(extra)
    epoch = benchmark_records[benchmark_records["source_id"] == "epoch_benchmark_data"][epoch_cols].copy()
    if epoch.empty:
        return pd.DataFrame(columns=["epoch_id_model_version", "n_doc_benchmarks_with_scores"])

    epoch["benchmark_join"] = select_benchmark_key(epoch, mode=join_mode)
    if epoch["benchmark_join"].isna().all():
        epoch["benchmark_join"] = select_benchmark_key(epoch, mode="canonical")
    epoch = epoch[epoch["benchmark_join"].notna()].copy()
    epoch = epoch[epoch["benchmark_join"].map(_is_plausible_benchmark_key)].copy()
    if epoch.empty:
        return pd.DataFrame(columns=["epoch_id_model_version", "n_doc_benchmarks_with_scores"])

    epoch["value_norm"] = epoch.apply(lambda r: normalize_score(r["value"], r["unit"]), axis=1)
    pct_benchmarks = set(
        epoch.loc[epoch["unit"].astype(str).str.strip() == "%", "benchmark_join"].unique()
    )
    pct_like = (epoch["benchmark_join"].isin(pct_benchmarks)) & (epoch["value_norm"] > 2.0)
    epoch.loc[pct_like, "value_norm"] = epoch.loc[pct_like, "value_norm"] / 100.0
    epoch = _rescale_percent_like_benchmarks(epoch)
    if standardize_benchmarks:
        epoch = _standardize_benchmark_values(epoch, bench_col="benchmark_join", value_col="value_norm")

    epoch["epoch_id_model_version_norm"] = epoch["model_canonical"].astype(str).map(normalize_epoch_model_version)
    missing_norm = epoch["epoch_id_model_version_norm"].isna() | (
        epoch["epoch_id_model_version_norm"].astype(str).str.strip() == ""
    )
    epoch.loc[missing_norm, "epoch_id_model_version_norm"] = (
        epoch.loc[missing_norm, "model_canonical"].astype(str).str.strip()
    )
    epoch = epoch.dropna(subset=["epoch_id_model_version_norm"]).copy()
    epoch = epoch[epoch["epoch_id_model_version_norm"].astype(str).str.strip() != ""].copy()
    if epoch.empty:
        return pd.DataFrame(columns=["epoch_id_model_version", "n_doc_benchmarks_with_scores"])

    agg2 = epoch.groupby(["epoch_id_model_version_norm", "benchmark_join"], as_index=False)["value_norm"].max()
    wide = agg2.pivot(index="epoch_id_model_version_norm", columns="benchmark_join", values="value_norm").reset_index()
    wide = wide.rename(columns={"epoch_id_model_version_norm": "epoch_id_model_version"})

    if tag_features:
        tag_df, _tag_cols = add_tag_features(
            agg2,
            id_cols=["epoch_id_model_version_norm"],
            benchmark_col="benchmark_join",
            value_col="value_norm",
            agg=tag_agg,
            include_counts=tag_include_counts,
        )
        if not tag_df.empty:
            tag_df = tag_df.rename(columns={"epoch_id_model_version_norm": "epoch_id_model_version"})
            wide = wide.merge(tag_df, on="epoch_id_model_version", how="left")

    if agentic_features:
        agentic_df, _agentic_cols = add_agentic_composites(
            agg2,
            id_cols=["epoch_id_model_version_norm"],
            benchmark_col="benchmark_join",
            value_col="value_norm",
            agg=agentic_agg,
            include_counts=agentic_include_counts,
        )
        if not agentic_df.empty:
            agentic_df = agentic_df.rename(columns={"epoch_id_model_version_norm": "epoch_id_model_version"})
            wide = wide.merge(agentic_df, on="epoch_id_model_version", how="left")

    bench_cols = [c for c in wide.columns if c != "epoch_id_model_version" and not is_tag_feature(c)]
    wide["n_doc_benchmarks_with_scores"] = wide[bench_cols].notna().sum(axis=1)
    return wide


def _prefix_feature_columns(
    features: pd.DataFrame,
    *,
    prefix: str,
    id_col: str = "epoch_id_model_version",
    count_col: str = "n_doc_benchmarks_with_scores",
) -> pd.DataFrame:
    out = features.copy()
    rename: dict[str, str] = {}
    for col in out.columns:
        if col in {id_col, count_col}:
            continue
        rename[col] = f"{prefix}__{col}"
    if rename:
        out = out.rename(columns=rename)
    return out


def _add_missingness_indicators(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    suffix: str = "__reported",
) -> tuple[pd.DataFrame, list[str]]:
    if not feature_cols:
        return df, feature_cols
    keep = [col for col in feature_cols if col in df.columns]
    if not keep:
        return df, feature_cols
    out, cols_with_indicators = add_missingness_indicators(df, keep, suffix=suffix)
    indicator_cols = [c for c in cols_with_indicators if c.endswith(suffix)]
    # Preserve caller column order for existing features, then append indicators.
    ordered_feature_cols = [c for c in feature_cols if c in keep] + indicator_cols
    return out, ordered_feature_cols


def _add_metadata_features(
    panel: pd.DataFrame,
    *,
    include_provider_features: bool,
    include_release_date_features: bool,
    provider_min_count: int,
) -> tuple[pd.DataFrame, list[str], dict[str, object]]:
    out = panel.copy()
    feature_cols: list[str] = []
    meta: dict[str, object] = {}

    if include_provider_features:
        provider_raw = out.get("organization", pd.Series(index=out.index, dtype=object))
        provider_norm = provider_raw.map(_normalize_provider_name)

        counts = provider_norm[provider_norm != ""].value_counts()
        keep_names = counts[counts >= max(1, int(provider_min_count))].index.tolist()
        if not keep_names:
            keep_names = counts.index.tolist()
        keep = set(keep_names)

        provider_bucket = provider_norm.where(provider_norm.isin(keep), "Other").fillna("Other")
        categories = sorted([name for name in keep_names if name != "Other"])
        if not categories or provider_bucket.eq("Other").any():
            categories = categories + ["Other"]

        provider_cols: list[str] = []
        for category in categories:
            col = f"provider__{_slugify_feature_token(category)}"
            out[col] = (provider_bucket == category).astype(float)
            provider_cols.append(col)

        feature_cols.extend(provider_cols)
        meta["provider_feature_count"] = len(provider_cols)
        meta["provider_feature_min_count"] = int(provider_min_count)

    if include_release_date_features:
        release_ts = pd.to_datetime(out.get("release_date"), errors="coerce")
        pooled = release_ts.dropna()
        origin = pooled.min().normalize() if not pooled.empty else pd.Timestamp("1970-01-01")

        out["release_date_days_since_origin"] = (release_ts - origin).dt.total_seconds() / 86400.0
        out["release_date_known"] = release_ts.notna().astype(float)
        feature_cols.extend(["release_date_days_since_origin", "release_date_known"])
        meta["release_date_origin"] = origin.strftime("%Y-%m-%d")

    return out, feature_cols, meta


def _align_features_to_horizon_ids(features: pd.DataFrame, horizon_models: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if features.empty:
        return features, pd.DataFrame(columns=["epoch_id_model_version", "epoch_id_model_version_aligned"])

    aligned = features.copy()
    snaps = aligned["epoch_id_model_version"].astype(str).map(lambda m: _snap_epoch_model_to_metr_horizon(m, horizon_models))
    aligned["epoch_id_model_version_aligned"] = snaps.map(lambda t: t[0])
    aligned["aligned_is_approx"] = snaps.map(lambda t: t[1])
    aligned["aligned_note"] = snaps.map(lambda t: t[2])

    mapping_log = aligned.loc[
        aligned["epoch_id_model_version_aligned"] != aligned["epoch_id_model_version"],
        ["epoch_id_model_version", "epoch_id_model_version_aligned", "aligned_is_approx", "aligned_note"],
    ].drop_duplicates()

    count_cols = [c for c in aligned.columns if c.endswith("_benchmarks_with_scores")]
    feature_cols = [
        c
        for c in aligned.columns
        if c
        not in {
            "epoch_id_model_version",
            "epoch_id_model_version_aligned",
            "aligned_is_approx",
            "aligned_note",
        }
        and c not in set(count_cols)
    ]
    reduced = (
        aligned.groupby("epoch_id_model_version_aligned", as_index=False)[feature_cols].max()
        .rename(columns={"epoch_id_model_version_aligned": "epoch_id_model_version"})
    )
    counts = (
        aligned.groupby("epoch_id_model_version_aligned", as_index=False)["n_doc_benchmarks_with_scores"].max()
        .rename(columns={"epoch_id_model_version_aligned": "epoch_id_model_version"})
    )
    reduced = reduced.merge(counts, on="epoch_id_model_version", how="left")
    approx = (
        aligned.groupby("epoch_id_model_version_aligned", as_index=False)["aligned_is_approx"]
        .max()
        .rename(columns={"epoch_id_model_version_aligned": "epoch_id_model_version"})
    )
    reduced = reduced.merge(approx, on="epoch_id_model_version", how="left")
    reduced["aligned_is_approx"] = reduced["aligned_is_approx"].fillna(False)
    return reduced, mapping_log


@dataclass(frozen=True)
class HorizonDataset:
    data: pd.DataFrame
    feature_cols: list[str]


def _build_dataset(
    *,
    benchmark_records: pd.DataFrame,
    doc_models: pd.DataFrame,
    epoch_matches: pd.DataFrame,
    metr_targets: pd.DataFrame,
    match_policy: str,
    provider_model_filter: bool | None,
    join_mode: str,
    standardize_benchmarks: bool = False,
    ctf_only: bool = False,
    ctf_min_count: int = 0,
    missingness_features: bool,
    tag_features: bool = False,
    tag_agg: str = "median",
    tag_include_counts: bool = True,
    agentic_features: bool = False,
    agentic_agg: str = "median",
    agentic_include_counts: bool = True,
    include_doc_benchmark_features: bool = True,
    include_epoch_benchmark_features: bool = False,
    provider_features: bool = True,
    release_date_features: bool = True,
    provider_min_count: int = 2,
) -> tuple[HorizonDataset, pd.DataFrame, dict[str, object]]:
    horizon_models = set(metr_targets["epoch_id_model_version"].dropna().unique())
    feature_blocks: list[pd.DataFrame] = []
    if include_doc_benchmark_features:
        doc_features = _build_doc_benchmark_features(
            benchmark_records,
            doc_models,
            epoch_matches,
            match_policy=match_policy,
            provider_model_filter=provider_model_filter,
            join_mode=join_mode,
            standardize_benchmarks=standardize_benchmarks,
            tag_features=tag_features,
            tag_agg=tag_agg,
            tag_include_counts=tag_include_counts,
            agentic_features=agentic_features,
            agentic_agg=agentic_agg,
            agentic_include_counts=agentic_include_counts,
        )
        if include_epoch_benchmark_features:
            doc_features = _prefix_feature_columns(doc_features, prefix="doc")
            doc_features = doc_features.rename(
                columns={"n_doc_benchmarks_with_scores": "n_doc_benchmarks_with_scores_doc"}
            )
        feature_blocks.append(doc_features)

    if include_epoch_benchmark_features:
        epoch_features = _build_epoch_benchmark_features(
            benchmark_records,
            join_mode=join_mode,
            standardize_benchmarks=standardize_benchmarks,
            tag_features=tag_features,
            tag_agg=tag_agg,
            tag_include_counts=tag_include_counts,
            agentic_features=agentic_features,
            agentic_agg=agentic_agg,
            agentic_include_counts=agentic_include_counts,
        )
        if include_doc_benchmark_features:
            epoch_features = _prefix_feature_columns(epoch_features, prefix="epoch")
            epoch_features = epoch_features.rename(
                columns={"n_doc_benchmarks_with_scores": "n_doc_benchmarks_with_scores_epoch"}
            )
        feature_blocks.append(epoch_features)

    if feature_blocks:
        features = feature_blocks[0]
        for block in feature_blocks[1:]:
            features = features.merge(block, on="epoch_id_model_version", how="outer")

        if include_doc_benchmark_features and include_epoch_benchmark_features:
            doc_count = pd.to_numeric(features.get("n_doc_benchmarks_with_scores_doc"), errors="coerce").fillna(0)
            epoch_count = pd.to_numeric(features.get("n_doc_benchmarks_with_scores_epoch"), errors="coerce").fillna(0)
            features["n_doc_benchmarks_with_scores"] = doc_count + epoch_count
        elif "n_doc_benchmarks_with_scores" not in features.columns:
            count_cols = [c for c in features.columns if c.endswith("_benchmarks_with_scores")]
            if count_cols:
                features["n_doc_benchmarks_with_scores"] = (
                    features[count_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
                )
            else:
                features["n_doc_benchmarks_with_scores"] = 0

        features_aligned, mapping_log = _align_features_to_horizon_ids(features, horizon_models)
        panel = metr_targets.merge(features_aligned, on="epoch_id_model_version", how="left")
        panel["has_doc_scores"] = panel["n_doc_benchmarks_with_scores"].fillna(0) > 0
        panel = panel[panel["has_doc_scores"]].copy()
    else:
        panel = metr_targets.copy()
        panel["aligned_is_approx"] = False
        panel["n_doc_benchmarks_with_scores"] = 0
        panel["has_doc_scores"] = False
        mapping_log = pd.DataFrame(
            columns=["epoch_id_model_version", "epoch_id_model_version_aligned", "aligned_is_approx", "aligned_note"]
        )

    feature_cols = [
        c for c in panel.columns if c not in _META_COLS and c not in metr_targets.columns and c != "has_doc_scores"
    ]
    feature_cols = [c for c in feature_cols if not c.endswith("_benchmarks_with_scores")]
    # Keep only numeric feature columns.
    numeric_cols = []
    for c in feature_cols:
        if pd.api.types.is_numeric_dtype(panel[c]):
            numeric_cols.append(c)
    feature_cols = numeric_cols

    metadata_meta: dict[str, object] = {}

    if missingness_features:
        panel, feature_cols = _add_missingness_indicators(panel, feature_cols)

    metadata_feature_cols: list[str] = []
    if provider_features or release_date_features:
        panel, metadata_feature_cols, metadata_meta = _add_metadata_features(
            panel,
            include_provider_features=provider_features,
            include_release_date_features=release_date_features,
            provider_min_count=provider_min_count,
        )
    feature_cols = feature_cols + [c for c in metadata_feature_cols if c not in feature_cols]

    if ctf_only:
        ctf_cols = [c for c in feature_cols if c.startswith("agentic_security_ctf")]
        if not ctf_cols:
            raise ValueError("ctf_only requested but no agentic_security_ctf features are available.")
        feature_cols = ctf_cols
    if ctf_min_count > 0:
        count_col = "agentic_security_ctf__n"
        if count_col not in panel.columns:
            raise ValueError("ctf_min_count requested but agentic_security_ctf__n is missing.")
        panel = panel[panel[count_col].fillna(0) >= ctf_min_count].copy()

    dataset = HorizonDataset(data=panel, feature_cols=feature_cols)
    metadata_meta["metadata_feature_count"] = len(metadata_feature_cols)
    return dataset, mapping_log, metadata_meta


def _select_features(train_x: pd.DataFrame, *, min_feature_count: int, max_features: int) -> list[str]:
    def _support_for_column(col: pd.Series) -> tuple[int, int]:
        vals = col.dropna()
        observed = int(vals.shape[0])
        if observed == 0:
            return 0, 0
        unique_vals = np.unique(vals.to_numpy())
        if unique_vals.shape[0] <= 1:
            return 0, observed
        if unique_vals.shape[0] <= 2 and np.all(np.isin(unique_vals, [0.0, 1.0])):
            positive = int(np.sum(vals.to_numpy() > 0.5))
            support = min(positive, observed - positive)
            return support, observed
        return observed, observed

    scored: list[tuple[str, int, int]] = []
    for name in train_x.columns:
        support, observed = _support_for_column(train_x[name])
        if support <= 0:
            continue
        scored.append((name, support, observed))

    if not scored:
        return []

    scored.sort(key=lambda row: (-row[1], -row[2], row[0]))
    selected = [name for name, support, _observed in scored if support >= min_feature_count]
    if not selected:
        selected = [name for name, _support, _observed in scored]
    if max_features and len(selected) > max_features:
        selected = selected[:max_features]
    return selected


def _fit_predict_ridge(
    *,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    alpha: float,
) -> float:
    med = x_train.median(axis=0, skipna=True).fillna(0.0)
    x_train = x_train.fillna(med)
    x_test = x_test.fillna(med)

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0, ddof=0).replace(0.0, 1.0)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    est = Ridge(alpha=alpha)
    est.fit(x_train, y_train)
    return float(est.predict(x_test)[0])


def _fit_predict_ridge_matrix(
    *, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float
) -> float:
    mean = np.nanmean(x_train, axis=0)
    std = np.nanstd(x_train, axis=0, ddof=0)
    std = np.where(std == 0.0, 1.0, std)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    est = Ridge(alpha=alpha)
    est.fit(x_train, y_train)
    return float(est.predict(x_test.reshape(1, -1))[0])


def _standardize_observed(
    x_train: np.ndarray, mask_train: np.ndarray, x_test: np.ndarray, mask_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    means = np.zeros(x_train.shape[1], dtype=float)
    stds = np.ones(x_train.shape[1], dtype=float)
    std_floor = 0.05
    for j in range(x_train.shape[1]):
        vals = x_train[mask_train[:, j], j]
        if vals.size == 0:
            continue
        means[j] = float(np.mean(vals))
        std = float(np.std(vals, ddof=0))
        if std < std_floor:
            stds[j] = std_floor
        else:
            stds[j] = std
    x_train_std = (x_train - means) / stds
    x_test_std = (x_test - means) / stds
    return x_train_std, x_test_std


def _als_factorize(
    x: np.ndarray, mask: np.ndarray, *, rank: int, reg: float, max_iters: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, m = x.shape
    u = rng.normal(scale=0.1, size=(n, rank))
    v = rng.normal(scale=0.1, size=(rank, m))
    reg_i = reg * np.eye(rank)

    for _ in range(max_iters):
        # Update U.
        for i in range(n):
            obs = mask[i]
            if not np.any(obs):
                u[i] = 0.0
                continue
            v_obs = v[:, obs]
            a = v_obs @ v_obs.T + reg_i
            b = v_obs @ x[i, obs]
            u[i] = np.linalg.solve(a, b)
        # Update V.
        for j in range(m):
            obs = mask[:, j]
            if not np.any(obs):
                v[:, j] = 0.0
                continue
            u_obs = u[obs, :]
            a = u_obs.T @ u_obs + reg_i
            b = u_obs.T @ x[obs, j]
            v[:, j] = np.linalg.solve(a, b)

    return u, v


def _solve_latent_row(x_row: np.ndarray, mask_row: np.ndarray, v: np.ndarray, reg: float) -> np.ndarray:
    if not np.any(mask_row):
        return np.zeros(v.shape[0], dtype=float)
    v_obs = v[:, mask_row]
    a = v_obs @ v_obs.T + reg * np.eye(v.shape[0])
    b = v_obs @ x_row[mask_row]
    return np.linalg.solve(a, b)


def _loo_point_predictions(
    dataset: HorizonDataset,
    *,
    alpha: float,
    min_feature_count: int,
    max_features: int,
) -> tuple[np.ndarray, list[list[str]]]:
    df = dataset.data.reset_index(drop=True)
    y = df["log_time_horizon_min"].to_numpy(float)
    y_pred = np.full_like(y, fill_value=np.nan, dtype=float)
    selected_per_fold: list[list[str]] = []

    n = len(df)
    for i in range(n):
        train_idx = [j for j in range(n) if j != i]
        test_idx = [i]
        x_train_all = df.loc[train_idx, dataset.feature_cols]
        selected = _select_features(x_train_all, min_feature_count=min_feature_count, max_features=max_features)
        selected_per_fold.append(selected)
        if not selected:
            y_pred[i] = float(np.mean(y[train_idx]))
            continue

        pred = _fit_predict_ridge(
            x_train=x_train_all[selected],
            y_train=y[train_idx],
            x_test=df.loc[test_idx, selected],
            alpha=alpha,
        )
        y_pred[i] = pred

    return y_pred, selected_per_fold


def _select_feature_indices(
    x_train: np.ndarray, *, min_feature_count: int, max_features: int
) -> list[int]:
    support = np.zeros(x_train.shape[1], dtype=float)
    observed = np.zeros(x_train.shape[1], dtype=float)
    informative = np.zeros(x_train.shape[1], dtype=bool)

    for j in range(x_train.shape[1]):
        col = x_train[:, j]
        mask = np.isfinite(col)
        obs = int(np.sum(mask))
        observed[j] = float(obs)
        if obs == 0:
            continue
        vals = col[mask]
        uniq = np.unique(vals)
        if uniq.shape[0] <= 1:
            continue
        if uniq.shape[0] <= 2 and np.all(np.isin(uniq, [0.0, 1.0])):
            pos = int(np.sum(vals > 0.5))
            support[j] = float(min(pos, obs - pos))
        else:
            support[j] = float(obs)
        informative[j] = support[j] > 0

    if not np.any(informative):
        return []

    order = sorted(range(x_train.shape[1]), key=lambda idx: (-support[idx], -observed[idx], idx))
    selected = [int(i) for i in order if informative[i] and support[i] >= float(min_feature_count)]
    if not selected:
        selected = [int(i) for i in order if informative[i]]
    if max_features and len(selected) > max_features:
        selected = selected[:max_features]
    return selected


def _loo_point_predictions_latent(
    dataset: HorizonDataset,
    *,
    alpha: float,
    min_feature_count: int,
    max_features: int,
    rank: int,
    reg: float,
    max_iters: int,
    seed: int,
) -> tuple[np.ndarray, list[list[str]], list[int]]:
    df = dataset.data.reset_index(drop=True)
    y = df["log_time_horizon_min"].to_numpy(float)
    x_all = df[dataset.feature_cols].to_numpy(float)
    mask_all = np.isfinite(x_all)
    y_pred = np.full_like(y, fill_value=np.nan, dtype=float)
    selected_names: list[list[str]] = []
    observed_counts: list[int] = []

    n = len(df)
    for i in range(n):
        train_idx = [j for j in range(n) if j != i]
        x_train = x_all[train_idx]
        mask_train = mask_all[train_idx]
        selected_idx = _select_feature_indices(
            x_train, min_feature_count=min_feature_count, max_features=max_features
        )
        if not selected_idx:
            selected_names.append([])
            observed_counts.append(0)
            y_pred[i] = float(np.nan)
            continue

        x_train = x_train[:, selected_idx]
        mask_train = mask_train[:, selected_idx]
        x_test = x_all[i : i + 1, selected_idx]
        mask_test = mask_all[i : i + 1, selected_idx]

        x_train_std, x_test_std = _standardize_observed(x_train, mask_train, x_test, mask_test)

        k = min(rank, x_train.shape[0], x_train.shape[1])
        if k <= 0:
            selected_names.append([])
            observed_counts.append(0)
            y_pred[i] = float(np.nan)
            continue

        u_train, v = _als_factorize(
            x_train_std, mask_train, rank=k, reg=reg, max_iters=max_iters, seed=seed
        )
        u_test = _solve_latent_row(x_test_std[0], mask_test[0], v, reg)

        pred = _fit_predict_ridge_matrix(
            x_train=u_train, y_train=y[train_idx], x_test=u_test, alpha=alpha
        )
        y_pred[i] = pred
        selected_names.append([dataset.feature_cols[j] for j in selected_idx])
        observed_counts.append(int(np.sum(mask_test)))

    return y_pred, selected_names, observed_counts


def _loo_bootstrap_predictions_latent(
    dataset: HorizonDataset,
    *,
    alpha: float,
    min_feature_count: int,
    max_features: int,
    rank: int,
    reg: float,
    max_iters: int,
    n_boot: int,
    seed: int,
    target_sampling: str,
) -> tuple[np.ndarray, np.ndarray]:
    df = dataset.data.reset_index(drop=True)
    y_point = df["log_time_horizon_min"].to_numpy(float)
    x_all = df[dataset.feature_cols].to_numpy(float)
    mask_all = np.isfinite(x_all)
    n = len(df)
    preds = np.full((n, n_boot), fill_value=np.nan, dtype=float)

    folds: list[dict[str, object]] = []
    for i in range(n):
        train_idx = [j for j in range(n) if j != i]
        x_train = x_all[train_idx]
        mask_train = mask_all[train_idx]
        selected_idx = _select_feature_indices(
            x_train, min_feature_count=min_feature_count, max_features=max_features
        )
        if not selected_idx:
            folds.append({"train_idx": train_idx, "u_train": None, "u_test": None})
            continue

        x_train = x_train[:, selected_idx]
        mask_train = mask_train[:, selected_idx]
        x_test = x_all[i : i + 1, selected_idx]
        mask_test = mask_all[i : i + 1, selected_idx]

        x_train_std, x_test_std = _standardize_observed(x_train, mask_train, x_test, mask_test)
        k = min(rank, x_train.shape[0], x_train.shape[1])
        if k <= 0:
            folds.append({"train_idx": train_idx, "u_train": None, "u_test": None})
            continue

        u_train, v = _als_factorize(
            x_train_std, mask_train, rank=k, reg=reg, max_iters=max_iters, seed=seed
        )
        u_test = _solve_latent_row(x_test_std[0], mask_test[0], v, reg)
        folds.append({"train_idx": train_idx, "u_train": u_train, "u_test": u_test})

    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        y_sampled = _sample_targets(df, rng, method=target_sampling)
        for i, fold in enumerate(folds):
            u_train = fold["u_train"]
            u_test = fold["u_test"]
            if u_train is None or u_test is None:
                preds[i, b] = float(np.nan)
                continue
            train_idx = fold["train_idx"]
            y_train_full = y_sampled[train_idx]
            boot_local = rng.choice(len(train_idx), size=len(train_idx), replace=True)
            y_train = y_train_full[boot_local]
            x_train = u_train[boot_local]
            preds[i, b] = _fit_predict_ridge_matrix(
                x_train=x_train, y_train=y_train, x_test=u_test, alpha=alpha
            )

    return y_point, preds


def _sample_targets(
    df: pd.DataFrame, rng: np.random.Generator, *, method: str
) -> np.ndarray:
    y_point = df["log_time_horizon_min"].to_numpy(float)

    if method == "none":
        return y_point

    lo = np.log(df["time_horizon_min_ci_low"].to_numpy(float))
    hi = np.log(df["time_horizon_min_ci_high"].to_numpy(float))

    bad = ~np.isfinite(lo) | ~np.isfinite(hi) | (hi <= lo)
    lo[bad] = y_point[bad]
    hi[bad] = y_point[bad]

    if method == "loguniform":
        u = rng.uniform(0.0, 1.0, size=len(df))
        return lo + u * (hi - lo)

    if method == "lognormal":
        mu = 0.5 * (lo + hi)
        sigma = (hi - lo) / (2.0 * 1.96)
        sigma = np.where(np.isfinite(sigma) & (sigma >= 0.0), sigma, 0.0)
        return rng.normal(mu, sigma, size=len(df))

    raise ValueError(f"Unknown target sampling method: {method!r}")


def _loo_bootstrap_predictions(
    dataset: HorizonDataset,
    *,
    alpha: float,
    min_feature_count: int,
    max_features: int,
    n_boot: int,
    seed: int,
    target_sampling: str,
) -> tuple[np.ndarray, np.ndarray]:
    df = dataset.data.reset_index(drop=True)
    y_point = df["log_time_horizon_min"].to_numpy(float)
    n = len(df)
    preds = np.full((n, n_boot), fill_value=np.nan, dtype=float)

    # Precompute per-fold feature selection (no test leakage).
    train_indices: list[list[int]] = []
    selected_features: list[list[str]] = []
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        train_indices.append(idx)
        x_train_all = df.loc[idx, dataset.feature_cols]
        selected_features.append(
            _select_features(x_train_all, min_feature_count=min_feature_count, max_features=max_features)
        )

    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        y_sampled = _sample_targets(df, rng, method=target_sampling)
        for i in range(n):
            train_idx = train_indices[i]
            selected = selected_features[i]
            if not train_idx:
                preds[i, b] = float(np.nan)
                continue
            if not selected:
                preds[i, b] = float(np.mean(y_sampled[train_idx]))
                continue

            boot_local = rng.choice(train_idx, size=len(train_idx), replace=True)
            x_train = df.loc[boot_local, selected]
            y_train = y_sampled[boot_local]
            x_test = df.loc[[i], selected]

            preds[i, b] = _fit_predict_ridge(x_train=x_train, y_train=y_train, x_test=x_test, alpha=alpha)

    return y_point, preds


def _summarize_prediction_samples(
    df: pd.DataFrame, y_pred_samples: np.ndarray
) -> pd.DataFrame:
    out = df[
        [
            "epoch_id_model_version",
            "organization",
            "time_horizon_min",
            "time_horizon_min_ci_low",
            "time_horizon_min_ci_high",
            "n_doc_benchmarks_with_scores",
            "aligned_is_approx",
        ]
    ].copy()

    out["pred_log_p50"] = np.nanmedian(y_pred_samples, axis=1)
    out["pred_log_p10"] = np.nanquantile(y_pred_samples, 0.10, axis=1)
    out["pred_log_p90"] = np.nanquantile(y_pred_samples, 0.90, axis=1)
    out["pred_log_p05"] = np.nanquantile(y_pred_samples, 0.05, axis=1)
    out["pred_log_p95"] = np.nanquantile(y_pred_samples, 0.95, axis=1)

    out["pred_min_p50"] = np.exp(out["pred_log_p50"])
    out["pred_min_p10"] = np.exp(out["pred_log_p10"])
    out["pred_min_p90"] = np.exp(out["pred_log_p90"])
    out["pred_min_p05"] = np.exp(out["pred_log_p05"])
    out["pred_min_p95"] = np.exp(out["pred_log_p95"])

    lo = out["time_horizon_min_ci_low"].to_numpy(float)
    hi = out["time_horizon_min_ci_high"].to_numpy(float)
    in_ci = (np.exp(y_pred_samples) >= lo[:, None]) & (np.exp(y_pred_samples) <= hi[:, None])
    out["p_pred_within_metr_ci"] = np.nanmean(in_ci, axis=1)

    out["residual_log_p50"] = out["pred_log_p50"] - np.log(out["time_horizon_min"])
    out["residual_log_p05"] = out["pred_log_p05"] - np.log(out["time_horizon_min"])
    out["residual_log_p95"] = out["pred_log_p95"] - np.log(out["time_horizon_min"])
    return out


def _summarize_metric_samples(y_true: np.ndarray, y_pred_samples: np.ndarray) -> pd.DataFrame:
    n_boot = y_pred_samples.shape[1]
    rows = []
    for b in range(n_boot):
        metrics = _metric_summary(y_true, y_pred_samples[:, b])
        rows.append(metrics)
    df = pd.DataFrame(rows)
    summary = {
        "rmse_p50": float(df["rmse"].median()),
        "rmse_p05": float(df["rmse"].quantile(0.05)),
        "rmse_p95": float(df["rmse"].quantile(0.95)),
        "mae_p50": float(df["mae"].median()),
        "mae_p05": float(df["mae"].quantile(0.05)),
        "mae_p95": float(df["mae"].quantile(0.95)),
        "r2_p50": float(df["r2"].median()),
        "r2_p05": float(df["r2"].quantile(0.05)),
        "r2_p95": float(df["r2"].quantile(0.95)),
    }
    return pd.DataFrame([summary])


def _run_sensitivity_grid(
    dataset: HorizonDataset,
    *,
    outdir: Path,
    label: str,
    feature_mode: str,
    rank: int,
    reg: float,
    max_iters: int,
    seed: int,
    alphas: list[float],
    min_feature_counts: list[int],
    max_features_options: list[int],
) -> None:
    rows_metrics: list[dict] = []
    rows_preds: list[pd.DataFrame] = []
    df = dataset.data.reset_index(drop=True)
    y_true = df["log_time_horizon_min"].to_numpy(float)

    for alpha in alphas:
        for min_fc in min_feature_counts:
            for max_f in max_features_options:
                if feature_mode == "latent":
                    y_pred, _, _ = _loo_point_predictions_latent(
                        dataset,
                        alpha=alpha,
                        min_feature_count=min_fc,
                        max_features=max_f,
                        rank=rank,
                        reg=reg,
                        max_iters=max_iters,
                        seed=seed,
                    )
                else:
                    y_pred, _ = _loo_point_predictions(
                        dataset, alpha=alpha, min_feature_count=min_fc, max_features=max_f
                    )
                metrics = _metric_summary(y_true, y_pred)
                rows_metrics.append(
                    {
                        "alpha": alpha,
                        "min_feature_count": min_fc,
                        "max_features": max_f,
                        "n_models": len(df),
                        **metrics,
                    }
                )
                pred_df = df[
                    [
                        "epoch_id_model_version",
                        "time_horizon_min",
                        "time_horizon_min_ci_low",
                        "time_horizon_min_ci_high",
                        "n_doc_benchmarks_with_scores",
                        "aligned_is_approx",
                    ]
                ].copy()
                pred_df["alpha"] = alpha
                pred_df["min_feature_count"] = min_fc
                pred_df["max_features"] = max_f
                pred_df["pred_log"] = y_pred
                pred_df["pred_min"] = np.exp(y_pred)
                rows_preds.append(pred_df)

    pd.DataFrame(rows_metrics).to_csv(outdir / f"{label}_sensitivity_metrics.csv", index=False)
    pd.concat(rows_preds, ignore_index=True).to_csv(outdir / f"{label}_sensitivity_predictions.csv", index=False)


def _run_influence_analysis(
    dataset: HorizonDataset,
    *,
    alpha: float,
    min_feature_count: int,
    max_features: int,
    feature_mode: str,
    rank: int,
    reg: float,
    max_iters: int,
    seed: int,
    outdir: Path,
    label: str,
) -> None:
    df = dataset.data.reset_index(drop=True)
    if feature_mode == "latent":
        base_pred, _, _ = _loo_point_predictions_latent(
            dataset,
            alpha=alpha,
            min_feature_count=min_feature_count,
            max_features=max_features,
            rank=rank,
            reg=reg,
            max_iters=max_iters,
            seed=seed,
        )
    else:
        base_pred, _ = _loo_point_predictions(
            dataset, alpha=alpha, min_feature_count=min_feature_count, max_features=max_features
        )
    base_metrics = _metric_summary(df["log_time_horizon_min"].to_numpy(float), base_pred)

    metrics_rows: list[dict] = []
    shift_rows: list[dict] = []

    for omit in df["epoch_id_model_version"].astype(str).tolist():
        reduced_df = df[df["epoch_id_model_version"] != omit].reset_index(drop=True)
        reduced = HorizonDataset(data=reduced_df, feature_cols=dataset.feature_cols)
        if feature_mode == "latent":
            pred, _, _ = _loo_point_predictions_latent(
                reduced,
                alpha=alpha,
                min_feature_count=min_feature_count,
                max_features=max_features,
                rank=rank,
                reg=reg,
                max_iters=max_iters,
                seed=seed,
            )
        else:
            pred, _ = _loo_point_predictions(
                reduced, alpha=alpha, min_feature_count=min_feature_count, max_features=max_features
            )
        metrics = _metric_summary(reduced_df["log_time_horizon_min"].to_numpy(float), pred)
        metrics_rows.append(
            {
                "omitted_model": omit,
                "n_models": len(reduced_df),
                **metrics,
            }
        )

        # Compute how much predictions for the remaining models shift.
        base_map = dict(zip(df["epoch_id_model_version"].astype(str), base_pred))
        for m, p in zip(reduced_df["epoch_id_model_version"].astype(str), pred):
            shift_rows.append(
                {
                    "omitted_model": omit,
                    "model": m,
                    "pred_log_base": float(base_map[m]),
                    "pred_log_without": float(p),
                    "delta_pred_log": float(p - base_map[m]),
                }
            )

    pd.DataFrame([{"label": label, "n_models": len(df), **base_metrics}]).to_csv(
        outdir / f"{label}_influence_baseline_metrics.csv", index=False
    )
    pd.DataFrame(metrics_rows).to_csv(outdir / f"{label}_influence_leave_one_model_metrics.csv", index=False)

    shifts = pd.DataFrame(shift_rows)
    shifts.to_csv(outdir / f"{label}_influence_prediction_shifts.csv", index=False)
    # A compact summary: which omitted model causes the largest maximum prediction shift.
    summary = (
        shifts.groupby("omitted_model")["delta_pred_log"]
        .apply(lambda s: float(np.max(np.abs(s.to_numpy(float)))))
        .reset_index(name="max_abs_delta")
        .sort_values("max_abs_delta", ascending=False)
    )
    summary.to_csv(outdir / f"{label}_influence_prediction_shifts_summary.csv", index=False)


def _run_one(
    *,
    benchmark_records: pd.DataFrame,
    doc_models: pd.DataFrame,
    epoch_matches: pd.DataFrame,
    metr_targets: pd.DataFrame,
    outdir: Path,
    label: str,
    provider_model_filter: bool | None,
    match_policy: str,
    join_mode: str,
    standardize_benchmarks: bool,
    ctf_only: bool,
    ctf_min_count: int,
    alpha: float,
    min_feature_count: int,
    max_features: int,
    feature_mode: str,
    mf_rank: int,
    mf_reg: float,
    mf_max_iters: int,
    n_boot: int,
    seed: int,
    missingness_features: bool,
    tag_features: bool,
    tag_agg: str,
    tag_include_counts: bool,
    agentic_features: bool,
    agentic_agg: str,
    agentic_include_counts: bool,
    include_doc_benchmark_features: bool,
    include_epoch_benchmark_features: bool,
    provider_features: bool,
    provider_min_count: int,
    release_date_features: bool,
    run_sensitivity_grid: bool,
    run_influence_analysis: bool,
) -> None:
    subdir = outdir / label
    subdir.mkdir(parents=True, exist_ok=True)

    dataset, mapping_log, metadata_meta = _build_dataset(
        benchmark_records=benchmark_records,
        doc_models=doc_models,
        epoch_matches=epoch_matches,
        metr_targets=metr_targets,
        match_policy=match_policy,
        provider_model_filter=provider_model_filter,
        join_mode=join_mode,
        standardize_benchmarks=standardize_benchmarks,
        ctf_only=ctf_only,
        ctf_min_count=ctf_min_count,
        missingness_features=missingness_features,
        tag_features=tag_features,
        tag_agg=tag_agg,
        tag_include_counts=tag_include_counts,
        agentic_features=agentic_features,
        agentic_agg=agentic_agg,
        agentic_include_counts=agentic_include_counts,
        include_doc_benchmark_features=include_doc_benchmark_features,
        include_epoch_benchmark_features=include_epoch_benchmark_features,
        provider_features=provider_features,
        release_date_features=release_date_features,
        provider_min_count=provider_min_count,
    )
    mapping_log.to_csv(subdir / "model_id_snaps.csv", index=False)

    df = dataset.data.reset_index(drop=True)
    if df.empty or not dataset.feature_cols:
        (subdir / "empty_dataset.txt").write_text(
            "No rows or no features after filtering; skipping run.\n"
        )
        return
    if len(df) < 2:
        (subdir / "empty_dataset.txt").write_text(
            "Not enough rows for LOOCV after filtering; skipping run.\n"
        )
        return
    if not df[dataset.feature_cols].notna().any().any():
        (subdir / "empty_dataset.txt").write_text(
            "No observed feature values after filtering; skipping run.\n"
        )
        return
    df[["epoch_id_model_version", "organization", "time_horizon_min", "aligned_is_approx", "n_doc_benchmarks_with_scores"]].to_csv(
        subdir / "dataset_inventory.csv", index=False
    )
    (subdir / "metadata_features.txt").write_text(
        "\n".join(
            [
                f"include_doc_benchmark_features={include_doc_benchmark_features}",
                f"include_epoch_benchmark_features={include_epoch_benchmark_features}",
                f"provider_features={provider_features}",
                f"provider_min_count={provider_min_count}",
                f"release_date_features={release_date_features}",
                f"metadata_feature_count={metadata_meta.get('metadata_feature_count', 0)}",
                f"provider_feature_count={metadata_meta.get('provider_feature_count', 0)}",
                f"release_date_origin={metadata_meta.get('release_date_origin')}",
            ]
        )
        + "\n"
    )

    # Point-estimate LOOCV.
    if feature_mode == "latent":
        y_pred_point, selected_per_fold, observed_counts = _loo_point_predictions_latent(
            dataset,
            alpha=alpha,
            min_feature_count=min_feature_count,
            max_features=max_features,
            rank=mf_rank,
            reg=mf_reg,
            max_iters=mf_max_iters,
            seed=seed,
        )
    else:
        y_pred_point, selected_per_fold = _loo_point_predictions(
            dataset, alpha=alpha, min_feature_count=min_feature_count, max_features=max_features
        )
        observed_counts = None
    point_metrics = _metric_summary(df["log_time_horizon_min"].to_numpy(float), y_pred_point)
    pred_point = df[
        [
            "epoch_id_model_version",
            "organization",
            "time_horizon_min",
            "time_horizon_min_ci_low",
            "time_horizon_min_ci_high",
            "n_doc_benchmarks_with_scores",
            "aligned_is_approx",
        ]
    ].copy()
    pred_point["pred_log"] = y_pred_point
    pred_point["pred_min"] = np.exp(y_pred_point)
    pred_point["residual_log"] = pred_point["pred_log"] - np.log(pred_point["time_horizon_min"])
    pred_point["pred_within_ci_point"] = (
        pred_point["pred_min"].ge(pred_point["time_horizon_min_ci_low"])
        & pred_point["pred_min"].le(pred_point["time_horizon_min_ci_high"])
    )
    pred_point["features_used_in_fold"] = [";".join(fs) for fs in selected_per_fold]
    if observed_counts is not None:
        pred_point["n_features_observed_in_fold"] = observed_counts
    pred_point.to_csv(subdir / "loo_point_predictions.csv", index=False)
    pd.DataFrame([{"label": label, "n_models": len(df), **point_metrics}]).to_csv(
        subdir / "loo_point_metrics.csv", index=False
    )

    # Bootstrap uncertainty with CI-propagated targets.
    for method in ["lognormal", "loguniform"]:
        if feature_mode == "latent":
            y_true, pred_samples = _loo_bootstrap_predictions_latent(
                dataset,
                alpha=alpha,
                min_feature_count=min_feature_count,
                max_features=max_features,
                rank=mf_rank,
                reg=mf_reg,
                max_iters=mf_max_iters,
                n_boot=n_boot,
                seed=seed,
                target_sampling=method,
            )
        else:
            y_true, pred_samples = _loo_bootstrap_predictions(
                dataset,
                alpha=alpha,
                min_feature_count=min_feature_count,
                max_features=max_features,
                n_boot=n_boot,
                seed=seed,
                target_sampling=method,
            )
        np.save(subdir / f"pred_samples_{method}.npy", pred_samples)
        pred_summary = _summarize_prediction_samples(df, pred_samples)
        pred_summary.to_csv(subdir / f"pred_uncertainty_{method}.csv", index=False)
        metrics_summary = _summarize_metric_samples(y_true, pred_samples)
        metrics_summary.insert(0, "label", label)
        metrics_summary.insert(1, "target_sampling", method)
        metrics_summary.insert(2, "n_models", len(df))
        metrics_summary.to_csv(subdir / f"metrics_uncertainty_{method}.csv", index=False)

    # Sensitivity grid.
    if run_sensitivity_grid:
        _run_sensitivity_grid(
            dataset,
            outdir=subdir,
            label=label,
            feature_mode=feature_mode,
            rank=mf_rank,
            reg=mf_reg,
            max_iters=mf_max_iters,
            seed=seed,
            alphas=[30, 100, 300, 1000, 3000],
            min_feature_counts=[2, 3, 4],
            max_features_options=[20, 50, 100],
        )

    # Influential-point sensitivity (delete-one-model and recompute LOOCV).
    if run_influence_analysis:
        _run_influence_analysis(
            dataset,
            alpha=alpha,
            min_feature_count=min_feature_count,
            max_features=max_features,
            feature_mode=feature_mode,
            rank=mf_rank,
            reg=mf_reg,
            max_iters=mf_max_iters,
            seed=seed,
            outdir=subdir,
            label=label,
        )

    # Approx-snap sensitivity: exclude approximations from training/evaluation.
    df_no_approx = df[df["aligned_is_approx"] == False].reset_index(drop=True)  # noqa: E712
    if len(df_no_approx) >= 3 and len(df_no_approx) < len(df):
        reduced = HorizonDataset(data=df_no_approx, feature_cols=dataset.feature_cols)
        if feature_mode == "latent":
            y_pred_no_approx, _, _ = _loo_point_predictions_latent(
                reduced,
                alpha=alpha,
                min_feature_count=min_feature_count,
                max_features=max_features,
                rank=mf_rank,
                reg=mf_reg,
                max_iters=mf_max_iters,
                seed=seed,
            )
        else:
            y_pred_no_approx, _ = _loo_point_predictions(
                reduced, alpha=alpha, min_feature_count=min_feature_count, max_features=max_features
            )
        metrics_no_approx = _metric_summary(df_no_approx["log_time_horizon_min"].to_numpy(float), y_pred_no_approx)
        pd.DataFrame(
            [
                {
                    "label": label,
                    "n_models": len(df_no_approx),
                    "excluded_aligned_is_approx": True,
                    **metrics_no_approx,
                }
            ]
        ).to_csv(subdir / "loo_point_metrics_excluding_approx.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Uncertainty analysis for predicting METR time horizon from doc-reported benchmark scores."
    )
    parser.add_argument(
        "--benchmark-records",
        default="data/processed/llm_flash_full/benchmark_records_llm_joined.csv",
    )
    parser.add_argument("--doc-models", default="data/processed/analysis/doc_models.csv")
    parser.add_argument("--epoch-matches", default="data/processed/analysis/doc_model_global_epoch_matches.csv")
    parser.add_argument("--epoch-zip", default="data/raw/epoch_benchmark_data.zip")
    parser.add_argument("--metr-yaml", default="data/raw/metr_benchmark_results.yaml")
    parser.add_argument("--epoch-eci", default="data/raw/epoch_capabilities_index.csv")
    parser.add_argument("--outdir", default="data/processed/analysis_results/metr_horizon_uncertainty")
    parser.add_argument(
        "--match-policy",
        choices=["timewindow", "full", "timewindow_or_full"],
        default="timewindow_or_full",
    )
    parser.add_argument("--ridge-alpha", type=float, default=1000.0)
    parser.add_argument("--min-feature-count", type=int, default=1)
    parser.add_argument("--max-features", type=int, default=0)
    parser.add_argument("--feature-mode", choices=["raw", "latent"], default="latent")
    parser.add_argument("--mf-rank", type=int, default=5)
    parser.add_argument("--mf-reg", type=float, default=1.0)
    parser.add_argument("--mf-max-iters", type=int, default=50)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--standardize-benchmarks",
        action="store_true",
        help="Z-score value_norm within each benchmark before aggregation.",
    )
    parser.add_argument(
        "--ctf-only",
        action="store_true",
        help="Keep only agentic_security_ctf features (and counts).",
    )
    parser.add_argument(
        "--ctf-min-count",
        type=int,
        default=0,
        help="Require at least this many CTF/security benchmarks for a model.",
    )
    parser.add_argument(
        "--join-mode",
        choices=["auto", "llm_dataset", "llm_eval", "canonical", "heuristic"],
        default="llm_dataset",
    )
    parser.add_argument(
        "--missingness-features",
        action="store_true",
        help="Include per-benchmark missingness indicators alongside score features.",
    )
    parser.add_argument(
        "--include-doc-benchmark-features",
        dest="include_doc_benchmark_features",
        action="store_true",
        help="Include document-reported benchmark score features.",
    )
    parser.add_argument(
        "--no-doc-benchmark-features",
        dest="include_doc_benchmark_features",
        action="store_false",
        help="Disable document-reported benchmark score features (metadata-only baseline).",
    )
    parser.add_argument(
        "--include-epoch-benchmark-features",
        dest="include_epoch_benchmark_features",
        action="store_true",
        help="Include Epoch benchmark-dataset score features (source_id=epoch_benchmark_data).",
    )
    parser.add_argument(
        "--no-epoch-benchmark-features",
        dest="include_epoch_benchmark_features",
        action="store_false",
        help="Disable Epoch benchmark-dataset score features.",
    )
    parser.add_argument(
        "--provider-features",
        dest="provider_features",
        action="store_true",
        help="Add one-hot provider metadata features from METR/Epoch organization labels.",
    )
    parser.add_argument(
        "--no-provider-features",
        dest="provider_features",
        action="store_false",
        help="Disable provider metadata features.",
    )
    parser.add_argument(
        "--provider-min-count",
        type=int,
        default=2,
        help="Minimum model count for a provider to get its own one-hot column.",
    )
    parser.add_argument(
        "--release-date-features",
        dest="release_date_features",
        action="store_true",
        help="Add release-date metadata features (days-since-origin + known indicator).",
    )
    parser.add_argument(
        "--no-release-date-features",
        dest="release_date_features",
        action="store_false",
        help="Disable release-date metadata features.",
    )
    parser.add_argument(
        "--tag-features",
        action="store_true",
        help="Add capability/format tag aggregates alongside benchmark features.",
    )
    parser.add_argument(
        "--tag-agg",
        choices=["median", "mean"],
        default="median",
    )
    parser.add_argument(
        "--tag-include-counts",
        action="store_true",
        help="Include tag coverage counts (number of benchmarks per tag).",
    )
    parser.add_argument(
        "--agentic-features",
        action="store_true",
        help="Add agentic composite aggregates alongside benchmark features.",
    )
    parser.add_argument(
        "--agentic-agg",
        choices=["median", "mean"],
        default="median",
    )
    parser.add_argument(
        "--agentic-include-counts",
        action="store_true",
        help="Include agentic composite coverage counts.",
    )
    parser.add_argument(
        "--skip-sensitivity-grid",
        action="store_true",
        help="Skip the alpha/min-count/max-feature sensitivity grid outputs.",
    )
    parser.add_argument(
        "--skip-influence-analysis",
        action="store_true",
        help="Skip leave-one-model influence analysis outputs.",
    )
    parser.set_defaults(
        include_doc_benchmark_features=True,
        include_epoch_benchmark_features=False,
        provider_features=True,
        release_date_features=True,
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    benchmark_records_path = resolve_benchmark_records_path(Path.cwd().resolve(), args.benchmark_records)
    benchmark_records = pd.read_csv(benchmark_records_path)
    doc_models = pd.read_csv(args.doc_models)
    epoch_matches = pd.read_csv(args.epoch_matches)
    metr_targets = _read_metr_horizons_external(Path(args.epoch_zip))
    metr_yaml_targets = _read_metr_horizons_from_yaml(Path(args.metr_yaml), Path(args.epoch_eci))
    if not metr_yaml_targets.empty:
        metr_targets = (
            pd.concat([metr_targets, metr_yaml_targets], ignore_index=True)
            .sort_values(["epoch_id_model_version", "source"], na_position="last")
            .drop_duplicates(subset=["epoch_id_model_version"], keep="first")
            .reset_index(drop=True)
        )
    metr_targets.to_csv(outdir / "metr_horizons_inventory.csv", index=False)

    _run_one(
        benchmark_records=benchmark_records,
        doc_models=doc_models,
        epoch_matches=epoch_matches,
        metr_targets=metr_targets,
        outdir=outdir,
        label="self_only",
        provider_model_filter=True,
        match_policy=args.match_policy,
        join_mode=args.join_mode,
        standardize_benchmarks=args.standardize_benchmarks,
        ctf_only=args.ctf_only,
        ctf_min_count=args.ctf_min_count,
        alpha=args.ridge_alpha,
        min_feature_count=args.min_feature_count,
        max_features=args.max_features,
        feature_mode=args.feature_mode,
        mf_rank=args.mf_rank,
        mf_reg=args.mf_reg,
        mf_max_iters=args.mf_max_iters,
        n_boot=args.n_boot,
        seed=args.seed,
        missingness_features=args.missingness_features,
        tag_features=args.tag_features,
        tag_agg=args.tag_agg,
        tag_include_counts=args.tag_include_counts,
        agentic_features=args.agentic_features,
        agentic_agg=args.agentic_agg,
        agentic_include_counts=args.agentic_include_counts,
        include_doc_benchmark_features=args.include_doc_benchmark_features,
        include_epoch_benchmark_features=args.include_epoch_benchmark_features,
        provider_features=args.provider_features,
        provider_min_count=args.provider_min_count,
        release_date_features=args.release_date_features,
        run_sensitivity_grid=not args.skip_sensitivity_grid,
        run_influence_analysis=not args.skip_influence_analysis,
    )
    _run_one(
        benchmark_records=benchmark_records,
        doc_models=doc_models,
        epoch_matches=epoch_matches,
        metr_targets=metr_targets,
        outdir=outdir,
        label="other_only",
        provider_model_filter=False,
        match_policy=args.match_policy,
        join_mode=args.join_mode,
        standardize_benchmarks=args.standardize_benchmarks,
        ctf_only=args.ctf_only,
        ctf_min_count=args.ctf_min_count,
        alpha=args.ridge_alpha,
        min_feature_count=args.min_feature_count,
        max_features=args.max_features,
        feature_mode=args.feature_mode,
        mf_rank=args.mf_rank,
        mf_reg=args.mf_reg,
        mf_max_iters=args.mf_max_iters,
        n_boot=args.n_boot,
        seed=args.seed,
        missingness_features=args.missingness_features,
        tag_features=args.tag_features,
        tag_agg=args.tag_agg,
        tag_include_counts=args.tag_include_counts,
        agentic_features=args.agentic_features,
        agentic_agg=args.agentic_agg,
        agentic_include_counts=args.agentic_include_counts,
        include_doc_benchmark_features=args.include_doc_benchmark_features,
        include_epoch_benchmark_features=args.include_epoch_benchmark_features,
        provider_features=args.provider_features,
        provider_min_count=args.provider_min_count,
        release_date_features=args.release_date_features,
        run_sensitivity_grid=not args.skip_sensitivity_grid,
        run_influence_analysis=not args.skip_influence_analysis,
    )
    _run_one(
        benchmark_records=benchmark_records,
        doc_models=doc_models,
        epoch_matches=epoch_matches,
        metr_targets=metr_targets,
        outdir=outdir,
        label="self_plus_other",
        provider_model_filter=None,
        match_policy=args.match_policy,
        join_mode=args.join_mode,
        standardize_benchmarks=args.standardize_benchmarks,
        ctf_only=args.ctf_only,
        ctf_min_count=args.ctf_min_count,
        alpha=args.ridge_alpha,
        min_feature_count=args.min_feature_count,
        max_features=args.max_features,
        feature_mode=args.feature_mode,
        mf_rank=args.mf_rank,
        mf_reg=args.mf_reg,
        mf_max_iters=args.mf_max_iters,
        n_boot=args.n_boot,
        seed=args.seed,
        missingness_features=args.missingness_features,
        tag_features=args.tag_features,
        tag_agg=args.tag_agg,
        tag_include_counts=args.tag_include_counts,
        agentic_features=args.agentic_features,
        agentic_agg=args.agentic_agg,
        agentic_include_counts=args.agentic_include_counts,
        include_doc_benchmark_features=args.include_doc_benchmark_features,
        include_epoch_benchmark_features=args.include_epoch_benchmark_features,
        provider_features=args.provider_features,
        provider_min_count=args.provider_min_count,
        release_date_features=args.release_date_features,
        run_sensitivity_grid=not args.skip_sensitivity_grid,
        run_influence_analysis=not args.skip_influence_analysis,
    )

    # Small run log.
    (outdir / "run_config.txt").write_text(
        "\n".join(
            [
                f"match_policy={args.match_policy}",
                f"join_mode={args.join_mode}",
                f"ridge_alpha={args.ridge_alpha}",
                f"min_feature_count={args.min_feature_count}",
                f"max_features={args.max_features}",
                f"feature_mode={args.feature_mode}",
                f"missingness_features={args.missingness_features}",
                f"include_doc_benchmark_features={args.include_doc_benchmark_features}",
                f"include_epoch_benchmark_features={args.include_epoch_benchmark_features}",
                f"provider_features={args.provider_features}",
                f"provider_min_count={args.provider_min_count}",
                f"release_date_features={args.release_date_features}",
                f"run_sensitivity_grid={not args.skip_sensitivity_grid}",
                f"run_influence_analysis={not args.skip_influence_analysis}",
                f"standardize_benchmarks={args.standardize_benchmarks}",
                f"ctf_only={args.ctf_only}",
                f"ctf_min_count={args.ctf_min_count}",
                f"tag_features={args.tag_features}",
                f"tag_agg={args.tag_agg}",
                f"tag_include_counts={args.tag_include_counts}",
                f"agentic_features={args.agentic_features}",
                f"agentic_agg={args.agentic_agg}",
                f"agentic_include_counts={args.agentic_include_counts}",
                f"mf_rank={args.mf_rank}",
                f"mf_reg={args.mf_reg}",
                f"mf_max_iters={args.mf_max_iters}",
                f"n_boot={args.n_boot}",
                f"seed={args.seed}",
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
