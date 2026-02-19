from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

try:
    from analysis.lib.eci import ECI_BENCHMARKS
    from analysis.lib.benchmark_tags import add_agentic_composites, add_tag_features, is_tag_feature
    from analysis.lib.dataset_paths import resolve_benchmark_records_path
    from analysis.lib.feature_matrix import add_missingness_indicators
    from analysis.lib.join_keys import select_benchmark_key
    from analysis.lib.normalization import (
        normalize_benchmark_key,
        normalize_epoch_model_version,
        normalize_score,
        rescale_percent_like_benchmarks,
    )
    from analysis.lib.stats_utils import metric_summary
except ModuleNotFoundError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from analysis.lib.eci import ECI_BENCHMARKS
    from analysis.lib.benchmark_tags import add_agentic_composites, add_tag_features, is_tag_feature
    from analysis.lib.dataset_paths import resolve_benchmark_records_path
    from analysis.lib.feature_matrix import add_missingness_indicators
    from analysis.lib.join_keys import select_benchmark_key
    from analysis.lib.normalization import (
        normalize_benchmark_key,
        normalize_epoch_model_version,
        normalize_score,
        rescale_percent_like_benchmarks,
    )
    from analysis.lib.stats_utils import metric_summary


def _metric_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return metric_summary(y_true, y_pred)


_DIAGNOSTIC_PATTERNS = (
    r"\bsycophancy\b",
    r"\bconsistency\b",
    r"\breward[- ]hacking\b",
    r"\bfaithfulness\b",
)

_PRIMARY_METRIC_PATTERNS = (
    r"\baccuracy\b",
    r"\bacc\b",
    r"\bscore\b",
    r"\bpass@?\d+\b",
    r"\bsuccess rate\b",
    r"\btasks passed\b",
    r"\bresolved\b",
    r"\bcorrect\b",
    r"\bwin rate\b",
    r"\belo\b",
    r"\bf1\b",
    r"\bexact match\b",
    r"\bem\b",
    r"\bpercentile\b",
    r"\bbest[- ]of[- ]k\b",
    r"\bbest[- ]of[- ]\d+\b",
)

_ECI_ROW_LABEL_DATE_RE = re.compile(r"\|\s*(\d{4}-\d{2}-\d{2})\s*$")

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


def _filter_primary_metric_rows(df: pd.DataFrame) -> pd.DataFrame:
    row_label_col = "row_label" if "row_label" in df.columns else "row_label_llm"
    metric_col = "llm_metric" if "llm_metric" in df.columns else "metric"
    if row_label_col not in df.columns and metric_col not in df.columns:
        return df

    labels = df[row_label_col].fillna("").astype(str) if row_label_col in df.columns else pd.Series("", index=df.index)
    metrics = df[metric_col].fillna("").astype(str) if metric_col in df.columns else pd.Series("", index=df.index)

    diag_re = re.compile("|".join(_DIAGNOSTIC_PATTERNS), flags=re.IGNORECASE)
    primary_re = re.compile("|".join(_PRIMARY_METRIC_PATTERNS), flags=re.IGNORECASE)

    is_diag = labels.str.contains(diag_re, regex=True) | metrics.str.contains(diag_re, regex=True)
    is_primary = labels.str.contains(primary_re, regex=True) | metrics.str.contains(primary_re, regex=True)
    is_blank = (labels.str.strip() == "") & (metrics.str.strip() == "")

    return df[(is_primary | is_blank) & ~is_diag].copy()


def _add_missingness_indicators(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    suffix: str = "__reported",
) -> tuple[pd.DataFrame, list[str]]:
    return add_missingness_indicators(df, feature_cols, suffix=suffix)


def _normalize_provider_name(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    key = re.sub(r"\s+", " ", text.lower())
    return _PROVIDER_ALIASES.get(key, text)


def _slugify_feature_token(value: object) -> str:
    token = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")
    return token or "unknown"


def _load_epoch_provider_lookup(epoch_index_path: Path) -> dict[str, str]:
    if not epoch_index_path.exists():
        return {}
    epoch = pd.read_csv(epoch_index_path)
    if "id_model_version" not in epoch.columns:
        return {}

    provider_col = None
    for candidate in ("Organization", "organization", "provider", "Provider"):
        if candidate in epoch.columns:
            provider_col = candidate
            break
    if provider_col is None:
        return {}

    out: dict[str, str] = {}
    for model_id, provider in zip(epoch["id_model_version"], epoch[provider_col]):
        key = str(model_id or "").strip()
        if not key:
            continue
        provider_name = _normalize_provider_name(provider)
        if not provider_name:
            continue
        out[key] = provider_name
        norm_key = normalize_epoch_model_version(key)
        if norm_key:
            out.setdefault(norm_key, provider_name)
    return out


def _add_epoch_provider_column(
    epoch_dataset: pd.DataFrame, *, epoch_index_path: Path | None = None
) -> pd.DataFrame:
    out = epoch_dataset.copy()
    if "provider" not in out.columns:
        out["provider"] = pd.Series(index=out.index, dtype=object)
    else:
        out["provider"] = out["provider"].astype(object)
    if epoch_index_path is None:
        return out
    lookup = _load_epoch_provider_lookup(epoch_index_path)
    if not lookup:
        return out
    mapped = out["id_model_version"].astype(str).map(lookup)
    missing = out["provider"].isna() | (out["provider"].astype(str).str.strip() == "")
    out.loc[missing, "provider"] = mapped.loc[missing]
    return out


def _add_metadata_features(
    epoch_dataset: pd.DataFrame,
    doc_features: pd.DataFrame,
    *,
    include_provider_features: bool,
    include_release_date_features: bool,
    provider_min_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, object]]:
    epoch_out = epoch_dataset.copy()
    doc_out = doc_features.copy()
    feature_cols: list[str] = []
    meta: dict[str, object] = {}

    if include_provider_features:
        epoch_provider = epoch_out.get("provider", pd.Series(index=epoch_out.index, dtype=object))
        doc_provider = doc_out.get("provider", pd.Series(index=doc_out.index, dtype=object))
        epoch_norm = epoch_provider.map(_normalize_provider_name)
        doc_norm = doc_provider.map(_normalize_provider_name)

        counts = epoch_norm[epoch_norm != ""].value_counts()
        keep_names = counts[counts >= max(1, int(provider_min_count))].index.tolist()
        if not keep_names:
            keep_names = counts.index.tolist()
        keep = set(keep_names)

        epoch_bucket = epoch_norm.where(epoch_norm.isin(keep), "Other").fillna("Other")
        doc_bucket = doc_norm.where(doc_norm.isin(keep), "Other").fillna("Other")

        categories = sorted([name for name in keep_names if name != "Other"])
        if not categories or epoch_bucket.eq("Other").any() or doc_bucket.eq("Other").any():
            categories = categories + ["Other"]

        provider_feature_cols: list[str] = []
        for category in categories:
            col = f"provider__{_slugify_feature_token(category)}"
            epoch_out[col] = (epoch_bucket == category).astype(float)
            doc_out[col] = (doc_bucket == category).astype(float)
            provider_feature_cols.append(col)

        feature_cols.extend(provider_feature_cols)
        meta["provider_feature_count"] = len(provider_feature_cols)
        meta["provider_feature_min_count"] = int(provider_min_count)

    if include_release_date_features:
        epoch_ts = pd.to_datetime(epoch_out.get("eci_release_date"), errors="coerce")
        doc_ts = pd.to_datetime(doc_out.get("doc_date"), errors="coerce")
        pooled = pd.concat([epoch_ts, doc_ts], axis=0).dropna()
        origin = pooled.min().normalize() if not pooled.empty else pd.Timestamp("1970-01-01")

        epoch_out["release_date_days_since_origin"] = (epoch_ts - origin).dt.total_seconds() / 86400.0
        doc_out["release_date_days_since_origin"] = (doc_ts - origin).dt.total_seconds() / 86400.0
        epoch_out["release_date_known"] = epoch_ts.notna().astype(float)
        doc_out["release_date_known"] = doc_ts.notna().astype(float)

        date_cols = ["release_date_days_since_origin", "release_date_known"]
        feature_cols.extend(date_cols)
        meta["release_date_origin"] = origin.strftime("%Y-%m-%d")

    return epoch_out, doc_out, feature_cols, meta


def _fraction_scale_benchmarks_from_epoch(
    benchmark_records: pd.DataFrame, *, join_mode: str, feature_cols: list[str] | None = None
) -> set[str]:
    epoch_cols = ["benchmark_canonical", "value", "unit"]
    for extra in ["benchmark_join_llm_dataset", "benchmark_join_llm_eval", "benchmark_join_key"]:
        if extra in benchmark_records.columns:
            epoch_cols.append(extra)
    epoch = benchmark_records[benchmark_records["source_id"] == "epoch_benchmark_data"][epoch_cols].copy()
    epoch["benchmark_join"] = select_benchmark_key(epoch, mode=join_mode).map(normalize_benchmark_key)
    if epoch["benchmark_join"].isna().all():
        epoch["benchmark_join"] = select_benchmark_key(epoch, mode="canonical").map(normalize_benchmark_key)
    if feature_cols:
        epoch = epoch[epoch["benchmark_join"].isin(set(feature_cols))]
    epoch["value_norm"] = epoch.apply(lambda r: normalize_score(r["value"], r["unit"]), axis=1)

    max_by_bench = epoch.groupby("benchmark_join")["value_norm"].max()
    return set(max_by_bench[max_by_bench <= 2.0].index)


def _release_date_from_eci_row_label(value: object) -> pd.Timestamp:
    text = str(value or "").strip()
    if not text:
        return pd.NaT
    match = _ECI_ROW_LABEL_DATE_RE.search(text)
    if not match:
        return pd.NaT
    return pd.to_datetime(match.group(1), errors="coerce")


def _load_epoch_release_dates(epoch_index_path: Path) -> dict[str, pd.Timestamp]:
    if not epoch_index_path.exists():
        return {}
    epoch = pd.read_csv(epoch_index_path)
    if "id_model_version" not in epoch.columns:
        return {}

    version_date = pd.to_datetime(epoch.get("Version release date"), errors="coerce")
    pub_date = pd.to_datetime(epoch.get("Publication date"), errors="coerce")
    release_date = version_date.where(version_date.notna(), pub_date)

    out: dict[str, pd.Timestamp] = {}
    for model_id, rel in zip(epoch["id_model_version"], release_date):
        if pd.isna(rel):
            continue
        key = str(model_id or "").strip()
        if not key:
            continue
        out[key] = rel
        norm_key = normalize_epoch_model_version(key)
        if norm_key:
            out.setdefault(norm_key, rel)
    return out


def _load_eci_targets(
    benchmark_records: pd.DataFrame, *, epoch_index_path: Path | None = None
) -> pd.DataFrame:
    targets = (
        benchmark_records[
            (benchmark_records["source_id"] == "epoch_capabilities_index")
            & (benchmark_records["benchmark_canonical"] == "ECI")
        ][["model_canonical", "value", "row_label"]]
        .rename(columns={"model_canonical": "id_model_version", "value": "eci"})
        .copy()
    )
    targets["id_model_version"] = targets["id_model_version"].astype(str).str.strip()
    targets["id_model_version"] = targets["id_model_version"].map(
        lambda s: normalize_epoch_model_version(s) or s
    )
    targets["eci_release_date"] = targets["row_label"].map(_release_date_from_eci_row_label)
    targets = targets.drop(columns=["row_label"])
    targets = targets.drop_duplicates(subset=["id_model_version"])

    if epoch_index_path is not None:
        release_lookup = _load_epoch_release_dates(epoch_index_path)
        if release_lookup:
            missing = targets["eci_release_date"].isna()
            if missing.any():
                targets.loc[missing, "eci_release_date"] = targets.loc[missing, "id_model_version"].map(
                    release_lookup
                )
    targets["eci_release_date"] = pd.to_datetime(targets["eci_release_date"], errors="coerce")
    return targets


def _build_epoch_training_set_eci_only(
    benchmark_records: pd.DataFrame,
    *,
    join_mode: str,
    epoch_index_path: Path | None = None,
    tag_features: bool = False,
    tag_agg: str = "median",
    tag_include_counts: bool = True,
    agentic_features: bool = False,
    agentic_agg: str = "median",
    agentic_include_counts: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    eci = _load_eci_targets(benchmark_records, epoch_index_path=epoch_index_path)

    epoch_cols = ["model_canonical", "benchmark_canonical", "value", "unit"]
    for extra in ["benchmark_join_llm_dataset", "benchmark_join_llm_eval", "benchmark_join_key"]:
        if extra in benchmark_records.columns:
            epoch_cols.append(extra)
    epoch = benchmark_records[benchmark_records["source_id"] == "epoch_benchmark_data"][epoch_cols].copy()
    epoch["benchmark_join"] = select_benchmark_key(epoch, mode=join_mode).map(normalize_benchmark_key)
    if epoch["benchmark_join"].isna().all():
        epoch["benchmark_join"] = select_benchmark_key(epoch, mode="canonical").map(normalize_benchmark_key)
    epoch["value_norm"] = epoch.apply(lambda r: normalize_score(r["value"], r["unit"]), axis=1)
    epoch = epoch[epoch["benchmark_join"].isin(ECI_BENCHMARKS)]

    epoch_agg = (
        epoch.groupby(["model_canonical", "benchmark_join"], as_index=False)["value_norm"].max()
    ).rename(columns={"model_canonical": "id_model_version"})

    x = epoch_agg.pivot(index="id_model_version", columns="benchmark_join", values="value_norm")
    x = x.reindex(columns=ECI_BENCHMARKS)
    dataset = eci.merge(x, on="id_model_version", how="left")
    dataset["n_benchmarks_with_scores"] = dataset[ECI_BENCHMARKS].notna().sum(axis=1)
    dataset["n_eci_benchmarks_with_scores"] = dataset["n_benchmarks_with_scores"]
    feature_cols = list(ECI_BENCHMARKS)
    if tag_features:
        tag_df, tag_cols = add_tag_features(
            epoch_agg,
            id_cols=["id_model_version"],
            benchmark_col="benchmark_join",
            value_col="value_norm",
            agg=tag_agg,
            include_counts=tag_include_counts,
        )
        if not tag_df.empty:
            dataset = dataset.merge(tag_df, on="id_model_version", how="left")
            tag_cols = [c for c in tag_cols if dataset[c].notna().any()]
            feature_cols += tag_cols
    if agentic_features:
        agentic_df, agentic_cols = add_agentic_composites(
            epoch_agg,
            id_cols=["id_model_version"],
            benchmark_col="benchmark_join",
            value_col="value_norm",
            agg=agentic_agg,
            include_counts=agentic_include_counts,
        )
        if not agentic_df.empty:
            dataset = dataset.merge(agentic_df, on="id_model_version", how="left")
            agentic_cols = [c for c in agentic_cols if dataset[c].notna().any()]
            feature_cols += agentic_cols
    return dataset, feature_cols


def _build_external_training_set(
    external_matrix_path: Path,
    eci_targets: pd.DataFrame,
    *,
    min_feature_count: int,
    tag_features: bool = False,
    tag_agg: str = "median",
    tag_include_counts: bool = True,
    agentic_features: bool = False,
    agentic_agg: str = "median",
    agentic_include_counts: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    external = pd.read_csv(external_matrix_path)
    required = {"model_canonical", "benchmark_join_key", "value_norm"}
    missing = required - set(external.columns)
    if missing:
        raise SystemExit(f"External matrix missing columns: {sorted(missing)}")

    external["benchmark_join_key"] = external["benchmark_join_key"].map(normalize_benchmark_key)
    external = external.dropna(subset=["model_canonical", "benchmark_join_key", "value_norm"]).copy()
    if external.empty:
        return eci_targets.copy(), []

    agg = (
        external.groupby(["model_canonical", "benchmark_join_key"], as_index=False)["value_norm"].max()
    )
    x = agg.pivot(index="model_canonical", columns="benchmark_join_key", values="value_norm")
    counts = x.notna().sum(axis=0).sort_values(ascending=False)
    feature_cols = counts[counts >= min_feature_count].index.tolist()
    if not feature_cols:
        feature_cols = counts[counts > 0].index.tolist()

    dataset = eci_targets.merge(
        x[feature_cols].reset_index().rename(columns={"model_canonical": "id_model_version"}),
        on="id_model_version",
        how="left",
    )
    dataset["n_benchmarks_with_scores"] = dataset[feature_cols].notna().sum(axis=1)
    dataset["n_eci_benchmarks_with_scores"] = dataset["n_benchmarks_with_scores"]
    if tag_features:
        tag_df, tag_cols = add_tag_features(
            agg,
            id_cols=["model_canonical"],
            benchmark_col="benchmark_join_key",
            value_col="value_norm",
            agg=tag_agg,
            include_counts=tag_include_counts,
        )
        if not tag_df.empty:
            tag_df = tag_df.rename(columns={"model_canonical": "id_model_version"})
            dataset = dataset.merge(tag_df, on="id_model_version", how="left")
            tag_cols = [c for c in tag_cols if dataset[c].notna().any()]
            feature_cols += tag_cols
    if agentic_features:
        agentic_df, agentic_cols = add_agentic_composites(
            agg,
            id_cols=["model_canonical"],
            benchmark_col="benchmark_join_key",
            value_col="value_norm",
            agg=agentic_agg,
            include_counts=agentic_include_counts,
        )
        if not agentic_df.empty:
            agentic_df = agentic_df.rename(columns={"model_canonical": "id_model_version"})
            dataset = dataset.merge(agentic_df, on="id_model_version", how="left")
            agentic_cols = [c for c in agentic_cols if dataset[c].notna().any()]
            feature_cols += agentic_cols
    return dataset, feature_cols


def _build_doc_training_features(
    benchmark_records: pd.DataFrame,
    doc_models: pd.DataFrame,
    epoch_matches: pd.DataFrame,
    *,
    join_mode: str,
    match_policy: str,
    feature_cols: list[str],
    tag_features: bool = False,
    tag_agg: str = "median",
    tag_include_counts: bool = True,
    tag_benchmark_allowlist: set[str] | None = None,
    agentic_features: bool = False,
    agentic_agg: str = "median",
    agentic_include_counts: bool = True,
    agentic_benchmark_allowlist: set[str] | None = None,
) -> pd.DataFrame:
    doc_features = _build_doc_report_features(
        benchmark_records,
        doc_models,
        provider_model_filter=None,
        join_mode=join_mode,
        doc_agg="max",
        feature_cols=feature_cols,
        tag_features=tag_features,
        tag_agg=tag_agg,
        tag_include_counts=tag_include_counts,
        tag_benchmark_allowlist=tag_benchmark_allowlist,
        agentic_features=agentic_features,
        agentic_agg=agentic_agg,
        agentic_include_counts=agentic_include_counts,
        agentic_benchmark_allowlist=agentic_benchmark_allowlist,
    )
    matches = _resolve_match_column(epoch_matches, match_policy=match_policy, provider_only=False)
    doc_features = doc_features.merge(
        matches[["source_id", "model_global", "provider_model", "epoch_id_model_version_selected"]],
        on=["source_id", "model_global", "provider_model"],
        how="left",
        validate="one_to_one",
    )
    doc_features = doc_features.dropna(subset=["epoch_id_model_version_selected"]).copy()
    doc_features["epoch_id_model_version_selected"] = doc_features["epoch_id_model_version_selected"].astype(str)

    bench_cols = [c for c in feature_cols if c in doc_features.columns]
    if not bench_cols:
        return pd.DataFrame(columns=["id_model_version"] + feature_cols)

    agg = (
        doc_features.groupby("epoch_id_model_version_selected", as_index=False)[bench_cols]
        .max()
        .rename(columns={"epoch_id_model_version_selected": "id_model_version"})
    )
    for col in feature_cols:
        if col not in agg.columns:
            agg[col] = np.nan
    return agg[["id_model_version"] + feature_cols]


def _infer_doc_only_feature_cols(
    benchmark_records: pd.DataFrame,
    doc_models: pd.DataFrame,
    epoch_matches: pd.DataFrame,
    *,
    join_mode: str,
    match_policy: str,
    min_feature_count: int,
    min_doc_count: int | None = None,
) -> list[str]:
    doc_features = _build_doc_report_features(
        benchmark_records,
        doc_models,
        provider_model_filter=None,
        join_mode=join_mode,
        doc_agg="max",
        feature_cols=[],
        tag_features=False,
        agentic_features=False,
    )
    matches = _resolve_match_column(epoch_matches, match_policy=match_policy, provider_only=False)
    doc_features = doc_features.merge(
        matches[["source_id", "model_global", "provider_model", "epoch_id_model_version_selected"]],
        on=["source_id", "model_global", "provider_model"],
        how="left",
        validate="one_to_one",
    )
    doc_features = doc_features.dropna(subset=["epoch_id_model_version_selected"]).copy()
    if doc_features.empty:
        return []

    id_cols = {
        "source_id",
        "provider",
        "doc_date",
        "model_global",
        "provider_model",
        "epoch_id_model_version_selected",
    }
    raw_feature_cols = [c for c in doc_features.columns if c not in id_cols]
    if not raw_feature_cols:
        return []

    # Optional coarse support filter by distinct document count before model-level
    # aggregation. This helps keep doc-only unions less sparse.
    if min_doc_count is not None and min_doc_count > 1:
        doc_level = doc_features.groupby("source_id", as_index=False)[raw_feature_cols].max()
        doc_counts = doc_level[raw_feature_cols].notna().sum(axis=0).sort_values(ascending=False)
        raw_feature_cols = doc_counts[doc_counts >= min_doc_count].index.tolist()
        if not raw_feature_cols:
            return []

    model_level = doc_features.groupby("epoch_id_model_version_selected", as_index=False)[raw_feature_cols].max()
    counts = model_level[raw_feature_cols].notna().sum(axis=0).sort_values(ascending=False)
    feature_cols = counts[counts >= min_feature_count].index.tolist()
    if not feature_cols:
        feature_cols = counts[counts > 0].index.tolist()
    return feature_cols


def _build_doc_only_training_set(
    benchmark_records: pd.DataFrame,
    doc_models: pd.DataFrame,
    epoch_matches: pd.DataFrame,
    *,
    join_mode: str,
    match_policy: str,
    epoch_index_path: Path | None = None,
    min_feature_count: int,
    tag_features: bool = False,
    tag_agg: str = "median",
    tag_include_counts: bool = True,
    agentic_features: bool = False,
    agentic_agg: str = "median",
    agentic_include_counts: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    eci_targets = _load_eci_targets(benchmark_records, epoch_index_path=epoch_index_path)
    base_feature_cols = _infer_doc_only_feature_cols(
        benchmark_records,
        doc_models,
        epoch_matches,
        join_mode=join_mode,
        match_policy=match_policy,
        min_feature_count=min_feature_count,
    )
    if not base_feature_cols:
        out = eci_targets.copy()
        out["n_benchmarks_with_scores"] = 0
        out["n_eci_benchmarks_with_scores"] = 0
        return out, []

    doc_features = _build_doc_training_features(
        benchmark_records,
        doc_models,
        epoch_matches,
        join_mode=join_mode,
        match_policy=match_policy,
        feature_cols=base_feature_cols,
        tag_features=tag_features,
        tag_agg=tag_agg,
        tag_include_counts=tag_include_counts,
        tag_benchmark_allowlist=set(base_feature_cols) if tag_features else None,
        agentic_features=agentic_features,
        agentic_agg=agentic_agg,
        agentic_include_counts=agentic_include_counts,
        agentic_benchmark_allowlist=set(base_feature_cols) if agentic_features else None,
    )
    if doc_features.empty:
        out = eci_targets.copy()
        for col in base_feature_cols:
            out[col] = np.nan
        out["n_benchmarks_with_scores"] = 0
        out["n_eci_benchmarks_with_scores"] = 0
        return out, base_feature_cols

    feature_cols = [c for c in doc_features.columns if c != "id_model_version"]
    out = eci_targets.merge(doc_features, on="id_model_version", how="left")
    out["n_benchmarks_with_scores"] = out[base_feature_cols].notna().sum(axis=1)
    out["n_eci_benchmarks_with_scores"] = out["n_benchmarks_with_scores"]
    return out, feature_cols


def _build_eci_training_set(
    benchmark_records: pd.DataFrame,
    *,
    join_mode: str,
    train_sources: str,
    doc_models: pd.DataFrame | None = None,
    epoch_matches: pd.DataFrame | None = None,
    match_policy: str,
    feature_set: str,
    external_matrix_path: Path,
    epoch_index_path: Path | None = None,
    min_feature_count: int,
    all_feature_mode: str = "union",
    doc_only_min_doc_count: int = 5,
    tag_features: bool = False,
    tag_agg: str = "median",
    tag_include_counts: bool = True,
    agentic_features: bool = False,
    agentic_agg: str = "median",
    agentic_include_counts: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    if train_sources == "docs_only":
        if doc_models is None or epoch_matches is None:
            raise ValueError("doc_models and epoch_matches are required when train_sources='docs_only'.")
        return _build_doc_only_training_set(
            benchmark_records,
            doc_models,
            epoch_matches,
            join_mode=join_mode,
            match_policy=match_policy,
            epoch_index_path=epoch_index_path,
            min_feature_count=min_feature_count,
            tag_features=tag_features,
            tag_agg=tag_agg,
            tag_include_counts=tag_include_counts,
            agentic_features=agentic_features,
            agentic_agg=agentic_agg,
            agentic_include_counts=agentic_include_counts,
        )

    if feature_set == "external_full":
        eci_targets = _load_eci_targets(benchmark_records, epoch_index_path=epoch_index_path)
        epoch_dataset, feature_cols = _build_external_training_set(
            external_matrix_path,
            eci_targets,
            min_feature_count=min_feature_count,
            tag_features=tag_features,
            tag_agg=tag_agg,
            tag_include_counts=tag_include_counts,
            agentic_features=agentic_features,
            agentic_agg=agentic_agg,
            agentic_include_counts=agentic_include_counts,
        )
    elif feature_set == "eci_only":
        epoch_dataset, feature_cols = _build_epoch_training_set_eci_only(
            benchmark_records,
            join_mode=join_mode,
            epoch_index_path=epoch_index_path,
            tag_features=tag_features,
            tag_agg=tag_agg,
            tag_include_counts=tag_include_counts,
            agentic_features=agentic_features,
            agentic_agg=agentic_agg,
            agentic_include_counts=agentic_include_counts,
        )
    else:
        raise ValueError(f"Unknown feature_set={feature_set!r}")

    if train_sources != "all":
        return epoch_dataset, feature_cols

    external_feature_cols = list(feature_cols)
    external_feature_set = set(external_feature_cols)

    if doc_models is None or epoch_matches is None:
        raise ValueError("doc_models and epoch_matches are required when train_sources='all'.")

    if all_feature_mode not in {"union", "external_vocab", "external_vocab_plus_docmin"}:
        raise ValueError(f"Unknown all_feature_mode={all_feature_mode!r}")
    if all_feature_mode in {"union", "external_vocab_plus_docmin"}:
        # Union-like modes: optionally expand external features with doc-only columns.
        # `external_vocab_plus_docmin` keeps this expansion sparse by requiring
        # document-level support.
        doc_only_raw_features = _infer_doc_only_feature_cols(
            benchmark_records,
            doc_models,
            epoch_matches,
            join_mode=join_mode,
            match_policy=match_policy,
            min_feature_count=min_feature_count,
            min_doc_count=doc_only_min_doc_count if all_feature_mode == "external_vocab_plus_docmin" else None,
        )
        if doc_only_raw_features:
            feature_cols = feature_cols + [c for c in doc_only_raw_features if c not in feature_cols]
            for col in feature_cols:
                if col not in epoch_dataset.columns:
                    epoch_dataset[col] = np.nan

    tag_allowlist = set([c for c in feature_cols if not is_tag_feature(c)]) if tag_features else None
    agentic_allowlist = set([c for c in feature_cols if not is_tag_feature(c)]) if agentic_features else None
    if feature_set != "eci_only":
        tag_allowlist = None
        agentic_allowlist = None
    doc_features = _build_doc_training_features(
        benchmark_records,
        doc_models,
        epoch_matches,
        join_mode=join_mode,
        match_policy=match_policy,
        feature_cols=feature_cols,
        tag_features=tag_features,
        tag_agg=tag_agg,
        tag_include_counts=tag_include_counts,
        tag_benchmark_allowlist=tag_allowlist,
        agentic_features=agentic_features,
        agentic_agg=agentic_agg,
        agentic_include_counts=agentic_include_counts,
        agentic_benchmark_allowlist=agentic_allowlist,
    )
    if doc_features.empty:
        return epoch_dataset, feature_cols

    epoch_features = epoch_dataset.set_index("id_model_version")[feature_cols]
    doc_features = doc_features.set_index("id_model_version")[feature_cols]
    all_index = epoch_features.index.union(doc_features.index)
    epoch_features = epoch_features.reindex(all_index)
    doc_features = doc_features.reindex(all_index)
    if all_feature_mode == "external_vocab_plus_docmin":
        # Keep external-vocab feature values anchored to the external matrix and
        # only source doc-only columns from release docs.
        combined = epoch_features.copy()
        doc_only_cols = [c for c in feature_cols if c not in external_feature_set]
        if doc_only_cols:
            combined.loc[:, doc_only_cols] = doc_features.loc[:, doc_only_cols]
    else:
        combined = pd.DataFrame(
            np.fmax(epoch_features.to_numpy(), doc_features.to_numpy()),
            index=all_index,
            columns=feature_cols,
        )
    out = epoch_dataset.drop(columns=feature_cols, errors="ignore").merge(
        combined.reset_index().rename(columns={"id_model_version": "id_model_version"}),
        on="id_model_version",
        how="left",
    )
    out["n_benchmarks_with_scores"] = out[feature_cols].notna().sum(axis=1)
    out["n_eci_benchmarks_with_scores"] = out["n_benchmarks_with_scores"]
    return out, feature_cols


def _fit_preprocessor(x: pd.DataFrame) -> tuple[SimpleImputer, StandardScaler, np.ndarray]:
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_imp = imputer.fit_transform(x)
    x_scaled = scaler.fit_transform(x_imp)
    return imputer, scaler, x_scaled


def _transform(prep: tuple[SimpleImputer, StandardScaler], x: pd.DataFrame) -> np.ndarray:
    imputer, scaler = prep
    x_imp = imputer.transform(x)
    return scaler.transform(x_imp)


def _select_alpha(dataset: pd.DataFrame, *, feature_cols: list[str], seed: int, cv_splits: int) -> float:
    x = dataset[feature_cols]
    y = dataset["eci"].to_numpy(float)
    prep = _fit_preprocessor(x)
    x_scaled = prep[2]

    alphas = np.logspace(-3, 3, 61)
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    model = RidgeCV(alphas=alphas, cv=cv)
    model.fit(x_scaled, y)
    return float(model.alpha_)


def _loo_predictions(dataset: pd.DataFrame, *, feature_cols: list[str], alpha: float) -> np.ndarray:
    x = dataset[feature_cols]
    y = dataset["eci"].to_numpy(float)
    n = len(dataset)
    preds = np.full(n, np.nan, dtype=float)
    for i in range(n):
        train = dataset.index[dataset.index != dataset.index[i]]
        test = dataset.index[i]
        prep = _fit_preprocessor(x.loc[train])
        x_train = prep[2]
        y_train = y[train.to_numpy(int)]
        model = Ridge(alpha=alpha)
        model.fit(x_train, y_train)
        x_test = _transform(prep[:2], x.loc[[test]])
        preds[i] = float(model.predict(x_test)[0])
    return preds


def _fit_full_model(
    dataset: pd.DataFrame, *, feature_cols: list[str], alpha: float
) -> tuple[tuple[SimpleImputer, StandardScaler], Ridge]:
    x = dataset[feature_cols]
    y = dataset["eci"].to_numpy(float)
    prep = _fit_preprocessor(x)
    x_scaled = prep[2]
    model = Ridge(alpha=alpha)
    model.fit(x_scaled, y)
    return prep[:2], model


def _build_doc_report_features(
    benchmark_records: pd.DataFrame,
    doc_models: pd.DataFrame,
    *,
    provider_model_filter: bool | None,
    join_mode: str,
    doc_agg: str,
    feature_cols: list[str],
    tag_features: bool = False,
    tag_agg: str = "median",
    tag_include_counts: bool = True,
    tag_benchmark_allowlist: set[str] | None = None,
    agentic_features: bool = False,
    agentic_agg: str = "median",
    agentic_include_counts: bool = True,
    agentic_benchmark_allowlist: set[str] | None = None,
) -> pd.DataFrame:
    doc_models_dedup = doc_models.copy()
    doc_models_dedup["_provider_model_sort"] = doc_models_dedup["provider_model"].astype(int)
    doc_models_dedup = (
        doc_models_dedup.sort_values(
            ["source_id", "model_reported", "_provider_model_sort"], ascending=[True, True, False]
        )
        .drop_duplicates(subset=["source_id", "model_reported"], keep="first")
        .drop(columns=["_provider_model_sort"])
    )

    ann = benchmark_records[benchmark_records["source_kind"] == "announcement"].copy()
    joined = ann.merge(
        doc_models_dedup[["source_id", "model_reported", "provider", "doc_date", "model_global", "provider_model"]],
        on=["source_id", "model_reported"],
        how="inner",
        validate="many_to_one",
    )
    if "provider" not in joined.columns:
        if "provider_y" in joined.columns:
            joined["provider"] = joined["provider_y"]
        elif "provider_x" in joined.columns:
            joined["provider"] = joined["provider_x"]
    if provider_model_filter is not None:
        joined = joined[joined["provider_model"] == provider_model_filter].copy()
    if doc_agg == "median":
        joined = _filter_primary_metric_rows(joined)

    joined["benchmark_join"] = select_benchmark_key(joined, mode=join_mode).map(normalize_benchmark_key)
    raw_feature_cols = [c for c in feature_cols if not is_tag_feature(c)]
    if raw_feature_cols:
        allowed = set(raw_feature_cols)
        joined = joined[joined["benchmark_join"].isin(allowed)]
    joined["value_norm"] = joined.apply(lambda r: normalize_score(r["value"], r["unit"]), axis=1)

    fraction_benchmarks = _fraction_scale_benchmarks_from_epoch(
        benchmark_records, join_mode=join_mode, feature_cols=raw_feature_cols
    )
    pct_like = (joined["benchmark_join"].isin(fraction_benchmarks)) & (joined["value_norm"] > 2.0)
    joined.loc[pct_like, "value_norm"] = joined.loc[pct_like, "value_norm"] / 100.0
    joined = rescale_percent_like_benchmarks(joined, value_col="value_norm", bench_col="benchmark_join")

    if doc_agg == "median":
        agg_fn = lambda s: float(np.nanmedian(s))
    elif doc_agg == "max":
        agg_fn = "max"
    else:
        raise ValueError(f"Unknown doc_agg={doc_agg!r}")
    agg = (
        joined.groupby(
            ["source_id", "provider", "doc_date", "model_global", "provider_model", "benchmark_join"],
            as_index=False,
        )["value_norm"].agg(agg_fn)
    )
    wide = agg.pivot(
        index=["source_id", "provider", "doc_date", "model_global", "provider_model"],
        columns="benchmark_join",
        values="value_norm",
    ).reset_index()
    if tag_features:
        tag_source = agg
        if tag_benchmark_allowlist is not None:
            tag_source = tag_source[tag_source["benchmark_join"].isin(tag_benchmark_allowlist)]
        tag_df, _tag_cols = add_tag_features(
            tag_source,
            id_cols=["source_id", "provider", "doc_date", "model_global", "provider_model"],
            benchmark_col="benchmark_join",
            value_col="value_norm",
            agg=tag_agg,
            include_counts=tag_include_counts,
        )
        if not tag_df.empty:
            wide = wide.merge(
                tag_df,
                on=["source_id", "provider", "doc_date", "model_global", "provider_model"],
                how="left",
            )
    if agentic_features:
        agentic_source = agg
        if agentic_benchmark_allowlist is not None:
            agentic_source = agentic_source[agentic_source["benchmark_join"].isin(agentic_benchmark_allowlist)]
        agentic_df, _agentic_cols = add_agentic_composites(
            agentic_source,
            id_cols=["source_id", "provider", "doc_date", "model_global", "provider_model"],
            benchmark_col="benchmark_join",
            value_col="value_norm",
            agg=agentic_agg,
            include_counts=agentic_include_counts,
        )
        if not agentic_df.empty:
            wide = wide.merge(
                agentic_df,
                on=["source_id", "provider", "doc_date", "model_global", "provider_model"],
                how="left",
            )

    for col in feature_cols:
        if col not in wide.columns:
            wide[col] = np.nan
    return wide


def _resolve_match_column(
    epoch_matches: pd.DataFrame, *, match_policy: str, provider_only: bool
) -> pd.DataFrame:
    matches = epoch_matches.copy()
    if provider_only:
        matches = matches[matches["provider_model"] == True].copy()  # noqa: E712
    if match_policy == "full":
        matches["epoch_id_model_version_selected"] = matches["epoch_id_model_version_full"]
    elif match_policy == "timewindow":
        matches["epoch_id_model_version_selected"] = matches["epoch_id_model_version_timewindow"]
    elif match_policy == "timewindow_or_full":
        matches["epoch_id_model_version_selected"] = matches["epoch_id_model_version_timewindow"]
        missing = matches["epoch_id_model_version_selected"].isna()
        matches.loc[missing, "epoch_id_model_version_selected"] = matches.loc[missing, "epoch_id_model_version_full"]
    else:
        raise ValueError(f"Unknown match_policy={match_policy!r}")
    return matches


def _stable_bootstrap_seed(base_seed: int, *parts: object) -> int:
    key = "|".join(str(p) for p in parts)
    digest = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16)
    return int((base_seed + digest) % (2**32 - 1))


def _select_temporal_training_set(
    epoch_dataset: pd.DataFrame,
    *,
    doc_date: object,
    target_model_id: str | None,
    temporal_external_train: bool,
    min_train_models: int,
    fallback_to_full: bool,
) -> tuple[pd.DataFrame, dict[str, object]]:
    full = epoch_dataset.dropna(subset=["eci"]).copy()
    doc_ts = pd.to_datetime(doc_date, errors="coerce")
    target = str(target_model_id or "").strip()

    meta: dict[str, object] = {
        "train_cutoff_date": doc_ts.strftime("%Y-%m-%d") if pd.notna(doc_ts) else None,
        "temporal_filter_applied": False,
        "temporal_fallback_full": False,
        "temporal_reason": "full",
        "n_train_models_before_target_exclusion": 0,
        "n_train_models": 0,
    }

    candidate = full
    if temporal_external_train:
        if pd.isna(doc_ts):
            meta["temporal_reason"] = "missing_doc_date"
        elif "eci_release_date" not in full.columns:
            meta["temporal_reason"] = "missing_release_date_column"
        else:
            rel = pd.to_datetime(full["eci_release_date"], errors="coerce")
            candidate = full.loc[rel.notna() & (rel < doc_ts)].copy()
            meta["temporal_filter_applied"] = True
            meta["temporal_reason"] = "strict_before_doc_date"

    meta["n_train_models_before_target_exclusion"] = int(len(candidate))
    if target:
        candidate = candidate[candidate["id_model_version"].astype(str) != target].copy()
    meta["n_train_models"] = int(len(candidate))

    if len(candidate) >= min_train_models or not fallback_to_full:
        return candidate, meta

    fallback = full
    if target:
        fallback = fallback[fallback["id_model_version"].astype(str) != target].copy()
    meta["temporal_fallback_full"] = True
    meta["temporal_reason"] = f"{meta['temporal_reason']}|fallback_full"
    meta["n_train_models"] = int(len(fallback))
    return fallback, meta


def _bootstrap_doc_predictions(
    epoch_dataset: pd.DataFrame,
    doc_features: pd.DataFrame,
    *,
    feature_cols: list[str],
    alpha: float,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x_doc = doc_features[feature_cols]
    preds = np.full((len(doc_features), n_boot), np.nan, dtype=float)
    if epoch_dataset.empty:
        return preds
    x_epoch = epoch_dataset[feature_cols]
    y_epoch = epoch_dataset["eci"].to_numpy(float)

    for b in range(n_boot):
        boot_idx = rng.choice(len(epoch_dataset), size=len(epoch_dataset), replace=True)
        x_boot = x_epoch.iloc[boot_idx]
        y_boot = y_epoch[boot_idx]
        prep = _fit_preprocessor(x_boot)
        model = Ridge(alpha=alpha)
        model.fit(prep[2], y_boot)
        x_doc_scaled = _transform(prep[:2], x_doc)
        preds[:, b] = model.predict(x_doc_scaled)
    return preds


def _rowwise_nan_quantile(values: np.ndarray, q: float) -> np.ndarray:
    out = np.full(values.shape[0], np.nan, dtype=float)
    for i in range(values.shape[0]):
        row = values[i, :]
        if np.isfinite(row).any():
            out[i] = float(np.nanquantile(row, q))
    return out


def _influence_epoch_training_points(
    epoch_dataset: pd.DataFrame,
    doc_features: pd.DataFrame,
    *,
    feature_cols: list[str],
    alpha: float,
    outpath: Path,
    max_rows: int = 200,
) -> None:
    prep_full, model_full = _fit_full_model(epoch_dataset, feature_cols=feature_cols, alpha=alpha)
    base = model_full.predict(_transform(prep_full, doc_features[feature_cols]))

    rows: list[dict] = []
    for i, mid in enumerate(epoch_dataset["id_model_version"].astype(str).tolist()):
        reduced = epoch_dataset[epoch_dataset["id_model_version"] != mid]
        if len(reduced) < 5:
            continue
        prep, model = _fit_full_model(reduced, feature_cols=feature_cols, alpha=alpha)
        pred = model.predict(_transform(prep, doc_features[feature_cols]))
        delta = pred - base
        rows.append(
            {
                "omitted_epoch_model": mid,
                "max_abs_delta_doc_pred": float(np.max(np.abs(delta))),
                "mean_abs_delta_doc_pred": float(np.mean(np.abs(delta))),
            }
        )
        if (i + 1) % 250 == 0:
            pass

    df = pd.DataFrame(rows).sort_values("max_abs_delta_doc_pred", ascending=False)
    df.head(max_rows).to_csv(outpath, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Uncertainty analysis for doc→ECI predictions.")
    parser.add_argument(
        "--benchmark-records",
        default="data/processed/llm_flash_full/benchmark_records_llm_joined.csv",
    )
    parser.add_argument("--doc-models", default="data/processed/analysis/doc_models.csv")
    parser.add_argument("--epoch-matches", default="data/processed/analysis/doc_model_global_epoch_matches.csv")
    parser.add_argument("--epoch-index", default="data/raw/epoch_capabilities_index.csv")
    parser.add_argument("--outdir", default="data/processed/analysis_results/eci_prediction_uncertainty")
    parser.add_argument("--cv-seed", type=int, default=7)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--match-policy", choices=["full", "timewindow", "timewindow_or_full"], default="full")
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--boot-seed", type=int, default=11)
    parser.add_argument(
        "--missingness-features",
        action="store_true",
        help="Include per-benchmark missingness indicators alongside score features.",
    )
    parser.add_argument(
        "--provider-features",
        dest="provider_features",
        action="store_true",
        help="Add one-hot provider metadata features using Epoch organization labels.",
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
        help="Minimum Epoch training-model count for a provider to get its own one-hot column.",
    )
    parser.add_argument(
        "--release-date-features",
        dest="release_date_features",
        action="store_true",
        help="Add release-date metadata features (days-since-origin and known-date indicator).",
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
        "--join-mode",
        choices=["auto", "llm_dataset", "llm_eval", "canonical", "heuristic"],
        default="llm_dataset",
    )
    parser.add_argument(
        "--feature-set",
        choices=["eci_only", "external_full"],
        default="external_full",
        help="Feature set for ECI prediction (ECI constituents only, or full external benchmark matrix).",
    )
    parser.add_argument(
        "--external-matrix",
        default="data/processed/analysis/external_model_benchmark_matrix.csv",
        help="External model×benchmark matrix for full-feature ECI training.",
    )
    parser.add_argument(
        "--min-feature-count",
        type=int,
        default=1,
        help="Minimum number of models reporting a benchmark to keep it as a feature.",
    )
    parser.add_argument(
        "--eci-train-sources",
        choices=["epoch_only", "docs_only", "all"],
        default="epoch_only",
        help="Training sources for ECI model: Epoch benchmark data only, release docs only, or max-combined all sources mapped to Epoch IDs.",
    )
    parser.add_argument(
        "--all-feature-mode",
        choices=["union", "external_vocab", "external_vocab_plus_docmin"],
        default="union",
        help=(
            "When --eci-train-sources=all: use a true union with doc-only features, "
            "constrain to the external feature vocabulary only, or add only doc-only "
            "features that meet a minimum document-support threshold while keeping "
            "external-vocab feature values anchored to external data."
        ),
    )
    parser.add_argument(
        "--doc-only-min-doc-count",
        type=int,
        default=5,
        help=(
            "Minimum number of distinct documents required for a doc-only feature to "
            "be added when --all-feature-mode=external_vocab_plus_docmin."
        ),
    )
    parser.add_argument(
        "--doc-agg",
        choices=["max", "median"],
        default="max",
        help="Aggregation for multiple reported scores per benchmark within a document.",
    )
    parser.add_argument(
        "--min-train-models",
        type=int,
        default=5,
        help="Minimum number of training models required after temporal filtering.",
    )
    parser.add_argument(
        "--temporal-external-train",
        dest="temporal_external_train",
        action="store_true",
        help="Use only external training models released strictly before each document date.",
    )
    parser.add_argument(
        "--no-temporal-external-train",
        dest="temporal_external_train",
        action="store_false",
        help="Disable release-date filtering of external ECI training rows.",
    )
    parser.add_argument(
        "--temporal-fallback-full",
        dest="temporal_fallback_full",
        action="store_true",
        help="Fallback to full training set (still excluding target model) if temporal subset is too small.",
    )
    parser.add_argument(
        "--no-temporal-fallback-full",
        dest="temporal_fallback_full",
        action="store_false",
        help="Do not fallback to full training set when temporal subset is small.",
    )
    parser.set_defaults(
        temporal_external_train=True,
        temporal_fallback_full=True,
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

    epoch_dataset, feature_cols = _build_eci_training_set(
        benchmark_records,
        join_mode=args.join_mode,
        train_sources=args.eci_train_sources,
        doc_models=doc_models,
        epoch_matches=epoch_matches,
        match_policy=args.match_policy,
        feature_set=args.feature_set,
        external_matrix_path=Path(args.external_matrix),
        epoch_index_path=Path(args.epoch_index),
        min_feature_count=args.min_feature_count,
        all_feature_mode=args.all_feature_mode,
        doc_only_min_doc_count=args.doc_only_min_doc_count,
        tag_features=args.tag_features,
        tag_agg=args.tag_agg,
        tag_include_counts=args.tag_include_counts,
        agentic_features=args.agentic_features,
        agentic_agg=args.agentic_agg,
        agentic_include_counts=args.agentic_include_counts,
    )
    epoch_index_path = Path(args.epoch_index)
    if "eci_release_date" not in epoch_dataset.columns:
        epoch_dataset["eci_release_date"] = pd.NaT
    epoch_dataset["eci_release_date"] = pd.to_datetime(epoch_dataset["eci_release_date"], errors="coerce")
    epoch_dataset = _add_epoch_provider_column(epoch_dataset, epoch_index_path=epoch_index_path)

    base_feature_cols = feature_cols
    if args.missingness_features:
        epoch_dataset, feature_cols = _add_missingness_indicators(epoch_dataset, base_feature_cols)
    if epoch_dataset.empty:
        raise SystemExit("Epoch training set is empty; check epoch_capabilities_index/epoch_benchmark_data inputs.")
    if not feature_cols and not args.provider_features and not args.release_date_features:
        raise SystemExit("No feature columns available for ECI prediction.")

    # Doc report features (provider + competitor rows) + mapping to Epoch ECI targets.
    doc_features_all = _build_doc_report_features(
        benchmark_records,
        doc_models,
        provider_model_filter=None,
        join_mode=args.join_mode,
        doc_agg=args.doc_agg,
        feature_cols=base_feature_cols,
        tag_features=args.tag_features,
        tag_agg=args.tag_agg,
        tag_include_counts=args.tag_include_counts,
        tag_benchmark_allowlist=set([c for c in base_feature_cols if not is_tag_feature(c)])
        if args.feature_set == "eci_only"
        else None,
        agentic_features=args.agentic_features,
        agentic_agg=args.agentic_agg,
        agentic_include_counts=args.agentic_include_counts,
        agentic_benchmark_allowlist=set([c for c in base_feature_cols if not is_tag_feature(c)])
        if args.feature_set == "eci_only"
        else None,
    )
    matches_all = _resolve_match_column(epoch_matches, match_policy=args.match_policy, provider_only=False)
    doc_features_all = doc_features_all.merge(
        matches_all[["source_id", "model_global", "provider_model", "epoch_id_model_version_selected"]],
        on=["source_id", "model_global", "provider_model"],
        how="left",
        validate="one_to_one",
    )

    targets = _load_eci_targets(benchmark_records, epoch_index_path=epoch_index_path).rename(
        columns={"id_model_version": "epoch_id_model_version_selected"}
    )
    doc_features_all = doc_features_all.merge(targets, on="epoch_id_model_version_selected", how="left")
    bench_cols = [c for c in base_feature_cols if not is_tag_feature(c)]
    doc_features_all["n_doc_benchmarks_with_scores_doc"] = doc_features_all[bench_cols].notna().sum(axis=1)
    doc_features_all["n_eci_benchmarks_with_scores_doc"] = doc_features_all["n_doc_benchmarks_with_scores_doc"]
    if args.missingness_features:
        doc_features_all, _ = _add_missingness_indicators(doc_features_all, base_feature_cols)

    metadata_feature_cols: list[str] = []
    metadata_meta: dict[str, object] = {}
    if args.provider_features or args.release_date_features:
        epoch_dataset, doc_features_all, metadata_feature_cols, metadata_meta = _add_metadata_features(
            epoch_dataset,
            doc_features_all,
            include_provider_features=args.provider_features,
            include_release_date_features=args.release_date_features,
            provider_min_count=args.provider_min_count,
        )
    feature_cols = feature_cols + [c for c in metadata_feature_cols if c not in feature_cols]
    if not feature_cols:
        raise SystemExit("No feature columns available for ECI prediction.")

    usable = doc_features_all.dropna(subset=["eci", "epoch_id_model_version_selected"]).copy()

    if usable.empty:
        raise SystemExit("No doc×model rows could be matched to an Epoch ECI target.")

    alpha = _select_alpha(epoch_dataset, feature_cols=feature_cols, seed=args.cv_seed, cv_splits=args.cv_splits)
    (outdir / "chosen_alpha.txt").write_text(f"alpha={alpha}\n")

    # Epoch-side LOO diagnostics.
    epoch_pred_loo = _loo_predictions(epoch_dataset.reset_index(drop=True), feature_cols=feature_cols, alpha=alpha)
    epoch_out = epoch_dataset[["id_model_version", "eci", "n_eci_benchmarks_with_scores"]].copy()
    if "n_benchmarks_with_scores" in epoch_dataset.columns:
        epoch_out["n_benchmarks_with_scores"] = epoch_dataset["n_benchmarks_with_scores"]
    epoch_out["eci_pred_loo"] = epoch_pred_loo
    epoch_out["residual_loo"] = epoch_out["eci_pred_loo"] - epoch_out["eci"]
    epoch_out.to_csv(outdir / "epoch_eci_pred_loo.csv", index=False)
    epoch_metrics = _metric_summary(epoch_out["eci"].to_numpy(float), epoch_out["eci_pred_loo"].to_numpy(float))
    pd.DataFrame([epoch_metrics]).to_csv(outdir / "epoch_eci_pred_loo_metrics.csv", index=False)

    # Cross-fit doc predictions with release-date filtering:
    # train on models released strictly before the doc date, excluding the target model.
    usable = usable.reset_index(drop=True)
    usable["doc_date_ts"] = pd.to_datetime(usable["doc_date"], errors="coerce")
    usable["eci_pred_crossfit"] = np.nan
    usable["eci_pred_crossfit_fallback_full"] = False
    usable["eci_temporal_filter_applied"] = False
    usable["eci_temporal_fallback_full"] = False
    usable["eci_temporal_reason"] = ""
    usable["eci_train_cutoff_date"] = usable["doc_date_ts"].dt.strftime("%Y-%m-%d")
    usable["n_train_models_temporal"] = np.nan
    usable["n_train_models_before_target_exclusion"] = np.nan

    boot_preds = np.full((len(usable), args.n_boot), np.nan, dtype=float)
    grouped = usable.groupby(["doc_date", "epoch_id_model_version_selected"], dropna=False).groups
    for (doc_date, target_mid), row_idx in grouped.items():
        idx = np.array(sorted(list(row_idx)), dtype=int)
        train, meta = _select_temporal_training_set(
            epoch_dataset,
            doc_date=doc_date,
            target_model_id=target_mid,
            temporal_external_train=args.temporal_external_train,
            min_train_models=args.min_train_models,
            fallback_to_full=args.temporal_fallback_full,
        )
        usable.loc[idx, "eci_temporal_filter_applied"] = bool(meta["temporal_filter_applied"])
        usable.loc[idx, "eci_temporal_fallback_full"] = bool(meta["temporal_fallback_full"])
        usable.loc[idx, "eci_pred_crossfit_fallback_full"] = bool(meta["temporal_fallback_full"])
        usable.loc[idx, "eci_temporal_reason"] = str(meta["temporal_reason"])
        usable.loc[idx, "eci_train_cutoff_date"] = meta["train_cutoff_date"]
        usable.loc[idx, "n_train_models_temporal"] = float(meta["n_train_models"])
        usable.loc[idx, "n_train_models_before_target_exclusion"] = float(
            meta["n_train_models_before_target_exclusion"]
        )

        if len(train) < 2:
            continue

        prep, model = _fit_full_model(train, feature_cols=feature_cols, alpha=alpha)
        x_group = usable.loc[idx, feature_cols]
        usable.loc[idx, "eci_pred_crossfit"] = model.predict(_transform(prep, x_group))

        group_seed = _stable_bootstrap_seed(args.boot_seed, doc_date, target_mid)
        boot_group = _bootstrap_doc_predictions(
            train,
            usable.loc[idx],
            feature_cols=feature_cols,
            alpha=alpha,
            n_boot=args.n_boot,
            seed=group_seed,
        )
        boot_preds[idx, :] = boot_group

    usable["eci_residual_crossfit"] = usable["eci_pred_crossfit"] - usable["eci"]

    # Bootstrap prediction intervals (parameter + training-sample uncertainty).
    usable["eci_pred_p50"] = _rowwise_nan_quantile(boot_preds, 0.50)
    usable["eci_pred_p05"] = _rowwise_nan_quantile(boot_preds, 0.05)
    usable["eci_pred_p95"] = _rowwise_nan_quantile(boot_preds, 0.95)

    # Predictive interval: add sampled LOO residuals (model misspecification).
    rng = np.random.default_rng(args.boot_seed + 1)
    residuals = epoch_out["residual_loo"].dropna().to_numpy(float)
    if residuals.size:
        noise = rng.choice(residuals, size=boot_preds.shape, replace=True)
        boot_predictive = boot_preds + noise
        usable["eci_pred_predictive_p50"] = _rowwise_nan_quantile(boot_predictive, 0.50)
        usable["eci_pred_predictive_p05"] = _rowwise_nan_quantile(boot_predictive, 0.05)
        usable["eci_pred_predictive_p95"] = _rowwise_nan_quantile(boot_predictive, 0.95)

    usable_sorted = usable.sort_values(["provider", "doc_date", "source_id", "model_global"])
    usable_sorted.to_csv(outdir / "doc_eci_predictions_uncertainty_all_docs.csv", index=False)
    usable_sorted[usable_sorted["provider_model"] == True].to_csv(  # noqa: E712
        outdir / "doc_eci_predictions_uncertainty.csv", index=False
    )

    # Influence of individual epoch training points on doc predictions.
    _influence_epoch_training_points(
        epoch_dataset,
        usable,
        feature_cols=feature_cols,
        alpha=alpha,
        outpath=outdir / "epoch_training_point_influence_on_docs_top.csv",
    )

    # Run log.
    (outdir / "run_config.txt").write_text(
        "\n".join(
            [
                f"match_policy={args.match_policy}",
                f"feature_set={args.feature_set}",
                f"eci_train_sources={args.eci_train_sources}",
                f"all_feature_mode={args.all_feature_mode}",
                f"doc_only_min_doc_count={args.doc_only_min_doc_count}",
                f"min_feature_count={args.min_feature_count}",
                f"missingness_features={args.missingness_features}",
                f"provider_features={args.provider_features}",
                f"provider_min_count={args.provider_min_count}",
                f"release_date_features={args.release_date_features}",
                f"metadata_feature_count={len(metadata_feature_cols)}",
                f"release_date_origin={metadata_meta.get('release_date_origin')}",
                f"doc_agg={args.doc_agg}",
                f"temporal_external_train={args.temporal_external_train}",
                f"temporal_fallback_full={args.temporal_fallback_full}",
                f"min_train_models={args.min_train_models}",
                f"alpha={alpha}",
                f"n_boot={args.n_boot}",
                f"boot_seed={args.boot_seed}",
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
