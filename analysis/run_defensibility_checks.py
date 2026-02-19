from __future__ import annotations

"""Defensibility checks for ECI/METR incremental value, overlap dose-response, and provider effects."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

try:
    from analysis.lib.dataset_paths import resolve_benchmark_records_path
    from analysis.lib.metr_training import (
        HorizonDataset,
        build_metr_dataset,
        read_metr_horizons_external,
        read_metr_horizons_from_yaml,
        select_features,
    )
    from analysis.lib.stats_utils import (
        metric_summary,
        paired_bootstrap_delta_ci,
        paired_permutation_pvalue,
    )
except ModuleNotFoundError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from analysis.lib.dataset_paths import resolve_benchmark_records_path  # type: ignore
    from analysis.lib.metr_training import (  # type: ignore
        HorizonDataset,
        build_metr_dataset,
        read_metr_horizons_external,
        read_metr_horizons_from_yaml,
        select_features,
    )
    from analysis.lib.stats_utils import (  # type: ignore
        metric_summary,
        paired_bootstrap_delta_ci,
        paired_permutation_pvalue,
    )


def _coerce_bool(series: pd.Series) -> pd.Series:
    def parse(v: object) -> bool:
        if pd.isna(v):
            return False
        txt = str(v).strip().lower()
        return txt in {"1", "true", "t", "yes", "y"}

    return series.map(parse)


def _paired_comparison(
    *,
    name: str,
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    key_cols: list[str],
    y_col: str,
    pred_col: str,
    n_boot: int,
    n_perm: int,
    seed: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    a_cols = key_cols + [y_col, pred_col]
    b_cols = key_cols + [y_col, pred_col]
    joined = df_a[a_cols].merge(df_b[b_cols], on=key_cols, suffixes=("_a", "_b"), how="inner")
    joined = joined.dropna(subset=[f"{y_col}_a", f"{y_col}_b", f"{pred_col}_a", f"{pred_col}_b"]).copy()
    joined = joined[joined[f"{y_col}_a"].notna() & joined[f"{y_col}_b"].notna()]
    if joined.empty:
        return {"comparison": name, "n_pairs": 0}, joined

    # Use y from side a; y must be equal by construction.
    y_true = joined[f"{y_col}_a"].to_numpy(float)
    pred_a = joined[f"{pred_col}_a"].to_numpy(float)
    pred_b = joined[f"{pred_col}_b"].to_numpy(float)

    met_a = metric_summary(y_true, pred_a)
    met_b = metric_summary(y_true, pred_b)
    ci = paired_bootstrap_delta_ci(y_true, pred_a, pred_b, n_boot=n_boot, seed=seed)

    abs_a = np.abs(pred_a - y_true)
    abs_b = np.abs(pred_b - y_true)
    se_a = (pred_a - y_true) ** 2
    se_b = (pred_b - y_true) ** 2

    out = {
        "comparison": name,
        "n_pairs": int(len(joined)),
        "rmse_a": met_a["rmse"],
        "rmse_b": met_b["rmse"],
        "delta_rmse_b_minus_a": met_b["rmse"] - met_a["rmse"],
        "delta_rmse_ci_low": ci["delta_rmse"][0],
        "delta_rmse_ci_high": ci["delta_rmse"][1],
        "mae_a": met_a["mae"],
        "mae_b": met_b["mae"],
        "delta_mae_b_minus_a": met_b["mae"] - met_a["mae"],
        "delta_mae_ci_low": ci["delta_mae"][0],
        "delta_mae_ci_high": ci["delta_mae"][1],
        "r2_a": met_a["r2"],
        "r2_b": met_b["r2"],
        "delta_r2_b_minus_a": met_b["r2"] - met_a["r2"],
        "delta_r2_ci_low": ci["delta_r2"][0],
        "delta_r2_ci_high": ci["delta_r2"][1],
        "paired_abs_error_improved_fraction_b": float(np.mean(abs_b < abs_a)),
        "paired_mse_improved_fraction_b": float(np.mean(se_b < se_a)),
        "paired_abs_error_perm_pvalue": paired_permutation_pvalue(abs_b - abs_a, n_perm=n_perm, seed=seed + 1),
        "paired_mse_perm_pvalue": paired_permutation_pvalue(se_b - se_a, n_perm=n_perm, seed=seed + 2),
    }
    return out, joined


def _safe_qcut(series: pd.Series, q: int) -> pd.Series:
    clean = pd.to_numeric(series, errors="coerce")
    if clean.dropna().nunique() < 2:
        return pd.Series(index=series.index, dtype=object)
    return pd.qcut(clean, q=q, duplicates="drop")


def _dose_response_table(
    *,
    df: pd.DataFrame,
    value_col: str,
    error_col: str,
    residual_col: str,
    q: int = 5,
) -> tuple[pd.DataFrame, dict[str, float]]:
    work = df[[value_col, error_col, residual_col]].copy()
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work[error_col] = pd.to_numeric(work[error_col], errors="coerce")
    work[residual_col] = pd.to_numeric(work[residual_col], errors="coerce")
    work = work.dropna()
    if work.empty:
        return pd.DataFrame(), {
            "n": 0,
            "spearman_abs_error": float("nan"),
            "spearman_residual": float("nan"),
        }

    bins = _safe_qcut(work[value_col], q=q)
    work = work.assign(bin=bins.astype(str))
    grouped = (
        work.groupby("bin", dropna=False, as_index=False)
        .agg(
            n=("bin", "size"),
            overlap_min=(value_col, "min"),
            overlap_median=(value_col, "median"),
            overlap_max=(value_col, "max"),
            mean_abs_error=(error_col, "mean"),
            median_abs_error=(error_col, "median"),
            mean_residual=(residual_col, "mean"),
            median_residual=(residual_col, "median"),
        )
        .sort_values("overlap_median")
    )
    corr_abs = float(work[value_col].corr(work[error_col], method="spearman"))
    corr_res = float(work[value_col].corr(work[residual_col], method="spearman"))
    summary = {"n": int(len(work)), "spearman_abs_error": corr_abs, "spearman_residual": corr_res}
    return grouped, summary


def _prepare_provider_design(
    df: pd.DataFrame,
    *,
    provider_col: str,
    controls: list[str],
    baseline_provider: str | None = None,
) -> tuple[pd.DataFrame, pd.Series, str]:
    work = df.copy()
    work[provider_col] = work[provider_col].astype(str).str.strip()
    for col in controls:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=[provider_col] + controls + ["residual"])
    if work.empty:
        return pd.DataFrame(), pd.Series(dtype=float), ""

    providers = sorted([p for p in work[provider_col].unique() if p and p.lower() != "nan"])
    if not providers:
        return pd.DataFrame(), pd.Series(dtype=float), ""
    if baseline_provider is None or baseline_provider not in providers:
        baseline_provider = "OpenAI" if "OpenAI" in providers else providers[0]

    dummies = pd.get_dummies(work[provider_col], prefix="provider", dtype=float)
    baseline_col = f"provider_{baseline_provider}"
    if baseline_col in dummies.columns:
        dummies = dummies.drop(columns=[baseline_col])
    design = pd.concat([dummies, work[controls]], axis=1)
    design = design.fillna(design.median()).astype(float)
    design.insert(0, "intercept", 1.0)
    return design, work["residual"].astype(float), baseline_provider


def _fit_linear_coefficients(x: pd.DataFrame, y: pd.Series) -> pd.Series:
    if x.empty or y.empty:
        return pd.Series(dtype=float)
    beta, *_ = np.linalg.lstsq(x.to_numpy(float), y.to_numpy(float), rcond=None)
    return pd.Series(beta, index=x.columns)


def _bootstrap_provider_effects(
    *,
    design: pd.DataFrame,
    y: pd.Series,
    n_boot: int,
    seed: int,
    cluster_labels: pd.Series | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = list(design.columns)
    draws = np.zeros((n_boot, len(cols)), dtype=float)

    if cluster_labels is not None:
        labels = cluster_labels.astype(str).to_numpy()
        unique = np.unique(labels)
        cluster_to_idx = {c: np.where(labels == c)[0] for c in unique}
        for b in range(n_boot):
            sampled = rng.choice(unique, size=len(unique), replace=True)
            idx = np.concatenate([cluster_to_idx[c] for c in sampled], axis=0)
            coef = _fit_linear_coefficients(design.iloc[idx], y.iloc[idx])
            draws[b, :] = coef.reindex(cols).to_numpy(float)
    else:
        n = len(design)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            coef = _fit_linear_coefficients(design.iloc[idx], y.iloc[idx])
            draws[b, :] = coef.reindex(cols).to_numpy(float)

    out = pd.DataFrame(draws, columns=cols)
    return out


def _provider_effect_summary(
    *,
    df: pd.DataFrame,
    provider_col: str,
    controls: list[str],
    baseline_provider: str | None,
    n_boot: int,
    seed: int,
    cluster_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    design, y, baseline = _prepare_provider_design(
        df, provider_col=provider_col, controls=controls, baseline_provider=baseline_provider
    )
    if design.empty:
        return pd.DataFrame(), pd.DataFrame()
    coef = _fit_linear_coefficients(design, y)
    cluster_labels = df.loc[y.index, cluster_col] if cluster_col and cluster_col in df.columns else None
    boot = _bootstrap_provider_effects(
        design=design, y=y, n_boot=n_boot, seed=seed, cluster_labels=cluster_labels
    )

    provider_cols = [c for c in design.columns if c.startswith("provider_")]
    rows: list[dict[str, object]] = []
    for col in provider_cols:
        draws = boot[col].to_numpy(float)
        rows.append(
            {
                "provider_dummy": col,
                "provider": col.replace("provider_", ""),
                "baseline_provider": baseline,
                "coef": float(coef.get(col, np.nan)),
                "ci_low": float(np.quantile(draws, 0.025)),
                "ci_high": float(np.quantile(draws, 0.975)),
                "prob_positive": float(np.mean(draws > 0)),
                "prob_negative": float(np.mean(draws < 0)),
            }
        )
    return pd.DataFrame(rows).sort_values("coef", ascending=False), boot


def _feature_parts(name: str) -> tuple[str, str, bool]:
    # Returns: benchmark_base, feature_kind, is_metadata
    if name.startswith("provider__") or name.startswith("release_date_") or name.startswith("n_doc_benchmarks_with_scores_"):
        return name, "metadata", True

    raw = name
    if raw.startswith("doc__"):
        raw = raw[len("doc__") :]
    elif raw.startswith("epoch__"):
        raw = raw[len("epoch__") :]

    if raw.endswith("__reported"):
        return raw[: -len("__reported")], "reported", False
    return raw, "score", False


@dataclass(frozen=True)
class MetrSetting:
    name: str
    include_doc: bool
    include_epoch: bool
    missingness: bool
    provider_features: bool = True
    release_date_features: bool = True
    provider_min_count: int = 2
    alpha: float = 10.0
    min_feature_count: int = 1
    max_features: int = 20


def _loo_predictions_with_coefficients(
    dataset: HorizonDataset,
    *,
    alpha: float,
    min_feature_count: int,
    max_features: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    df = dataset.data.reset_index(drop=True)
    y = df["log_time_horizon_min"].to_numpy(float)
    y_pred = np.full_like(y, fill_value=np.nan, dtype=float)
    coef_rows: list[dict[str, object]] = []

    n = len(df)
    for i in range(n):
        train_idx = [j for j in range(n) if j != i]
        x_train_all = df.loc[train_idx, dataset.feature_cols]
        selected = select_features(x_train_all, min_feature_count=min_feature_count, max_features=max_features)
        if not selected:
            y_pred[i] = float(np.mean(y[train_idx]))
            continue

        x_train = x_train_all[selected].copy()
        x_test = df.loc[[i], selected].copy()

        med = x_train.median(axis=0, skipna=True).fillna(0.0)
        x_train = x_train.fillna(med)
        x_test = x_test.fillna(med)

        mean = x_train.mean(axis=0)
        std = x_train.std(axis=0, ddof=0).replace(0.0, 1.0)
        x_train_std = (x_train - mean) / std
        x_test_std = (x_test - mean) / std

        model = Ridge(alpha=alpha)
        model.fit(x_train_std, y[train_idx])
        y_pred[i] = float(model.predict(x_test_std)[0])
        for feat, coef in zip(selected, model.coef_):
            base, kind, is_meta = _feature_parts(feat)
            coef_rows.append(
                {
                    "fold": i,
                    "feature": feat,
                    "coef": float(coef),
                    "benchmark_base": base,
                    "feature_kind": kind,
                    "is_metadata": bool(is_meta),
                }
            )
    return y_pred, pd.DataFrame(coef_rows)


def _loo_predictions_only(
    dataset: HorizonDataset,
    *,
    alpha: float,
    min_feature_count: int,
    max_features: int,
) -> np.ndarray:
    y_pred, _ = _loo_predictions_with_coefficients(
        dataset, alpha=alpha, min_feature_count=min_feature_count, max_features=max_features
    )
    return y_pred


def _build_metr_dataset_for_setting(
    setting: MetrSetting,
    *,
    benchmark_records: pd.DataFrame,
    doc_models: pd.DataFrame,
    epoch_matches: pd.DataFrame,
    metr_targets: pd.DataFrame,
) -> HorizonDataset:
    dataset, _mapping, _meta = build_metr_dataset(
        benchmark_records=benchmark_records,
        doc_models=doc_models,
        epoch_matches=epoch_matches,
        metr_targets=metr_targets,
        match_policy="timewindow_or_full",
        provider_model_filter=True,
        join_mode="llm_dataset",
        standardize_benchmarks=False,
        missingness_features=setting.missingness,
        include_doc_benchmark_features=setting.include_doc,
        include_epoch_benchmark_features=setting.include_epoch,
        provider_features=setting.provider_features,
        release_date_features=setting.release_date_features,
        provider_min_count=setting.provider_min_count,
    )
    return dataset


def _benchmark_stability_for_setting(
    *,
    setting: MetrSetting,
    dataset: HorizonDataset,
    top_k_groups: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y_true = dataset.data["log_time_horizon_min"].to_numpy(float)
    y_pred, coef_df = _loo_predictions_with_coefficients(
        dataset,
        alpha=setting.alpha,
        min_feature_count=setting.min_feature_count,
        max_features=setting.max_features,
    )
    baseline = metric_summary(y_true, y_pred)

    if coef_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    n_folds = len(dataset.data)
    feat_stats = (
        coef_df.groupby(["feature", "benchmark_base", "feature_kind", "is_metadata"], as_index=False)
        .agg(
            n_selected_folds=("fold", "nunique"),
            mean_coef=("coef", "mean"),
            mean_abs_coef=("coef", lambda s: float(np.mean(np.abs(s)))),
            sign_consistency=("coef", lambda s: float(abs(np.mean(np.sign(s))))),
        )
        .sort_values(["n_selected_folds", "mean_abs_coef"], ascending=[False, False])
    )
    feat_stats["setting"] = setting.name
    feat_stats["selection_frequency"] = feat_stats["n_selected_folds"] / float(n_folds)

    bench_only = feat_stats[feat_stats["is_metadata"] == False].copy()  # noqa: E712
    group_stats = (
        bench_only.groupby("benchmark_base", as_index=False)
        .agg(
            selected_folds_any=("n_selected_folds", "max"),
            selection_frequency_any=("selection_frequency", "max"),
            mean_abs_coef=("mean_abs_coef", "mean"),
            mean_sign_consistency=("sign_consistency", "mean"),
            n_feature_variants=("feature", "count"),
            feature_kinds=("feature_kind", lambda s: ",".join(sorted(set(map(str, s))))),
        )
        .sort_values(["selection_frequency_any", "mean_abs_coef"], ascending=[False, False])
    )
    group_stats["setting"] = setting.name

    candidate_groups = group_stats.head(top_k_groups)["benchmark_base"].tolist()
    lobo_rows: list[dict[str, object]] = []
    for group in candidate_groups:
        reduced_cols: list[str] = []
        for col in dataset.feature_cols:
            base, _kind, is_meta = _feature_parts(col)
            if is_meta:
                reduced_cols.append(col)
                continue
            if base != group:
                reduced_cols.append(col)
        reduced = HorizonDataset(data=dataset.data, feature_cols=reduced_cols)
        pred_reduced = _loo_predictions_only(
            reduced,
            alpha=setting.alpha,
            min_feature_count=setting.min_feature_count,
            max_features=setting.max_features,
        )
        met = metric_summary(y_true, pred_reduced)
        lobo_rows.append(
            {
                "setting": setting.name,
                "benchmark_base": group,
                "baseline_r2": baseline["r2"],
                "reduced_r2": met["r2"],
                "delta_r2_drop": baseline["r2"] - met["r2"],
                "baseline_rmse": baseline["rmse"],
                "reduced_rmse": met["rmse"],
                "delta_rmse_increase": met["rmse"] - baseline["rmse"],
            }
        )
    lobo = pd.DataFrame(lobo_rows).sort_values("delta_r2_drop", ascending=False)
    return feat_stats, group_stats, lobo


def _build_doc_overlap_features(
    *,
    analysis_dir: Path,
) -> pd.DataFrame:
    bench = pd.read_csv(analysis_dir / "doc_model_global_benchmarks_reported.csv")
    matches = pd.read_csv(analysis_dir / "doc_model_global_epoch_matches.csv")

    bench["provider_model"] = _coerce_bool(bench["provider_model"])
    matches["provider_model"] = _coerce_bool(matches["provider_model"])
    bench = bench[(bench["provider_model"] == True) & (pd.to_numeric(bench["reported"], errors="coerce") > 0)].copy()  # noqa: E712
    matches = matches[matches["provider_model"] == True].copy()  # noqa: E712

    matches["epoch_id_model_version_selected"] = matches["epoch_id_model_version_timewindow"]
    missing = matches["epoch_id_model_version_selected"].isna()
    matches.loc[missing, "epoch_id_model_version_selected"] = matches.loc[missing, "epoch_id_model_version_full"]
    matches = matches.dropna(subset=["epoch_id_model_version_selected"]).copy()

    merged = bench.merge(
        matches[["source_id", "model_global", "provider_model", "provider", "epoch_id_model_version_selected"]],
        on=["source_id", "model_global", "provider_model"],
        how="inner",
    )
    if "provider" not in merged.columns:
        if "provider_y" in merged.columns:
            merged["provider"] = merged["provider_y"]
        elif "provider_x" in merged.columns:
            merged["provider"] = merged["provider_x"]
        else:
            merged["provider"] = ""
    merged["benchmark_join"] = merged["benchmark_join_key"].fillna(merged["benchmark_canonical"]).astype(str).str.strip()
    merged = merged[merged["benchmark_join"] != ""].copy()
    merged["epoch_id_model_version_selected"] = merged["epoch_id_model_version_selected"].astype(str)

    sets = (
        merged.groupby("epoch_id_model_version_selected")["benchmark_join"]
        .agg(lambda s: set(map(str, s)))
        .to_dict()
    )
    provider_map = (
        merged.groupby("epoch_id_model_version_selected")["provider"]
        .agg(lambda s: pd.Series(s).mode().iloc[0] if not pd.Series(s).mode().empty else str(pd.Series(s).iloc[0]))
        .to_dict()
    )

    model_ids = sorted(sets.keys())
    rows: list[dict[str, object]] = []
    for mid in model_ids:
        s_i = sets[mid]
        if not s_i:
            rows.append(
                {
                    "epoch_id_model_version": mid,
                    "mean_jaccard_all": float("nan"),
                    "max_jaccard_all": float("nan"),
                    "mean_jaccard_cross_provider": float("nan"),
                }
            )
            continue
        jac_all: list[float] = []
        jac_cross: list[float] = []
        p_i = provider_map.get(mid, "")
        for other in model_ids:
            if other == mid:
                continue
            s_j = sets[other]
            if not s_j:
                continue
            union = len(s_i | s_j)
            if union == 0:
                continue
            jac = len(s_i & s_j) / union
            jac_all.append(jac)
            if provider_map.get(other, "") != p_i:
                jac_cross.append(jac)
        rows.append(
            {
                "epoch_id_model_version": mid,
                "mean_jaccard_all": float(np.mean(jac_all)) if jac_all else float("nan"),
                "max_jaccard_all": float(np.max(jac_all)) if jac_all else float("nan"),
                "mean_jaccard_cross_provider": float(np.mean(jac_cross)) if jac_cross else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run defensibility checks for release-doc analyses.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--outdir", default="data/processed/analysis_results/defensibility_checks")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--top-k-lobo", type=int, default=15)
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    outdir = root / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    results_root = root / "data" / "processed" / "analysis_results"
    analysis_dir = root / "data" / "processed" / "analysis"

    # Inputs for METR helper-based analyses.
    benchmark_records = pd.read_csv(resolve_benchmark_records_path(root))
    doc_models = pd.read_csv(analysis_dir / "doc_models.csv")
    epoch_matches = pd.read_csv(analysis_dir / "doc_model_global_epoch_matches.csv")
    metr_targets = read_metr_horizons_external(root / "data" / "raw" / "epoch_benchmark_data.zip")
    metr_yaml = read_metr_horizons_from_yaml(
        root / "data" / "raw" / "metr_benchmark_results.yaml",
        root / "data" / "raw" / "epoch_capabilities_index.csv",
    )
    if not metr_yaml.empty:
        metr_targets = (
            pd.concat([metr_targets, metr_yaml], ignore_index=True)
            .sort_values(["epoch_id_model_version", "source"], na_position="last")
            .drop_duplicates(subset=["epoch_id_model_version"], keep="first")
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # (1) Incremental-value paired tests
    # ------------------------------------------------------------------
    paired_rows: list[dict[str, object]] = []
    paired_details: dict[str, pd.DataFrame] = {}

    def load_metr_pred(run_name: str) -> pd.DataFrame:
        df = pd.read_csv(results_root / run_name / "self_only" / "loo_point_predictions.csv")
        df["y_true_log"] = np.log(pd.to_numeric(df["time_horizon_min"], errors="coerce"))
        return df

    metr_pairs = [
        (
            "metr_epoch_metadata_vs_epoch_docs_metadata",
            "metr_horizon_uncertainty_epoch_metadata_tuned",
            "metr_horizon_uncertainty_epoch_plus_docs_metadata_tuned",
            ["epoch_id_model_version"],
        ),
        (
            "metr_epoch_metadata_missingness_vs_epoch_docs_metadata_missingness",
            "metr_horizon_uncertainty_epoch_metadata_tuned_missingness",
            "metr_horizon_uncertainty_epoch_plus_docs_metadata_tuned_missingness",
            ["epoch_id_model_version"],
        ),
        (
            "metr_docs_metadata_vs_docs_metadata_missingness",
            "metr_horizon_uncertainty_docs_metadata_tuned",
            "metr_horizon_uncertainty_docs_metadata_tuned_missingness",
            ["epoch_id_model_version"],
        ),
    ]
    for idx, (name, run_a, run_b, keys) in enumerate(metr_pairs):
        a = load_metr_pred(run_a)
        b = load_metr_pred(run_b)
        row, details = _paired_comparison(
            name=name,
            df_a=a,
            df_b=b,
            key_cols=keys,
            y_col="y_true_log",
            pred_col="pred_log",
            n_boot=args.n_boot,
            n_perm=args.n_perm,
            seed=args.seed + 10 * (idx + 1),
        )
        row["target"] = "METR"
        paired_rows.append(row)
        paired_details[name] = details

    # ECI paired comparison on common rows.
    eci_a = pd.read_csv(
        results_root
        / "eci_prediction_uncertainty_temporal_epoch_only_missingness_docmincmp"
        / "doc_eci_predictions_uncertainty.csv"
    )
    eci_b = pd.read_csv(
        results_root
        / "eci_prediction_uncertainty_temporal_external_vocab_plus_docmin_missingness_docmincmp"
        / "doc_eci_predictions_uncertainty.csv"
    )
    eci_a["provider_model"] = _coerce_bool(eci_a["provider_model"])
    eci_b["provider_model"] = _coerce_bool(eci_b["provider_model"])
    eci_a = eci_a[eci_a["provider_model"] == True].copy()  # noqa: E712
    eci_b = eci_b[eci_b["provider_model"] == True].copy()  # noqa: E712
    eci_key = ["source_id", "provider", "doc_date", "model_global", "provider_model", "epoch_id_model_version_selected"]
    eci_cols = eci_key + ["eci", "eci_pred_crossfit", "n_eci_benchmarks_with_scores_doc"]
    eci_common = eci_a[eci_cols].merge(eci_b[eci_cols], on=eci_key, suffixes=("_a", "_b"), how="inner")
    eci_common = eci_common.dropna(subset=["eci_a", "eci_b", "eci_pred_crossfit_a", "eci_pred_crossfit_b"]).copy()

    eci_a_common = eci_common[eci_key + ["eci_a", "eci_pred_crossfit_a"]].rename(
        columns={"eci_a": "eci", "eci_pred_crossfit_a": "eci_pred_crossfit"}
    )
    eci_b_common = eci_common[eci_key + ["eci_b", "eci_pred_crossfit_b"]].rename(
        columns={"eci_b": "eci", "eci_pred_crossfit_b": "eci_pred_crossfit"}
    )

    row, details = _paired_comparison(
        name="eci_epoch_only_missingness_vs_docmin5_missingness",
        df_a=eci_a_common,
        df_b=eci_b_common,
        key_cols=eci_key,
        y_col="eci",
        pred_col="eci_pred_crossfit",
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed + 99,
    )
    row["target"] = "ECI"
    row["evaluand"] = "doc_row_common_self"
    paired_rows.append(row)
    paired_details["eci_epoch_only_missingness_vs_docmin5_missingness"] = details

    # ECI paired comparison on one release-doc-like row per model:
    # pick max coverage then earliest doc date within the common paired set.
    eci_model = eci_common.copy()
    eci_model["doc_date"] = pd.to_datetime(eci_model["doc_date"], errors="coerce")
    eci_model = eci_model.sort_values(
        ["epoch_id_model_version_selected", "n_eci_benchmarks_with_scores_doc_a", "doc_date"],
        ascending=[True, False, True],
    )
    eci_model = eci_model.drop_duplicates(subset=["epoch_id_model_version_selected"], keep="first")

    eci_a_model = eci_model[["epoch_id_model_version_selected", "eci_a", "eci_pred_crossfit_a"]].rename(
        columns={"eci_a": "eci", "eci_pred_crossfit_a": "eci_pred_crossfit"}
    )
    eci_b_model = eci_model[["epoch_id_model_version_selected", "eci_b", "eci_pred_crossfit_b"]].rename(
        columns={"eci_b": "eci", "eci_pred_crossfit_b": "eci_pred_crossfit"}
    )
    row_model, details_model = _paired_comparison(
        name="eci_epoch_only_missingness_vs_docmin5_missingness_model_collapsed",
        df_a=eci_a_model,
        df_b=eci_b_model,
        key_cols=["epoch_id_model_version_selected"],
        y_col="eci",
        pred_col="eci_pred_crossfit",
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed + 100,
    )
    row_model["target"] = "ECI"
    row_model["evaluand"] = "model_collapsed_release_doc"
    paired_rows.append(row_model)
    paired_details["eci_epoch_only_missingness_vs_docmin5_missingness_model_collapsed"] = details_model

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(outdir / "paired_incremental_tests.csv", index=False)
    for name, details in paired_details.items():
        details.to_csv(outdir / f"paired_details_{name}.csv", index=False)

    # ------------------------------------------------------------------
    # (2) Overlap dose-response analyses
    # ------------------------------------------------------------------
    overlap_corr_rows: list[dict[str, object]] = []
    dose_tables: list[pd.DataFrame] = []

    # ECI overlap dose: use docmin5 self-doc rows.
    eci = eci_b.copy()
    eci["abs_error"] = np.abs(pd.to_numeric(eci["eci_residual_crossfit"], errors="coerce"))
    coverage = pd.read_csv(analysis_dir / "doc_model_global_epoch_coverage.csv")
    coverage["provider_model"] = _coerce_bool(coverage["provider_model"])
    eci_cov = eci.merge(
        coverage,
        on=["source_id", "provider", "doc_date", "model_global", "provider_model"],
        how="left",
    )
    for col in ["n_eci_benchmarks_with_scores_doc", "epoch_eci_coverage_rate_full", "epoch_reported_eci_overlap_full"]:
        bins, summary = _dose_response_table(
            df=eci_cov,
            value_col=col,
            error_col="abs_error",
            residual_col="eci_residual_crossfit",
            q=5,
        )
        if not bins.empty:
            bins.insert(0, "target", "ECI")
            bins.insert(1, "overlap_metric", col)
            dose_tables.append(bins)
        overlap_corr_rows.append({"target": "ECI", "overlap_metric": col, **summary})

    # METR overlap dose: docs+metadata+missingness with model-level jaccard features.
    metr_docs = load_metr_pred("metr_horizon_uncertainty_docs_metadata_tuned_missingness")
    metr_docs["abs_error"] = np.abs(pd.to_numeric(metr_docs["residual_log"], errors="coerce"))
    overlap_features = _build_doc_overlap_features(analysis_dir=analysis_dir)
    metr_docs = metr_docs.merge(overlap_features, on="epoch_id_model_version", how="left")
    for col in ["n_doc_benchmarks_with_scores", "mean_jaccard_all", "mean_jaccard_cross_provider"]:
        bins, summary = _dose_response_table(
            df=metr_docs,
            value_col=col,
            error_col="abs_error",
            residual_col="residual_log",
            q=5,
        )
        if not bins.empty:
            bins.insert(0, "target", "METR")
            bins.insert(1, "overlap_metric", col)
            dose_tables.append(bins)
        overlap_corr_rows.append({"target": "METR", "overlap_metric": col, **summary})

    if dose_tables:
        pd.concat(dose_tables, ignore_index=True).to_csv(outdir / "overlap_dose_response_bins.csv", index=False)
    pd.DataFrame(overlap_corr_rows).to_csv(outdir / "overlap_dose_response_correlations.csv", index=False)

    # ------------------------------------------------------------------
    # (4) Provider bias with controls + uncertainty
    # ------------------------------------------------------------------
    provider_rows: list[pd.DataFrame] = []

    # ECI controlled residual model.
    eci_model_df = eci_cov.copy()
    eci_model_df["residual"] = pd.to_numeric(eci_model_df["eci_residual_crossfit"], errors="coerce")
    eci_provider, eci_boot = _provider_effect_summary(
        df=eci_model_df,
        provider_col="provider",
        controls=["eci", "n_eci_benchmarks_with_scores_doc", "release_date_days_since_origin"],
        baseline_provider="OpenAI",
        n_boot=args.n_boot,
        seed=args.seed + 201,
        cluster_col="epoch_id_model_version_selected",
    )
    if not eci_provider.empty:
        eci_provider.insert(0, "target", "ECI")
        provider_rows.append(eci_provider)
    if not eci_boot.empty:
        eci_boot.to_csv(outdir / "provider_bootstrap_draws_eci.csv", index=False)

    # METR controlled residual model (docs-only setting).
    metr_model_df = load_metr_pred("metr_horizon_uncertainty_docs_metadata_tuned_missingness").copy()
    metr_model_df["residual"] = pd.to_numeric(metr_model_df["residual_log"], errors="coerce")
    metr_model_df["log_true"] = np.log(pd.to_numeric(metr_model_df["time_horizon_min"], errors="coerce"))
    metr_provider, metr_boot = _provider_effect_summary(
        df=metr_model_df,
        provider_col="organization",
        controls=["log_true", "n_doc_benchmarks_with_scores"],
        baseline_provider="OpenAI",
        n_boot=args.n_boot,
        seed=args.seed + 202,
    )
    if not metr_provider.empty:
        metr_provider.insert(0, "target", "METR_docs_only")
        provider_rows.append(metr_provider)
    if not metr_boot.empty:
        metr_boot.to_csv(outdir / "provider_bootstrap_draws_metr_docs_only.csv", index=False)

    if provider_rows:
        pd.concat(provider_rows, ignore_index=True).to_csv(outdir / "provider_bias_controlled_effects.csv", index=False)

    # ------------------------------------------------------------------
    # (5) Benchmark importance stability
    # ------------------------------------------------------------------
    stability_settings = [
        MetrSetting(
            name="metr_epoch_metadata_missingness",
            include_doc=False,
            include_epoch=True,
            missingness=True,
        ),
        MetrSetting(
            name="metr_epoch_docs_metadata_missingness",
            include_doc=True,
            include_epoch=True,
            missingness=True,
        ),
        MetrSetting(
            name="metr_docs_metadata_missingness",
            include_doc=True,
            include_epoch=False,
            missingness=True,
        ),
    ]

    baseline_rows: list[dict[str, object]] = []
    for setting in stability_settings:
        dataset = _build_metr_dataset_for_setting(
            setting,
            benchmark_records=benchmark_records,
            doc_models=doc_models,
            epoch_matches=epoch_matches,
            metr_targets=metr_targets,
        )
        feat_stats, group_stats, lobo = _benchmark_stability_for_setting(
            setting=setting,
            dataset=dataset,
            top_k_groups=args.top_k_lobo,
        )
        y = dataset.data["log_time_horizon_min"].to_numpy(float)
        yp = _loo_predictions_only(
            dataset,
            alpha=setting.alpha,
            min_feature_count=setting.min_feature_count,
            max_features=setting.max_features,
        )
        met = metric_summary(y, yp)
        baseline_rows.append({"setting": setting.name, "n_models": int(len(y)), **met})
        feat_stats.to_csv(outdir / f"benchmark_stability_features_{setting.name}.csv", index=False)
        group_stats.to_csv(outdir / f"benchmark_stability_groups_{setting.name}.csv", index=False)
        lobo.to_csv(outdir / f"benchmark_stability_lobo_{setting.name}.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(outdir / "benchmark_stability_baseline_metrics.csv", index=False)

    summary = {
        "paired_tests_file": str(outdir / "paired_incremental_tests.csv"),
        "overlap_correlations_file": str(outdir / "overlap_dose_response_correlations.csv"),
        "provider_effects_file": str(outdir / "provider_bias_controlled_effects.csv"),
        "benchmark_baselines_file": str(outdir / "benchmark_stability_baseline_metrics.csv"),
        "n_boot": int(args.n_boot),
        "n_perm": int(args.n_perm),
        "seed": int(args.seed),
    }
    (outdir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
