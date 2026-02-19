from __future__ import annotations

"""Follow-up checks: overlap-controlled docs-vs-epoch and within-model self-vs-other effects."""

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
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int,
    n_perm: int,
    seed: int,
) -> dict[str, float]:
    ma = metric_summary(y_true, pred_a)
    mb = metric_summary(y_true, pred_b)
    ci = paired_bootstrap_delta_ci(y_true, pred_a, pred_b, n_boot=n_boot, seed=seed)
    abs_a = np.abs(pred_a - y_true)
    abs_b = np.abs(pred_b - y_true)
    se_a = (pred_a - y_true) ** 2
    se_b = (pred_b - y_true) ** 2
    return {
        "n_pairs": int(len(y_true)),
        "rmse_a": ma["rmse"],
        "rmse_b": mb["rmse"],
        "delta_rmse_b_minus_a": mb["rmse"] - ma["rmse"],
        "delta_rmse_ci_low": ci["delta_rmse"][0],
        "delta_rmse_ci_high": ci["delta_rmse"][1],
        "mae_a": ma["mae"],
        "mae_b": mb["mae"],
        "delta_mae_b_minus_a": mb["mae"] - ma["mae"],
        "delta_mae_ci_low": ci["delta_mae"][0],
        "delta_mae_ci_high": ci["delta_mae"][1],
        "r2_a": ma["r2"],
        "r2_b": mb["r2"],
        "delta_r2_b_minus_a": mb["r2"] - ma["r2"],
        "delta_r2_ci_low": ci["delta_r2"][0],
        "delta_r2_ci_high": ci["delta_r2"][1],
        "paired_abs_error_improved_fraction_b": float(np.mean(abs_b < abs_a)),
        "paired_mse_improved_fraction_b": float(np.mean(se_b < se_a)),
        "paired_abs_error_perm_pvalue": paired_permutation_pvalue(abs_b - abs_a, n_perm=n_perm, seed=seed + 1),
        "paired_mse_perm_pvalue": paired_permutation_pvalue(se_b - se_a, n_perm=n_perm, seed=seed + 2),
    }


def _loo_predict(
    *,
    data: pd.DataFrame,
    feature_cols: list[str],
    y_col: str,
    alpha: float,
    min_feature_count: int,
    max_features: int,
) -> tuple[np.ndarray, list[list[str]]]:
    work = data.reset_index(drop=True)
    y = work[y_col].to_numpy(float)
    n = len(work)
    pred = np.full(n, np.nan, dtype=float)
    selected_all: list[list[str]] = []
    for i in range(n):
        train_idx = [j for j in range(n) if j != i]
        x_train_all = work.iloc[train_idx][feature_cols]
        selected = select_features(
            x_train_all,
            min_feature_count=min_feature_count,
            max_features=max_features,
        )
        selected_all.append(list(selected))
        if not selected:
            pred[i] = float(np.mean(y[train_idx]))
            continue
        x_train = x_train_all[selected].copy()
        x_test = work.iloc[[i]][selected].copy()
        med = x_train.median(axis=0, skipna=True).fillna(0.0)
        x_train = x_train.fillna(med)
        x_test = x_test.fillna(med)
        mean = x_train.mean(axis=0)
        std = x_train.std(axis=0, ddof=0).replace(0.0, 1.0)
        x_train_std = (x_train - mean) / std
        x_test_std = (x_test - mean) / std
        model = Ridge(alpha=alpha)
        model.fit(x_train_std, y[train_idx])
        pred[i] = float(model.predict(x_test_std)[0])
    return pred, selected_all


def _shared_overlap_panel(
    *,
    benchmark_records: pd.DataFrame,
    doc_models: pd.DataFrame,
    epoch_matches: pd.DataFrame,
    metr_targets: pd.DataFrame,
    include_metadata: bool,
    include_missingness: bool,
    min_overlap_count: int,
    provider_model_filter: bool | None,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, float]]:
    dataset, _mapping, _meta = build_metr_dataset(
        benchmark_records=benchmark_records,
        doc_models=doc_models,
        epoch_matches=epoch_matches,
        metr_targets=metr_targets,
        match_policy="timewindow_or_full",
        provider_model_filter=provider_model_filter,
        join_mode="llm_dataset",
        standardize_benchmarks=False,
        missingness_features=False,
        include_doc_benchmark_features=True,
        include_epoch_benchmark_features=True,
        provider_features=include_metadata,
        release_date_features=include_metadata,
        provider_min_count=2,
    )
    panel = dataset.data.copy()
    doc_cols = [c for c in panel.columns if c.startswith("doc__")]
    epoch_cols = [c for c in panel.columns if c.startswith("epoch__")]
    doc_bases = {c[len("doc__") :] for c in doc_cols}
    epoch_bases = {c[len("epoch__") :] for c in epoch_cols}
    shared_bases = sorted(doc_bases & epoch_bases)
    if not shared_bases:
        raise RuntimeError("No shared doc/epoch benchmark bases found for overlap-controlled analysis.")

    doc_feat_cols: list[str] = []
    epoch_feat_cols: list[str] = []
    overlap_count = np.zeros(len(panel), dtype=int)
    for base in shared_bases:
        dcol = f"doc__{base}"
        ecol = f"epoch__{base}"
        both = panel[dcol].notna() & panel[ecol].notna()
        overlap_count += both.to_numpy(int)
        dnew = f"shared_doc__{base}"
        enew = f"shared_epoch__{base}"
        panel[dnew] = panel[dcol].where(both, np.nan)
        panel[enew] = panel[ecol].where(both, np.nan)
        doc_feat_cols.append(dnew)
        epoch_feat_cols.append(enew)
        if include_missingness:
            mcol = f"shared_overlap__{base}__reported"
            panel[mcol] = both.astype(float)
            doc_feat_cols.append(mcol)
            epoch_feat_cols.append(mcol)

    panel["n_shared_overlap_benchmarks"] = overlap_count
    panel = panel[panel["n_shared_overlap_benchmarks"] >= int(min_overlap_count)].copy()
    if panel.empty:
        raise RuntimeError("Overlap-controlled filtering removed all rows. Lower min_overlap_count.")

    meta_cols: list[str] = []
    if include_metadata:
        meta_cols = [c for c in panel.columns if c.startswith("provider__")]
        for c in ["release_date_days_since_origin", "release_date_known"]:
            if c in panel.columns:
                meta_cols.append(c)
        meta_cols = sorted(set(meta_cols))
        doc_feat_cols = doc_feat_cols + meta_cols
        epoch_feat_cols = epoch_feat_cols + meta_cols

    feature_summary = {
        "n_rows": float(len(panel)),
        "n_shared_benchmark_bases": float(len(shared_bases)),
        "mean_overlap_count": float(panel["n_shared_overlap_benchmarks"].mean()),
        "median_overlap_count": float(panel["n_shared_overlap_benchmarks"].median()),
        "min_overlap_count": float(panel["n_shared_overlap_benchmarks"].min()),
        "max_overlap_count": float(panel["n_shared_overlap_benchmarks"].max()),
    }
    return panel, epoch_feat_cols, doc_feat_cols, feature_summary


@dataclass(frozen=True)
class FEConfig:
    name: str
    path: str


def _fit_self_vs_other_fe(
    *,
    df: pd.DataFrame,
    controls: list[str],
) -> tuple[float, pd.Series]:
    work = df.copy()
    work["is_self"] = work["provider_model"].astype(float)
    work = work.dropna(subset=["residual", "is_self", "epoch_id_model_version_selected"] + controls).copy()
    if work.empty:
        return float("nan"), pd.Series(dtype=float)
    dummies = pd.get_dummies(work["epoch_id_model_version_selected"], prefix="model", dtype=float)
    if dummies.shape[1] > 0:
        dummies = dummies.iloc[:, 1:]
    design = pd.concat([work[["is_self"] + controls].astype(float), dummies], axis=1)
    design.insert(0, "intercept", 1.0)
    beta, *_ = np.linalg.lstsq(design.to_numpy(float), work["residual"].to_numpy(float), rcond=None)
    coefs = pd.Series(beta, index=design.columns)
    return float(coefs["is_self"]), coefs


def _bootstrap_self_coef(
    *,
    df: pd.DataFrame,
    controls: list[str],
    n_boot: int,
    seed: int,
) -> np.ndarray:
    work = df.copy()
    work["is_self"] = work["provider_model"].astype(float)
    work = work.dropna(subset=["residual", "is_self", "epoch_id_model_version_selected"] + controls).copy()
    if work.empty:
        return np.array([], dtype=float)

    ids = work["epoch_id_model_version_selected"].astype(str).to_numpy()
    unique_ids = np.unique(ids)
    cluster_to_idx = {cid: np.where(ids == cid)[0] for cid in unique_ids}
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_ids, size=len(unique_ids), replace=True)
        idx = np.concatenate([cluster_to_idx[c] for c in sampled], axis=0)
        sub = work.iloc[idx].copy()
        coef, _ = _fit_self_vs_other_fe(df=sub, controls=controls)
        draws.append(float(coef))
    return np.asarray(draws, dtype=float)


def _infer_target_provider(df: pd.DataFrame) -> pd.DataFrame:
    self_rows = df[df["provider_model"] == True].copy()  # noqa: E712
    provider_by_model = (
        self_rows.groupby("epoch_id_model_version_selected")["provider"]
        .agg(lambda s: pd.Series(s).mode().iloc[0] if not pd.Series(s).mode().empty else s.iloc[0])
        .rename("target_provider")
    )
    out = df.merge(provider_by_model, on="epoch_id_model_version_selected", how="inner")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run targeted follow-up experiments 1 and 3.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--outdir", default="data/processed/analysis_results/defensibility_checks/followup_1_3")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--min-overlap-count", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--max-features", type=int, default=20)
    parser.add_argument("--min-feature-count", type=int, default=1)
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    outdir = root / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    analysis_dir = root / "data" / "processed" / "analysis"

    benchmark_records = pd.read_csv(resolve_benchmark_records_path(root))
    doc_models = pd.read_csv(analysis_dir / "doc_models.csv")
    epoch_matches = pd.read_csv(analysis_dir / "doc_model_global_epoch_matches.csv")
    coverage = pd.read_csv(analysis_dir / "doc_model_global_epoch_coverage.csv")
    coverage["provider_model"] = _coerce_bool(coverage["provider_model"])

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
    # (1) Overlap-controlled docs-vs-epoch head-to-head (METR)
    # ------------------------------------------------------------------
    overlap_rows: list[dict[str, object]] = []
    paired_rows: list[dict[str, object]] = []
    subset_cfgs = [("self_only", True), ("self_plus_other", None)]
    for subset_label, provider_model_filter in subset_cfgs:
        for include_missingness in [False, True]:
            panel, epoch_cols, doc_cols, summary = _shared_overlap_panel(
                benchmark_records=benchmark_records,
                doc_models=doc_models,
                epoch_matches=epoch_matches,
                metr_targets=metr_targets,
                include_metadata=True,
                include_missingness=include_missingness,
                min_overlap_count=args.min_overlap_count,
                provider_model_filter=provider_model_filter,
            )
            y_col = "log_time_horizon_min"
            pred_epoch, sel_epoch = _loo_predict(
                data=panel,
                feature_cols=epoch_cols,
                y_col=y_col,
                alpha=args.alpha,
                min_feature_count=args.min_feature_count,
                max_features=args.max_features,
            )
            pred_doc, sel_doc = _loo_predict(
                data=panel,
                feature_cols=doc_cols,
                y_col=y_col,
                alpha=args.alpha,
                min_feature_count=args.min_feature_count,
                max_features=args.max_features,
            )
            y_true = panel[y_col].to_numpy(float)
            met_epoch = metric_summary(y_true, pred_epoch)
            met_doc = metric_summary(y_true, pred_doc)
            setting = (
                f"overlap_controlled_{subset_label}_with_missingness"
                if include_missingness
                else f"overlap_controlled_{subset_label}_scores_only"
            )
            overlap_rows.append(
                {
                    "setting": setting,
                    "subset": subset_label,
                    "model": "epoch_shared",
                    "n_models": int(len(panel)),
                    "n_features_total": int(len(epoch_cols)),
                    "avg_selected_features_per_fold": float(np.mean([len(s) for s in sel_epoch])),
                    **summary,
                    **met_epoch,
                }
            )
            overlap_rows.append(
                {
                    "setting": setting,
                    "subset": subset_label,
                    "model": "doc_shared",
                    "n_models": int(len(panel)),
                    "n_features_total": int(len(doc_cols)),
                    "avg_selected_features_per_fold": float(np.mean([len(s) for s in sel_doc])),
                    **summary,
                    **met_doc,
                }
            )
            paired = _paired_comparison(
                y_true=y_true,
                pred_a=pred_epoch,
                pred_b=pred_doc,
                n_boot=args.n_boot,
                n_perm=args.n_perm,
                seed=args.seed + (11 if include_missingness else 10) + (0 if subset_label == "self_only" else 20),
            )
            paired_rows.append(
                {
                    "setting": setting,
                    "subset": subset_label,
                    "comparison": "epoch_shared_vs_doc_shared",
                    "n_shared_rows": int(len(panel)),
                    **summary,
                    **paired,
                }
            )
            detail = panel[
                [
                    "epoch_id_model_version",
                    "organization",
                    "time_horizon_min",
                    "n_shared_overlap_benchmarks",
                    "aligned_is_approx",
                ]
            ].copy()
            detail["pred_epoch_log"] = pred_epoch
            detail["pred_doc_log"] = pred_doc
            detail["residual_epoch_log"] = pred_epoch - y_true
            detail["residual_doc_log"] = pred_doc - y_true
            detail["setting"] = setting
            detail.to_csv(outdir / f"exp1_overlap_controlled_predictions_{setting}.csv", index=False)

    pd.DataFrame(overlap_rows).to_csv(outdir / "exp1_overlap_controlled_metrics.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(outdir / "exp1_overlap_controlled_paired.csv", index=False)

    # ------------------------------------------------------------------
    # (3) Within-model self-vs-other fixed effects (ECI)
    # ------------------------------------------------------------------
    eci_settings = [
        FEConfig(
            name="epoch_only_missingness",
            path="eci_prediction_uncertainty_temporal_epoch_only_missingness_docmincmp/doc_eci_predictions_uncertainty_all_docs.csv",
        ),
        FEConfig(
            name="docmin5_missingness",
            path="eci_prediction_uncertainty_temporal_external_vocab_plus_docmin_missingness_docmincmp/doc_eci_predictions_uncertainty_all_docs.csv",
        ),
    ]
    overall_rows: list[dict[str, object]] = []
    provider_rows: list[dict[str, object]] = []
    overlap_controls = ["n_eci_benchmarks_with_scores_doc", "epoch_eci_coverage_rate_full"]
    overlap_and_time_controls = overlap_controls + ["release_date_days_since_origin"]
    key_cov = ["source_id", "provider", "doc_date", "model_global", "provider_model"]

    for s_idx, cfg in enumerate(eci_settings):
        df = pd.read_csv(root / "data" / "processed" / "analysis_results" / cfg.path)
        df["provider_model"] = _coerce_bool(df["provider_model"])
        df["residual"] = pd.to_numeric(df["eci_residual_crossfit"], errors="coerce")
        keep_cols = key_cov + ["epoch_id_model_version_selected", "residual", "n_eci_benchmarks_with_scores_doc", "release_date_days_since_origin"]
        df = df[keep_cols].copy()
        cov = coverage[key_cov + ["epoch_eci_coverage_rate_full"]].copy()
        df = df.merge(cov, on=key_cov, how="left")
        df = df.dropna(subset=["epoch_id_model_version_selected", "residual"]).copy()

        # Keep only model IDs with both self and other rows.
        counts = (
            df.groupby("epoch_id_model_version_selected")["provider_model"]
            .agg(self_n=lambda s: int(np.sum(s.astype(int))), other_n=lambda s: int(np.sum(~s.astype(bool))))
            .reset_index()
        )
        valid_ids = counts[(counts["self_n"] > 0) & (counts["other_n"] > 0)]["epoch_id_model_version_selected"]
        df = df[df["epoch_id_model_version_selected"].isin(valid_ids)].copy()
        if df.empty:
            continue

        # Uncontrolled FE
        coef_raw, _ = _fit_self_vs_other_fe(df=df, controls=[])
        boot_raw = _bootstrap_self_coef(
            df=df,
            controls=[],
            n_boot=args.n_boot,
            seed=args.seed + 100 * (s_idx + 1),
        )
        # Controlled FE
        coef_ctrl, _ = _fit_self_vs_other_fe(df=df, controls=overlap_controls)
        boot_ctrl = _bootstrap_self_coef(
            df=df,
            controls=overlap_controls,
            n_boot=args.n_boot,
            seed=args.seed + 100 * (s_idx + 1) + 1,
        )
        coef_ctrl_time, _ = _fit_self_vs_other_fe(df=df, controls=overlap_and_time_controls)
        boot_ctrl_time = _bootstrap_self_coef(
            df=df,
            controls=overlap_and_time_controls,
            n_boot=args.n_boot,
            seed=args.seed + 100 * (s_idx + 1) + 2,
        )

        def summarize(draws: np.ndarray, coef: float, spec: str) -> dict[str, object]:
            return {
                "setting": cfg.name,
                "spec": spec,
                "n_rows": int(len(df)),
                "n_models": int(df["epoch_id_model_version_selected"].nunique()),
                "coef_self_minus_other": float(coef),
                "ci_low": float(np.quantile(draws, 0.025)) if draws.size else float("nan"),
                "ci_high": float(np.quantile(draws, 0.975)) if draws.size else float("nan"),
                "prob_positive": float(np.mean(draws > 0)) if draws.size else float("nan"),
                "prob_negative": float(np.mean(draws < 0)) if draws.size else float("nan"),
            }

        overall_rows.append(summarize(boot_raw, coef_raw, "model_fe_only"))
        overall_rows.append(summarize(boot_ctrl, coef_ctrl, "model_fe_plus_overlap_controls"))
        overall_rows.append(summarize(boot_ctrl_time, coef_ctrl_time, "model_fe_plus_overlap_and_time_controls"))

        # Provider-stratified fixed-effects (target provider inferred from self rows).
        target_df = _infer_target_provider(df)
        for provider, sub in target_df.groupby("target_provider"):
            n_models = sub["epoch_id_model_version_selected"].nunique()
            if n_models < 3:
                continue
            coef_p, _ = _fit_self_vs_other_fe(df=sub, controls=overlap_controls)
            boot_p = _bootstrap_self_coef(
                df=sub,
                controls=overlap_controls,
                n_boot=args.n_boot,
                seed=args.seed + 1000 + s_idx * 100 + len(provider_rows),
            )
            provider_rows.append(
                {
                    "setting": cfg.name,
                    "target_provider": str(provider),
                    "spec": "model_fe_plus_overlap_controls",
                    "n_rows": int(len(sub)),
                    "n_models": int(n_models),
                    "coef_self_minus_other": float(coef_p),
                    "ci_low": float(np.quantile(boot_p, 0.025)) if boot_p.size else float("nan"),
                    "ci_high": float(np.quantile(boot_p, 0.975)) if boot_p.size else float("nan"),
                    "prob_positive": float(np.mean(boot_p > 0)) if boot_p.size else float("nan"),
                    "prob_negative": float(np.mean(boot_p < 0)) if boot_p.size else float("nan"),
                }
            )

    pd.DataFrame(overall_rows).to_csv(outdir / "exp3_self_vs_other_fixed_effects_overall.csv", index=False)
    pd.DataFrame(provider_rows).to_csv(outdir / "exp3_self_vs_other_fixed_effects_by_provider.csv", index=False)

    summary = {
        "exp1_metrics_file": str(outdir / "exp1_overlap_controlled_metrics.csv"),
        "exp1_paired_file": str(outdir / "exp1_overlap_controlled_paired.csv"),
        "exp3_overall_file": str(outdir / "exp3_self_vs_other_fixed_effects_overall.csv"),
        "exp3_provider_file": str(outdir / "exp3_self_vs_other_fixed_effects_by_provider.csv"),
        "n_boot": int(args.n_boot),
        "n_perm": int(args.n_perm),
        "seed": int(args.seed),
    }
    (outdir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
