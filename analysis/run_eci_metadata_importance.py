from __future__ import annotations

"""ECI metadata importance analysis via leave-one-out ablations and fold-level coefficients."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

try:
    from analysis.lib.dataset_paths import resolve_benchmark_records_path
    from analysis.lib.eci_training import (
        add_epoch_provider_column,
        add_metadata_features,
        add_missingness_indicators,
        build_eci_training_set,
        fit_preprocessor,
        transform_with_preprocessor,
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
    from analysis.lib.eci_training import (  # type: ignore
        add_epoch_provider_column,
        add_metadata_features,
        add_missingness_indicators,
        build_eci_training_set,
        fit_preprocessor,
        transform_with_preprocessor,
    )
    from analysis.lib.stats_utils import (  # type: ignore
        metric_summary,
        paired_bootstrap_delta_ci,
        paired_permutation_pvalue,
    )


@dataclass(frozen=True)
class Setting:
    name: str
    run_dir: str


SETTINGS = [
    Setting(
        name="epoch_only_missingness",
        run_dir="eci_prediction_uncertainty_temporal_epoch_only_missingness_docmincmp",
    ),
    Setting(
        name="docmin5_missingness",
        run_dir="eci_prediction_uncertainty_temporal_external_vocab_plus_docmin_missingness_docmincmp",
    ),
    Setting(
        name="docmin3_missingness",
        run_dir="eci_prediction_uncertainty_temporal_external_vocab_plus_docmin3_missingness_docmincmp",
    ),
]


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return metric_summary(y_true, y_pred)


def _paired_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    return paired_bootstrap_delta_ci(y_true, pred_a, pred_b, n_boot=n_boot, seed=seed)


def _paired_permutation_pvalue(diff: np.ndarray, *, n_perm: int, seed: int) -> float:
    return paired_permutation_pvalue(diff, n_perm=n_perm, seed=seed)


def _parse_run_config(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "t", "yes", "y"}


def _read_alpha(path: Path) -> float:
    text = path.read_text().strip()
    if "=" in text:
        return float(text.split("=", 1)[1].strip())
    return float(text)


def _is_metadata_feature(name: str) -> bool:
    return name.startswith("provider__") or name.startswith("release_date_")


def _meta_group(name: str) -> str:
    if name.startswith("provider__"):
        return "provider"
    if name.startswith("release_date_"):
        return "release_date"
    return "non_metadata"


def _loo_predictions_with_coefficients(
    dataset: pd.DataFrame,
    *,
    feature_cols: list[str],
    alpha: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    work = dataset.reset_index(drop=True)
    y = work["eci"].to_numpy(float)
    n = len(work)
    pred = np.full(n, np.nan, dtype=float)
    coef_rows: list[dict[str, object]] = []

    for i in range(n):
        train_idx = [j for j in range(n) if j != i]
        x_train_raw = work.iloc[train_idx][feature_cols]
        y_train = y[np.asarray(train_idx, dtype=int)]
        usable_cols = [c for c in feature_cols if x_train_raw[c].notna().any()]
        if not usable_cols:
            pred[i] = float(np.mean(y_train))
            for feat in feature_cols:
                coef_rows.append(
                    {
                        "fold": i,
                        "feature": feat,
                        "coef": 0.0,
                        "is_metadata": bool(_is_metadata_feature(feat)),
                        "metadata_group": _meta_group(feat),
                    }
                )
            continue

        x_train = x_train_raw[usable_cols]
        prep = fit_preprocessor(x_train)
        x_train_scaled = prep[2]
        model = Ridge(alpha=alpha)
        model.fit(x_train_scaled, y_train)

        x_test = transform_with_preprocessor(prep[:2], work.iloc[[i]][usable_cols])
        pred[i] = float(model.predict(x_test)[0])

        coef_map = dict(zip(usable_cols, model.coef_))
        for feat in feature_cols:
            coef_rows.append(
                {
                    "fold": i,
                    "feature": feat,
                    "coef": float(coef_map.get(feat, 0.0)),
                    "is_metadata": bool(_is_metadata_feature(feat)),
                    "metadata_group": _meta_group(feat),
                }
            )

    return pred, pd.DataFrame(coef_rows)


def _build_epoch_dataset_for_setting(
    *,
    root: Path,
    cfg: dict[str, str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    join_mode = cfg.get("join_mode", "llm_dataset")
    match_policy = cfg.get("match_policy", "full")
    feature_set = cfg.get("feature_set", "external_full")
    eci_train_sources = cfg.get("eci_train_sources", "epoch_only")
    min_feature_count = int(cfg.get("min_feature_count", "1"))
    all_feature_mode = cfg.get("all_feature_mode", "union")
    doc_only_min_doc_count = int(cfg.get("doc_only_min_doc_count", "5"))
    missingness_features = _parse_bool(cfg.get("missingness_features", "true"))
    provider_features = _parse_bool(cfg.get("provider_features", "true"))
    release_date_features = _parse_bool(cfg.get("release_date_features", "true"))
    provider_min_count = int(cfg.get("provider_min_count", "2"))

    benchmark_records = pd.read_csv(resolve_benchmark_records_path(root))
    doc_models = pd.read_csv(root / "data" / "processed" / "analysis" / "doc_models.csv")
    epoch_matches = pd.read_csv(root / "data" / "processed" / "analysis" / "doc_model_global_epoch_matches.csv")

    epoch_dataset, base_feature_cols = build_eci_training_set(
        benchmark_records,
        join_mode=join_mode,
        train_sources=eci_train_sources,
        doc_models=doc_models,
        epoch_matches=epoch_matches,
        match_policy=match_policy,
        feature_set=feature_set,
        external_matrix_path=root / "data" / "processed" / "analysis" / "external_model_benchmark_matrix.csv",
        epoch_index_path=root / "data" / "raw" / "epoch_capabilities_index.csv",
        min_feature_count=min_feature_count,
        all_feature_mode=all_feature_mode,
        doc_only_min_doc_count=doc_only_min_doc_count,
        tag_features=False,
        tag_agg="median",
        tag_include_counts=False,
        agentic_features=False,
        agentic_agg="median",
        agentic_include_counts=False,
    )

    if "eci_release_date" not in epoch_dataset.columns:
        epoch_dataset["eci_release_date"] = pd.NaT
    epoch_dataset["eci_release_date"] = pd.to_datetime(epoch_dataset["eci_release_date"], errors="coerce")
    epoch_dataset = add_epoch_provider_column(
        epoch_dataset,
        epoch_index_path=root / "data" / "raw" / "epoch_capabilities_index.csv",
    )

    feature_cols = list(base_feature_cols)
    if missingness_features:
        epoch_dataset, feature_cols = add_missingness_indicators(epoch_dataset, feature_cols)

    metadata_feature_cols: list[str] = []
    if provider_features or release_date_features:
        doc_stub = pd.DataFrame(
            {
                "id_model_version": epoch_dataset["id_model_version"],
                "provider": pd.Series([""] * len(epoch_dataset), dtype=object),
                "doc_date": pd.Series([pd.NaT] * len(epoch_dataset)),
            }
        )
        epoch_dataset, _doc_stub_out, metadata_feature_cols, _meta = add_metadata_features(
            epoch_dataset,
            doc_stub,
            include_provider_features=provider_features,
            include_release_date_features=release_date_features,
            provider_min_count=provider_min_count,
        )
        feature_cols = feature_cols + [c for c in metadata_feature_cols if c not in feature_cols]

    return epoch_dataset, feature_cols, metadata_feature_cols


def main() -> None:
    parser = argparse.ArgumentParser(description="ECI metadata-importance diagnostics.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--outdir", default="data/processed/analysis_results/defensibility_checks/eci_metadata_importance")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    outdir = root / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    results_root = root / "data" / "processed" / "analysis_results"

    metrics_rows: list[dict[str, object]] = []
    ablation_rows: list[dict[str, object]] = []
    coef_rows: list[pd.DataFrame] = []
    meta_rows: list[pd.DataFrame] = []

    for idx, setting in enumerate(SETTINGS):
        run_dir = results_root / setting.run_dir
        cfg = _parse_run_config(run_dir / "run_config.txt")
        alpha = _read_alpha(run_dir / "chosen_alpha.txt")
        dataset, feature_cols, metadata_cols = _build_epoch_dataset_for_setting(root=root, cfg=cfg)

        pred_full, coef_df = _loo_predictions_with_coefficients(dataset, feature_cols=feature_cols, alpha=alpha)
        y_true = dataset["eci"].to_numpy(float)
        met_full = _metrics(y_true, pred_full)
        metrics_rows.append(
            {
                "setting": setting.name,
                "variant": "full",
                "n_models": int(len(dataset)),
                "n_features": int(len(feature_cols)),
                "n_metadata_features": int(len(metadata_cols)),
                **met_full,
            }
        )
        coef_df["setting"] = setting.name
        coef_rows.append(coef_df)

        if not coef_df.empty:
            feat_summary = (
                coef_df.groupby(["setting", "feature", "is_metadata", "metadata_group"], as_index=False)
                .agg(
                    n_folds=("fold", "nunique"),
                    mean_coef=("coef", "mean"),
                    mean_abs_coef=("coef", lambda s: float(np.mean(np.abs(s)))),
                    sign_consistency=("coef", lambda s: float(abs(np.mean(np.sign(s))))),
                )
                .sort_values(["is_metadata", "mean_abs_coef"], ascending=[False, False])
            )
            meta_rows.append(feat_summary)

        variants: list[tuple[str, list[str]]] = [
            ("no_metadata", [c for c in feature_cols if c not in set(metadata_cols)]),
            ("no_provider_metadata", [c for c in feature_cols if not c.startswith("provider__")]),
            ("no_release_date_metadata", [c for c in feature_cols if not c.startswith("release_date_")]),
            ("metadata_only", list(metadata_cols)),
        ]
        for v_name, v_cols in variants:
            if not v_cols:
                continue
            pred_v, _ = _loo_predictions_with_coefficients(dataset, feature_cols=v_cols, alpha=alpha)
            met_v = _metrics(y_true, pred_v)
            metrics_rows.append(
                {
                    "setting": setting.name,
                    "variant": v_name,
                    "n_models": int(len(dataset)),
                    "n_features": int(len(v_cols)),
                    "n_metadata_features": int(len([c for c in v_cols if _is_metadata_feature(c)])),
                    **met_v,
                }
            )
            ci = _paired_bootstrap_ci(
                y_true,
                pred_full,
                pred_v,
                n_boot=args.n_boot,
                seed=args.seed + 100 * (idx + 1) + len(ablation_rows),
            )
            abs_full = np.abs(pred_full - y_true)
            abs_v = np.abs(pred_v - y_true)
            se_full = (pred_full - y_true) ** 2
            se_v = (pred_v - y_true) ** 2
            ablation_rows.append(
                {
                    "setting": setting.name,
                    "comparison": f"full_vs_{v_name}",
                    "n_pairs": int(len(y_true)),
                    "rmse_full": met_full["rmse"],
                    "rmse_variant": met_v["rmse"],
                    "delta_rmse_variant_minus_full": met_v["rmse"] - met_full["rmse"],
                    "delta_rmse_ci_low": ci["delta_rmse"][0],
                    "delta_rmse_ci_high": ci["delta_rmse"][1],
                    "mae_full": met_full["mae"],
                    "mae_variant": met_v["mae"],
                    "delta_mae_variant_minus_full": met_v["mae"] - met_full["mae"],
                    "delta_mae_ci_low": ci["delta_mae"][0],
                    "delta_mae_ci_high": ci["delta_mae"][1],
                    "r2_full": met_full["r2"],
                    "r2_variant": met_v["r2"],
                    "delta_r2_variant_minus_full": met_v["r2"] - met_full["r2"],
                    "delta_r2_ci_low": ci["delta_r2"][0],
                    "delta_r2_ci_high": ci["delta_r2"][1],
                    "paired_abs_error_improved_fraction_variant": float(np.mean(abs_v < abs_full)),
                    "paired_mse_improved_fraction_variant": float(np.mean(se_v < se_full)),
                    "paired_abs_error_perm_pvalue": _paired_permutation_pvalue(
                        abs_v - abs_full,
                        n_perm=args.n_perm,
                        seed=args.seed + 200 * (idx + 1) + len(ablation_rows),
                    ),
                    "paired_mse_perm_pvalue": _paired_permutation_pvalue(
                        se_v - se_full,
                        n_perm=args.n_perm,
                        seed=args.seed + 300 * (idx + 1) + len(ablation_rows),
                    ),
                }
            )

    metrics_df = pd.DataFrame(metrics_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    coef_df = pd.concat(coef_rows, ignore_index=True) if coef_rows else pd.DataFrame()
    feat_summary_df = pd.concat(meta_rows, ignore_index=True) if meta_rows else pd.DataFrame()

    metrics_df.to_csv(outdir / "eci_metadata_importance_metrics.csv", index=False)
    ablation_df.to_csv(outdir / "eci_metadata_importance_ablations.csv", index=False)
    coef_df.to_csv(outdir / "eci_metadata_importance_fold_coefficients.csv", index=False)
    feat_summary_df.to_csv(outdir / "eci_metadata_importance_feature_summary.csv", index=False)

    metadata_summary = feat_summary_df[feat_summary_df["is_metadata"] == True].copy()  # noqa: E712
    if not metadata_summary.empty:
        metadata_summary = metadata_summary.sort_values(["setting", "mean_abs_coef"], ascending=[True, False])
        metadata_summary.to_csv(outdir / "eci_metadata_importance_metadata_features.csv", index=False)

    group_rows: list[dict[str, object]] = []
    if not metadata_summary.empty:
        for (setting_name, group), g in metadata_summary.groupby(["setting", "metadata_group"]):
            group_rows.append(
                {
                    "setting": setting_name,
                    "metadata_group": group,
                    "n_features": int(len(g)),
                    "mean_abs_coef_mean": float(g["mean_abs_coef"].mean()),
                    "mean_abs_coef_sum": float(g["mean_abs_coef"].sum()),
                }
            )
    group_df = pd.DataFrame(group_rows)
    group_df.to_csv(outdir / "eci_metadata_importance_group_summary.csv", index=False)

    summary = {
        "metrics_file": str(outdir / "eci_metadata_importance_metrics.csv"),
        "ablations_file": str(outdir / "eci_metadata_importance_ablations.csv"),
        "metadata_features_file": str(outdir / "eci_metadata_importance_metadata_features.csv"),
        "group_summary_file": str(outdir / "eci_metadata_importance_group_summary.csv"),
        "n_boot": int(args.n_boot),
        "n_perm": int(args.n_perm),
        "seed": int(args.seed),
    }
    (outdir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
