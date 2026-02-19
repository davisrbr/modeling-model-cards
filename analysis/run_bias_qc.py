from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def _read_kv_config(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        out[key.strip()] = val.strip()
    return out


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _coerce_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series
    text = series.astype(str).str.strip().str.lower()
    mapped = text.map({"true": True, "false": False, "1": True, "0": False, "nan": np.nan})
    # Preserve missingness; fall back to False only if truly unparseable.
    return mapped.fillna(False).astype(bool)


def _coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if ok.sum() == 0:
        return float("nan")
    return float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])))


def _interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    score = np.maximum(lo - y, y - hi)
    score = np.where(score > 0.0, score, 0.0)
    score[~np.isfinite(score)] = np.nan
    return score


def _conformal_expand(lo: np.ndarray, hi: np.ndarray, scores: np.ndarray, *, alpha: float) -> tuple[float, np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    if valid.sum() == 0:
        q = float("nan")
    else:
        q = float(np.nanquantile(scores[valid], 1.0 - alpha))
    lo2 = np.asarray(lo, dtype=float) - q
    hi2 = np.asarray(hi, dtype=float) + q
    return q, lo2, hi2


def _summary_residuals(residual: pd.Series) -> dict[str, float]:
    r = _safe_numeric(residual).to_numpy(float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {"mean": float("nan"), "median": float("nan"), "p10": float("nan"), "p90": float("nan"), "frac_pos": float("nan")}
    return {
        "mean": float(np.mean(r)),
        "median": float(np.median(r)),
        "p10": float(np.quantile(r, 0.10)),
        "p90": float(np.quantile(r, 0.90)),
        "frac_pos": float(np.mean(r > 0.0)),
    }


def _spearman(x: pd.Series, y: pd.Series) -> float:
    xs = _safe_numeric(x)
    ys = _safe_numeric(y)
    ok = xs.notna() & ys.notna()
    if ok.sum() < 3:
        return float("nan")
    return float(xs[ok].corr(ys[ok], method="spearman"))


def _label_filter(provider_model_value: bool | None) -> str:
    if provider_model_value is None:
        return "all_docs"
    return "self_docs" if provider_model_value else "other_docs"


def _eci_attach_match_methods(
    eci_docs: pd.DataFrame, epoch_matches: pd.DataFrame, *, match_policy: str
) -> pd.DataFrame:
    matches = epoch_matches[
        [
            "source_id",
            "model_global",
            "provider_model",
            "epoch_id_model_version_timewindow",
            "epoch_id_model_version_full",
            "epoch_match_method_timewindow",
            "epoch_match_method_full",
        ]
    ].copy()

    matches["epoch_id_model_version_timewindow"] = matches["epoch_id_model_version_timewindow"].astype(str)
    matches.loc[matches["epoch_id_model_version_timewindow"].isin(["nan", "None", "<NA>"]), "epoch_id_model_version_timewindow"] = np.nan

    matches["epoch_id_model_version_full"] = matches["epoch_id_model_version_full"].astype(str)
    matches.loc[matches["epoch_id_model_version_full"].isin(["nan", "None", "<NA>"]), "epoch_id_model_version_full"] = np.nan

    if match_policy == "full":
        matches["epoch_id_model_version_selected"] = matches["epoch_id_model_version_full"]
        matches["epoch_match_method_selected"] = matches["epoch_match_method_full"]
    elif match_policy == "timewindow":
        matches["epoch_id_model_version_selected"] = matches["epoch_id_model_version_timewindow"]
        matches["epoch_match_method_selected"] = matches["epoch_match_method_timewindow"]
    elif match_policy == "timewindow_or_full":
        matches["epoch_id_model_version_selected"] = matches["epoch_id_model_version_timewindow"]
        matches["epoch_match_method_selected"] = matches["epoch_match_method_timewindow"]
        missing = matches["epoch_id_model_version_selected"].isna()
        matches.loc[missing, "epoch_id_model_version_selected"] = matches.loc[missing, "epoch_id_model_version_full"]
        matches.loc[missing, "epoch_match_method_selected"] = matches.loc[missing, "epoch_match_method_full"]
    else:
        raise ValueError(f"Unknown match_policy={match_policy!r}")

    merged = eci_docs.merge(
        matches[["source_id", "model_global", "provider_model", "epoch_match_method_selected"]],
        on=["source_id", "model_global", "provider_model"],
        how="left",
        validate="many_to_one",
    )
    merged["epoch_match_method_selected"] = merged["epoch_match_method_selected"].astype(str)
    return merged


@dataclass(frozen=True)
class EciDedupRow:
    epoch_id_model_version_selected: str
    provider: str
    model_global: str
    source_id: str
    doc_date: str
    n_eci_benchmarks: int


def _coverage_col(df: pd.DataFrame) -> str:
    if "n_doc_benchmarks_with_scores_doc" in df.columns:
        return "n_doc_benchmarks_with_scores_doc"
    return "n_eci_benchmarks_with_scores_doc"


def _select_best_eci_doc(group: pd.DataFrame) -> pd.Series:
    working = group.copy()
    working["_doc_date"] = pd.to_datetime(working["doc_date"], errors="coerce")
    cov_col = _coverage_col(working)
    working["_n"] = _safe_numeric(working[cov_col]).fillna(0).astype(int)
    working = working.sort_values(["_n", "_doc_date", "source_id"], ascending=[False, True, True])
    return working.iloc[0]


def _eci_model_level_dedup(eci_docs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mid, g in eci_docs.groupby("epoch_id_model_version_selected", dropna=False):
        if pd.isna(mid):
            continue
        chosen = _select_best_eci_doc(g)
        rows.append(chosen.to_dict())
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["dedup_policy"] = "best_coverage_then_earliest"
    return out


def _eci_threshold_summaries(df: pd.DataFrame, *, thresholds: list[int]) -> pd.DataFrame:
    rows = []
    cov_col = _coverage_col(df)
    for thr in thresholds:
        subset = df[_safe_numeric(df[cov_col]).fillna(0).astype(int) >= thr]
        s = _summary_residuals(subset["eci_residual_crossfit"])
        rows.append({"min_n_eci_benchmarks": thr, "n_rows": int(len(subset)), **s})
    return pd.DataFrame(rows)


def _metr_threshold_summaries(df: pd.DataFrame, *, thresholds: list[int]) -> pd.DataFrame:
    rows = []
    for thr in thresholds:
        subset = df[_safe_numeric(df["n_doc_benchmarks_with_scores"]).fillna(0).astype(int) >= thr]
        s = _summary_residuals(subset["residual_log_p50"])
        rows.append({"min_n_doc_benchmarks": thr, "n_models": int(len(subset)), **s})
    return pd.DataFrame(rows)


def _eci_subset_metrics(df: pd.DataFrame) -> dict[str, float]:
    residual = _safe_numeric(df["eci_residual_crossfit"]).to_numpy(float)
    y = _safe_numeric(df["eci"]).to_numpy(float)
    pred_lo = _safe_numeric(df["eci_pred_predictive_p05"]).to_numpy(float)
    pred_hi = _safe_numeric(df["eci_pred_predictive_p95"]).to_numpy(float)
    cov = _coverage(y, pred_lo, pred_hi)
    return {"n": int(len(df)), "coverage_p90": cov, **_summary_residuals(pd.Series(residual))}


def _metr_subset_metrics(df: pd.DataFrame) -> dict[str, float]:
    y = np.log(_safe_numeric(df["time_horizon_min"]).to_numpy(float))
    pred_lo = _safe_numeric(df["pred_log_p05"]).to_numpy(float)
    pred_hi = _safe_numeric(df["pred_log_p95"]).to_numpy(float)
    cov = _coverage(y, pred_lo, pred_hi)
    return {"n": int(len(df)), "coverage_p90": cov, **_summary_residuals(df["residual_log_p50"])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Bias QC summaries for provider docs vs external evals (ECI/METR).")
    parser.add_argument("--eci-doc-preds", default="data/processed/analysis_results/eci_prediction_uncertainty/doc_eci_predictions_uncertainty_all_docs.csv")
    parser.add_argument("--eci-config", default="data/processed/analysis_results/eci_prediction_uncertainty/run_config.txt")
    parser.add_argument("--epoch-matches", default="data/processed/analysis/doc_model_global_epoch_matches.csv")
    parser.add_argument("--metr-root", default="data/processed/analysis_results/metr_horizon_uncertainty")
    parser.add_argument("--metr-target-sampling", default="lognormal", choices=["lognormal", "loguniform"])
    parser.add_argument("--outdir", default="data/processed/analysis_results/bias_qc")
    args = parser.parse_args()

    outdir = _ensure_dir(Path(args.outdir))

    # --- ECI ---
    eci_docs = pd.read_csv(args.eci_doc_preds)
    if not eci_docs.empty:
        if "provider_model" in eci_docs.columns:
            eci_docs["provider_model"] = _coerce_bool(eci_docs["provider_model"])
        if "n_doc_benchmarks_with_scores_doc" not in eci_docs.columns and "n_eci_benchmarks_with_scores_doc" in eci_docs.columns:
            eci_docs["n_doc_benchmarks_with_scores_doc"] = eci_docs["n_eci_benchmarks_with_scores_doc"]
        if "n_eci_benchmarks_with_scores_doc" not in eci_docs.columns and "n_doc_benchmarks_with_scores_doc" in eci_docs.columns:
            eci_docs["n_eci_benchmarks_with_scores_doc"] = eci_docs["n_doc_benchmarks_with_scores_doc"]

        if "n_doc_benchmarks_with_scores_doc" in eci_docs.columns:
            eci_docs["n_doc_benchmarks_with_scores_doc"] = _safe_numeric(eci_docs["n_doc_benchmarks_with_scores_doc"])
        if "n_eci_benchmarks_with_scores_doc" in eci_docs.columns:
            eci_docs["n_eci_benchmarks_with_scores_doc"] = _safe_numeric(eci_docs["n_eci_benchmarks_with_scores_doc"])
        eci_docs["eci_residual_crossfit"] = _safe_numeric(eci_docs["eci_residual_crossfit"])
        eci_docs["eci"] = _safe_numeric(eci_docs["eci"])
        for col in ["eci_pred_predictive_p05", "eci_pred_predictive_p50", "eci_pred_predictive_p95"]:
            if col in eci_docs.columns:
                eci_docs[col] = _safe_numeric(eci_docs[col])

        cfg = _read_kv_config(Path(args.eci_config))
        match_policy = cfg.get("match_policy", "full")
        epoch_matches = pd.read_csv(args.epoch_matches)
        eci_docs = _eci_attach_match_methods(eci_docs, epoch_matches, match_policy=match_policy)
        eci_docs["is_manual_override"] = eci_docs["epoch_match_method_selected"].astype(str) == "override_id"

        # Model-level de-duplication (best coverage doc per model version).
        eci_self = eci_docs[eci_docs["provider_model"] == True].copy()  # noqa: E712
        eci_self_dedup = _eci_model_level_dedup(eci_self)
        eci_self_dedup.to_csv(outdir / "eci_self_docs_model_dedup.csv", index=False)

        # Self vs other: aggregate doc predictions per model version in each bucket.
        self_vs_other_rows = []
        key_cols = ["epoch_id_model_version_selected"]
        for mid, g in eci_docs.groupby("epoch_id_model_version_selected", dropna=False):
            if pd.isna(mid):
                continue
            for flag in [True, False]:
                sub = g[g["provider_model"] == flag].copy()
                if sub.empty:
                    continue
                chosen = _select_best_eci_doc(sub)
                self_vs_other_rows.append(
                    {
                        "epoch_id_model_version_selected": str(mid),
                        "bucket": "self" if flag else "other",
                        "n_docs": int(len(sub)),
                        "chosen_source_id": str(chosen.get("source_id", "")),
                        "chosen_provider": str(chosen.get("provider", "")),
                        "chosen_doc_date": str(chosen.get("doc_date", "")),
                        "chosen_n_eci_benchmarks": int(_safe_numeric(pd.Series([chosen.get("n_eci_benchmarks_with_scores_doc")])).fillna(0).iloc[0]),
                        "eci": float(chosen.get("eci", np.nan)),
                        "eci_pred_crossfit": float(chosen.get("eci_pred_crossfit", np.nan)),
                        "eci_residual_crossfit": float(chosen.get("eci_residual_crossfit", np.nan)),
                        "eci_pred_predictive_p05": float(chosen.get("eci_pred_predictive_p05", np.nan)),
                        "eci_pred_predictive_p95": float(chosen.get("eci_pred_predictive_p95", np.nan)),
                        "is_manual_override": bool(chosen.get("is_manual_override", False)),
                        "eci_pred_crossfit_fallback_full": bool(chosen.get("eci_pred_crossfit_fallback_full", False)),
                    }
                )

        self_vs_other = pd.DataFrame(self_vs_other_rows)
        if not self_vs_other.empty:
            wide = self_vs_other.pivot(index="epoch_id_model_version_selected", columns="bucket")
            wide.columns = ["__".join(map(str, c)).strip() for c in wide.columns]
            wide = wide.reset_index()
            for metric in ["eci_pred_crossfit", "eci_residual_crossfit", "chosen_n_eci_benchmarks"]:
                self_col = f"{metric}__self"
                other_col = f"{metric}__other"
                if self_col in wide.columns and other_col in wide.columns:
                    wide[f"delta_other_minus_self__{metric}"] = _safe_numeric(wide[other_col]) - _safe_numeric(wide[self_col])
            wide.to_csv(outdir / "eci_self_vs_other_best_doc_by_model.csv", index=False)

        # Residual-vs-coverage relationships (doc-level, by bucket).
        corr_rows = []
        for flag in [None, True, False]:
            subset = eci_docs if flag is None else eci_docs[eci_docs["provider_model"] == flag].copy()
            corr_rows.append(
                {
                    "bucket": _label_filter(flag),
                    "n_rows": int(len(subset)),
                    "spearman_residual_vs_n_eci": _spearman(subset["eci_residual_crossfit"], subset["n_eci_benchmarks_with_scores_doc"]),
                }
            )
        pd.DataFrame(corr_rows).to_csv(outdir / "eci_residual_vs_coverage_spearman.csv", index=False)

        # Threshold summaries.
        _eci_threshold_summaries(eci_docs, thresholds=[1, 2, 3, 4, 5]).to_csv(
            outdir / "eci_threshold_summaries_all_docs.csv", index=False
        )
        _eci_threshold_summaries(eci_self, thresholds=[1, 2, 3, 4, 5]).to_csv(
            outdir / "eci_threshold_summaries_self_docs.csv", index=False
        )
        _eci_threshold_summaries(eci_docs[eci_docs["provider_model"] == False], thresholds=[1, 2, 3, 4, 5]).to_csv(  # noqa: E712
            outdir / "eci_threshold_summaries_other_docs.csv", index=False
        )

        # Mapping-sensitivity summaries (manual overrides + fallback_full).
        sens_rows = []
        for name, mask in [
            ("all", pd.Series([True] * len(eci_docs))),
            ("exclude_manual_override", ~eci_docs["is_manual_override"]),
            ("exclude_fallback_full", ~eci_docs["eci_pred_crossfit_fallback_full"].astype(bool)),
            ("exclude_manual_and_fallback", (~eci_docs["is_manual_override"]) & (~eci_docs["eci_pred_crossfit_fallback_full"].astype(bool))),
        ]:
            subset = eci_docs[mask].copy()
            sens_rows.append({"filter": name, **_eci_subset_metrics(subset)})
        pd.DataFrame(sens_rows).to_csv(outdir / "eci_mapping_sensitivity_metrics.csv", index=False)

        # Predictive interval calibration + conformal adjustment (doc-level).
        y = _safe_numeric(eci_docs["eci"]).to_numpy(float)
        lo = _safe_numeric(eci_docs["eci_pred_predictive_p05"]).to_numpy(float)
        hi = _safe_numeric(eci_docs["eci_pred_predictive_p95"]).to_numpy(float)
        base_cov = _coverage(y, lo, hi)
        scores = _interval_score(y, lo, hi)
        q, lo2, hi2 = _conformal_expand(lo, hi, scores, alpha=0.10)
        adj_cov = _coverage(y, lo2, hi2)
        pd.DataFrame(
            [
                {
                    "n_rows": int(len(eci_docs)),
                    "target_coverage": 0.90,
                    "base_coverage": base_cov,
                    "conformal_q": q,
                    "adjusted_coverage": adj_cov,
                }
            ]
        ).to_csv(outdir / "eci_interval_calibration.csv", index=False)

    # --- METR ---
    metr_root = Path(args.metr_root)
    metr_rows = []
    for label in ["self_only", "other_only", "self_plus_other"]:
        pred_path = metr_root / label / f"pred_uncertainty_{args.metr_target_sampling}.csv"
        if not pred_path.exists():
            continue
        df = pd.read_csv(pred_path)
        if df.empty:
            continue
        df["pred_log_p05"] = _safe_numeric(df["pred_log_p05"])
        df["pred_log_p50"] = _safe_numeric(df["pred_log_p50"])
        df["pred_log_p95"] = _safe_numeric(df["pred_log_p95"])
        df["residual_log_p50"] = _safe_numeric(df["residual_log_p50"])
        df["n_doc_benchmarks_with_scores"] = _safe_numeric(df["n_doc_benchmarks_with_scores"])

        base = _metr_subset_metrics(df)
        base["label"] = label
        metr_rows.append(base)

        # Interval calibration (log scale) + conformal adjustment.
        y = np.log(_safe_numeric(df["time_horizon_min"]).to_numpy(float))
        lo = df["pred_log_p05"].to_numpy(float)
        hi = df["pred_log_p95"].to_numpy(float)
        base_cov = _coverage(y, lo, hi)
        scores = _interval_score(y, lo, hi)
        q, lo2, hi2 = _conformal_expand(lo, hi, scores, alpha=0.10)
        adj_cov = _coverage(y, lo2, hi2)
        pd.DataFrame(
            [
                {
                    "label": label,
                    "target_sampling": args.metr_target_sampling,
                    "n_models": int(len(df)),
                    "target_coverage": 0.90,
                    "base_coverage": base_cov,
                    "conformal_q_log": q,
                    "adjusted_coverage": adj_cov,
                }
            ]
        ).to_csv(outdir / f"metr_interval_calibration_{label}.csv", index=False)

        # Residual vs coverage (Spearman).
        pd.DataFrame(
            [
                {
                    "label": label,
                    "target_sampling": args.metr_target_sampling,
                    "n_models": int(len(df)),
                    "spearman_residual_vs_n_doc_bench": _spearman(df["residual_log_p50"], df["n_doc_benchmarks_with_scores"]),
                }
            ]
        ).to_csv(outdir / f"metr_residual_vs_coverage_{label}.csv", index=False)

        _metr_threshold_summaries(df, thresholds=[5, 10, 20, 30, 50]).to_csv(
            outdir / f"metr_threshold_summaries_{label}.csv", index=False
        )

        # Mapping-sensitivity: read built-in exclude-approx metrics if present.
        approx_path = metr_root / label / "loo_point_metrics_excluding_approx.csv"
        if approx_path.exists():
            approx = pd.read_csv(approx_path)
            approx.to_csv(outdir / f"metr_point_metrics_excluding_approx_{label}.csv", index=False)

    if metr_rows:
        pd.DataFrame(metr_rows).to_csv(outdir / "metr_summary_metrics.csv", index=False)

    # METR self-vs-other delta table (requires both).
    self_path = metr_root / "self_only" / f"pred_uncertainty_{args.metr_target_sampling}.csv"
    other_path = metr_root / "other_only" / f"pred_uncertainty_{args.metr_target_sampling}.csv"
    if self_path.exists() and other_path.exists():
        self_df = pd.read_csv(self_path)[
            [
                "epoch_id_model_version",
                "organization",
                "time_horizon_min",
                "time_horizon_min_ci_low",
                "time_horizon_min_ci_high",
                "n_doc_benchmarks_with_scores",
                "aligned_is_approx",
                "pred_log_p50",
                "pred_log_p05",
                "pred_log_p95",
                "residual_log_p50",
            ]
        ].rename(columns={"n_doc_benchmarks_with_scores": "n_doc_benchmarks_with_scores_self"})
        other_df = pd.read_csv(other_path)[
            [
                "epoch_id_model_version",
                "n_doc_benchmarks_with_scores",
                "pred_log_p50",
                "pred_log_p05",
                "pred_log_p95",
                "residual_log_p50",
            ]
        ].rename(columns={"n_doc_benchmarks_with_scores": "n_doc_benchmarks_with_scores_other"})

        merged = self_df.merge(other_df, on="epoch_id_model_version", how="inner", suffixes=("__self", "__other"))
        merged["delta_other_minus_self__pred_log_p50"] = _safe_numeric(merged["pred_log_p50__other"]) - _safe_numeric(
            merged["pred_log_p50__self"]
        )
        merged["delta_other_minus_self__residual_log_p50"] = _safe_numeric(
            merged["residual_log_p50__other"]
        ) - _safe_numeric(merged["residual_log_p50__self"])
        merged.to_csv(outdir / "metr_self_vs_other_by_model.csv", index=False)


if __name__ == "__main__":
    main()
