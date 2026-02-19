from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from analysis.lib.join_keys import select_benchmark_key
except ModuleNotFoundError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from analysis.lib.join_keys import select_benchmark_key


_MISSING_SENTINELS = {"", "nan", "<na>", "none", "null"}


def _as_date(series: pd.Series) -> pd.Series:
    out = pd.to_datetime(series, errors="coerce")
    if out.isna().any():
        raise ValueError("Found missing/invalid doc_date values; cannot compute windowed overlaps.")
    return out


def _canonical_key(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in _MISSING_SENTINELS:
        return None
    return text


@dataclass(frozen=True)
class EvalSetRow:
    set_id: int
    source_id: str
    provider: str
    doc_date: pd.Timestamp
    model_global: str | None
    benchmarks: frozenset[str]


def _build_eval_sets(
    df: pd.DataFrame,
    *,
    include_competitors: bool,
    by_model: bool,
    key_mode: str,
    join_mode: str,
) -> list[EvalSetRow]:
    cols = ["source_id", "provider", "doc_date", "provider_model", "model_global", "benchmark_canonical"]
    for extra in ["benchmark_join_key", "benchmark_join_llm_eval", "benchmark_join_llm_dataset"]:
        if extra in df.columns:
            cols.append(extra)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    working = df[cols].copy()
    working["doc_date"] = _as_date(working["doc_date"])

    if not include_competitors:
        working = working[working["provider_model"] == True].copy()  # noqa: E712

    if key_mode == "join":
        working["bench_key"] = select_benchmark_key(working, mode=join_mode)
    elif key_mode == "canonical":
        working["bench_key"] = working["benchmark_canonical"].map(_canonical_key)
    else:
        raise ValueError(f"Unknown key_mode={key_mode!r}")

    working = working[working["bench_key"].notna()]

    group_cols = ["source_id", "provider", "doc_date"]
    if by_model:
        group_cols.append("model_global")
    else:
        working = working.drop(columns=["model_global"])

    eval_sets: list[EvalSetRow] = []
    grouped = working.groupby(group_cols, dropna=False)["bench_key"].unique()
    for group_key, bench_values in grouped.items():
        if by_model:
            source_id, provider, doc_date, model_global = group_key
        else:
            source_id, provider, doc_date = group_key
            model_global = None
        eval_sets.append(
            EvalSetRow(
                set_id=len(eval_sets),
                source_id=str(source_id),
                provider=str(provider),
                doc_date=pd.Timestamp(doc_date),
                model_global=None if model_global is None else str(model_global),
                benchmarks=frozenset(map(str, bench_values)),
            )
        )
    return eval_sets


def _pairwise_overlaps(
    eval_sets: list[EvalSetRow],
    *,
    window_days: int,
    exclude_same_source_id: bool = True,
) -> pd.DataFrame:
    rows: list[dict] = []
    eval_sets_sorted = sorted(eval_sets, key=lambda r: (r.doc_date, r.provider, r.source_id, r.model_global or ""))

    for i, a in enumerate(eval_sets_sorted):
        for b in eval_sets_sorted[i + 1 :]:
            if exclude_same_source_id and a.source_id == b.source_id:
                continue
            days_apart = abs((b.doc_date - a.doc_date).days)
            if days_apart > window_days:
                if b.doc_date >= a.doc_date:
                    break
                continue

            inter = len(a.benchmarks & b.benchmarks)
            union = len(a.benchmarks | b.benchmarks)
            denom = min(len(a.benchmarks), len(b.benchmarks))
            if union == 0 or denom == 0:
                continue

            rows.append(
                {
                    "id_a": a.set_id,
                    "id_b": b.set_id,
                    "source_id_a": a.source_id,
                    "provider_a": a.provider,
                    "doc_date_a": a.doc_date.date().isoformat(),
                    "model_global_a": a.model_global,
                    "n_benchmarks_a": len(a.benchmarks),
                    "source_id_b": b.source_id,
                    "provider_b": b.provider,
                    "doc_date_b": b.doc_date.date().isoformat(),
                    "model_global_b": b.model_global,
                    "n_benchmarks_b": len(b.benchmarks),
                    "days_apart": days_apart,
                    "intersection": inter,
                    "union": union,
                    "jaccard": inter / union,
                    "overlap_coeff": inter / denom,
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["provider_pair"] = out.apply(
        lambda r: "|".join(sorted((str(r["provider_a"]), str(r["provider_b"])))), axis=1
    )
    return out


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    denom = float(np.sum(weights))
    if denom <= 0.0:
        return float("nan")
    return float(np.sum(values * weights) / denom)


def _bayesian_bootstrap(
    pairs: pd.DataFrame,
    *,
    n_sets: int,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    id_a = pairs["id_a"].to_numpy(int)
    id_b = pairs["id_b"].to_numpy(int)
    jacc = pairs["jaccard"].to_numpy(float)
    ov = pairs["overlap_coeff"].to_numpy(float)
    provider_pair = pairs["provider_pair"].astype(str).to_numpy()

    # Precompute group indices.
    group_to_idx: dict[str, np.ndarray] = {}
    for pp in np.unique(provider_pair):
        group_to_idx[pp] = np.where(provider_pair == pp)[0]

    rows: list[dict] = []
    for b in range(n_boot):
        w = rng.exponential(1.0, size=n_sets)
        w = w / float(np.sum(w))
        pair_w = w[id_a] * w[id_b]

        rows.append(
            {
                "bootstrap": b,
                "provider_pair": "__overall__",
                "jaccard": _weighted_mean(jacc, pair_w),
                "overlap_coeff": _weighted_mean(ov, pair_w),
            }
        )

        for pp, idx in group_to_idx.items():
            ww = pair_w[idx]
            rows.append(
                {
                    "bootstrap": b,
                    "provider_pair": pp,
                    "jaccard": _weighted_mean(jacc[idx], ww),
                    "overlap_coeff": _weighted_mean(ov[idx], ww),
                }
            )

    return pd.DataFrame(rows)


def _summarize_bootstrap(reps: pd.DataFrame) -> pd.DataFrame:
    if reps.empty:
        return reps

    def _q(series: pd.Series, q: float) -> float:
        return float(series.quantile(q))

    grouped = reps.groupby("provider_pair", as_index=False)
    out = grouped.agg(
        jaccard_p50=("jaccard", "median"),
        jaccard_p05=("jaccard", lambda s: _q(s, 0.05)),
        jaccard_p95=("jaccard", lambda s: _q(s, 0.95)),
        overlap_p50=("overlap_coeff", "median"),
        overlap_p05=("overlap_coeff", lambda s: _q(s, 0.05)),
        overlap_p95=("overlap_coeff", lambda s: _q(s, 0.95)),
    )
    return out.sort_values("provider_pair")


def _leave_one_doc_influence(
    eval_sets: list[EvalSetRow],
    *,
    window_days: int,
    key_label: str,
    include_competitors: bool,
    key_mode: str,
    outpath: Path,
) -> None:
    # Influence over documents only (not doc-model sets): remove each source_id once.
    base_pairs = _pairwise_overlaps(eval_sets, window_days=window_days, exclude_same_source_id=True)
    if base_pairs.empty:
        return
    base_overall = {
        "jaccard_mean": float(base_pairs["jaccard"].mean()),
        "overlap_mean": float(base_pairs["overlap_coeff"].mean()),
        "n_pairs": int(len(base_pairs)),
    }
    rows: list[dict] = []
    for sid in sorted({r.source_id for r in eval_sets}):
        reduced = [r for r in eval_sets if r.source_id != sid]
        pairs = _pairwise_overlaps(reduced, window_days=window_days, exclude_same_source_id=True)
        if pairs.empty:
            continue
        rows.append(
            {
                "omitted_source_id": sid,
                "jaccard_mean": float(pairs["jaccard"].mean()),
                "overlap_mean": float(pairs["overlap_coeff"].mean()),
                "n_pairs": int(len(pairs)),
                "delta_jaccard_mean": float(pairs["jaccard"].mean() - base_overall["jaccard_mean"]),
                "delta_overlap_mean": float(pairs["overlap_coeff"].mean() - base_overall["overlap_mean"]),
                "window_days": window_days,
                "include_competitors": include_competitors,
                "key_mode": key_mode,
                "key_label": key_label,
            }
        )
    pd.DataFrame(rows).sort_values("delta_jaccard_mean", ascending=False).to_csv(outpath, index=False)


def _run_variant(
    df: pd.DataFrame,
    *,
    outdir: Path,
    label: str,
    window_days: int,
    include_competitors: bool,
    by_model: bool,
    key_mode: str,
    join_mode: str,
    n_boot: int,
    seed: int,
) -> None:
    eval_sets = _build_eval_sets(
        df,
        include_competitors=include_competitors,
        by_model=by_model,
        key_mode=key_mode,
        join_mode=join_mode,
    )
    pairs = _pairwise_overlaps(eval_sets, window_days=window_days, exclude_same_source_id=True)
    pairs.to_csv(outdir / f"{label}_pairs.csv", index=False)

    if pairs.empty:
        return

    # Point summaries (unweighted).
    summary_point = (
        pairs.groupby("provider_pair", as_index=False)[["jaccard", "overlap_coeff"]]
        .mean()
        .rename(columns={"jaccard": "jaccard_mean", "overlap_coeff": "overlap_mean"})
    )
    overall = pd.DataFrame(
        [
            {
                "provider_pair": "__overall__",
                "jaccard_mean": float(pairs["jaccard"].mean()),
                "overlap_mean": float(pairs["overlap_coeff"].mean()),
            }
        ]
    )
    summary_point = pd.concat([overall, summary_point], ignore_index=True)
    summary_point.to_csv(outdir / f"{label}_summary_point.csv", index=False)

    # Bayesian bootstrap uncertainty for means.
    reps = _bayesian_bootstrap(pairs, n_sets=len(eval_sets), n_boot=n_boot, seed=seed)
    reps.to_csv(outdir / f"{label}_bootstrap_replicates.csv", index=False)
    summary = _summarize_bootstrap(reps)
    summary.to_csv(outdir / f"{label}_summary_uncertainty.csv", index=False)

    # Influence analysis (doc-level only).
    if not by_model:
        _leave_one_doc_influence(
            eval_sets,
            window_days=window_days,
            key_label=label,
            include_competitors=include_competitors,
            key_mode=key_mode,
            outpath=outdir / f"{label}_leave_one_doc_influence.csv",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap uncertainty analysis for 90-day benchmark overlap.")
    parser.add_argument(
        "--input",
        default="data/processed/analysis/doc_model_measurements_reported.csv",
        help="Input measurement list CSV.",
    )
    parser.add_argument("--outdir", default="data/processed/analysis_results/overlap_uncertainty")
    parser.add_argument("--window-days", type=int, default=90)
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--join-mode",
        choices=["auto", "llm_dataset", "llm_eval", "canonical", "heuristic"],
        default="auto",
        help="Benchmark join mode for join-key variants.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)

    variants = [
        ("docs_provider_only_join", False, False, "join"),
        ("docs_provider_only_canonical", False, False, "canonical"),
        ("docs_all_models_join", True, False, "join"),
        ("doc_models_provider_only_join", False, True, "join"),
        ("doc_models_all_models_join", True, True, "join"),
    ]
    for name, include_competitors, by_model, key_mode in variants:
        _run_variant(
            df,
            outdir=outdir,
            label=f"{name}_{args.window_days}d",
            window_days=args.window_days,
            include_competitors=include_competitors,
            by_model=by_model,
            key_mode=key_mode,
            join_mode=args.join_mode,
            n_boot=args.n_boot,
            seed=args.seed,
        )

    (outdir / "run_config.txt").write_text(
        "\n".join(
            [
                f"input={args.input}",
                f"window_days={args.window_days}",
                f"n_boot={args.n_boot}",
                f"seed={args.seed}",
                f"join_mode={args.join_mode}",
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
