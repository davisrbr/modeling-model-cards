from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CACHE_ROOT = _REPO_ROOT / "data" / "processed" / "analysis_results"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

try:
    from analysis.lib.normalization import normalize_benchmark_key, normalize_epoch_model_version
except ModuleNotFoundError:  # pragma: no cover
    import sys

    sys.path.append(str(_REPO_ROOT))
    from analysis.lib.normalization import normalize_benchmark_key, normalize_epoch_model_version

_FIG_DPI = 400
_MIN_DOC_BENCHMARKS_VARIANT = 5

# In the Codex sandbox, default user cache dirs (e.g. ~/.matplotlib, ~/.cache) may be non-writable.
# Point Matplotlib/fontconfig caches into the workspace to avoid noisy warnings + speed up imports.
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / ".cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns


_PROVIDER_NAME_ALIASES = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "deepmind": "DeepMind",
    "google deepmind": "DeepMind",
    "deepseek": "DeepSeek",
    "xai": "xAI",
    "alibaba": "Qwen",
    "qwen": "Qwen",
}


def _standardize_provider_name(provider: str | None) -> str:
    text = str(provider or "").strip()
    if not text:
        return ""
    key = text.strip().lower()
    return _PROVIDER_NAME_ALIASES.get(key, text.strip())


def _doc_kind(source_id: str, *, doc_date: str | None = None) -> str:
    sid = str(source_id).lower()
    base = "Document"
    if "technical_report" in sid:
        base = "Technical Report"
    elif "model_card" in sid:
        base = "Model Card"
    elif "system_card" in sid:
        base = "System Card"
    elif "announcement" in sid:
        base = "Announcement"
    elif sid.endswith("_paper") or "_paper" in sid:
        base = "Paper"
    elif "report" in sid:
        base = "Report"

    qualifiers: list[str] = []
    if "addendum" in sid:
        qualifiers.append("Addendum")
    if "_update" in sid or sid.endswith("update"):
        qualifiers.append("Update")

    # Optional month-year qualifier encoded in the source_id.
    month_match = re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*_(\d{4})", sid)
    if month_match:
        month = month_match.group(1).title()
        year = month_match.group(2)
        qualifiers.append(f"{month} {year}")
    elif doc_date and qualifiers:
        year_match = re.match(r"(\d{4})-\d{2}-\d{2}", str(doc_date))
        if year_match:
            qualifiers.append(year_match.group(1))

    if qualifiers:
        addons = [q for q in qualifiers if q in {"Addendum", "Update"}]
        rest = [q for q in qualifiers if q not in {"Addendum", "Update"}]
        if addons:
            kind = f"{base} {'/'.join(addons)}"
            out = kind if not rest else f"{kind} ({', '.join(rest)})"
        else:
            out = f"{base} ({', '.join(qualifiers)})"
    else:
        out = base

    # Shorten years in parentheses/qualifiers: 2024 -> '24.
    return re.sub(r"\b20(\d{2})\b", r"'\1", out)


def _format_provider_model(provider: str | None, model: str | None) -> str:
    prov = _standardize_provider_name(provider)
    mod = str(model or "").strip()
    if prov and mod:
        return f"{prov}: {mod}"
    return prov or mod or ""


def _format_model_only(provider: str | None, model: str | None) -> str:
    mod = str(model or "").strip()
    if mod:
        return mod
    return _standardize_provider_name(provider)


def _doc_total_benchmark_counts(benchmark_records_path: Path) -> pd.Series:
    df = pd.read_csv(benchmark_records_path)
    if df.empty or "source_id" not in df.columns or "benchmark_canonical" not in df.columns:
        return pd.Series(dtype=int)
    df = df[df["benchmark_canonical"].notna()].copy()
    if "value" in df.columns:
        df = df[df["value"].notna()].copy()
    df["benchmark_key"] = df["benchmark_canonical"].map(normalize_benchmark_key)
    df = df[df["benchmark_key"].notna()].copy()
    counts = df.groupby("source_id")["benchmark_key"].nunique()

    fallback_path = _REPO_ROOT / "data" / "processed" / "analysis_llm" / "doc_model_measurements_reported.csv"
    if fallback_path.exists():
        fallback = pd.read_csv(fallback_path)
        if {"source_id", "benchmark_canonical"}.issubset(fallback.columns):
            fallback = fallback[fallback["benchmark_canonical"].notna()].copy()
            fallback["benchmark_key"] = fallback["benchmark_canonical"].map(normalize_benchmark_key)
            fallback = fallback[fallback["benchmark_key"].notna()].copy()
            fallback_counts = fallback.groupby("source_id")["benchmark_key"].nunique()
            missing = fallback_counts.index.difference(counts.index)
            if len(missing):
                counts = pd.concat([counts, fallback_counts.loc[missing]])

    return counts


def _load_epoch_model_display_names(epoch_capabilities_index_csv: Path) -> dict[str, str]:
    if not epoch_capabilities_index_csv.exists():
        return {}
    df = pd.read_csv(epoch_capabilities_index_csv)
    if "id_model_version" not in df.columns:
        return {}

    def pick(row: pd.Series) -> str:
        for col in ("Display name", "Unique display name", "Model"):
            val = row.get(col)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return str(row.get("id_model_version", "")).strip()

    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        key = row.get("id_model_version")
        if not isinstance(key, str) or not key.strip():
            continue
        mapping[key.strip()] = pick(row)
    return mapping


def _clean_epoch_display_name(name: str) -> str:
    text = str(name).strip()
    if not text:
        return text

    # Standardize/shorten parenthetical release-month qualifiers (e.g. "(October 2024)" -> "(Oct '24)").
    def repl(match: re.Match[str]) -> str:
        month = match.group(1)[:3].title()
        year = match.group(2)[-2:]
        return f" ({month} '{year})"

    text = re.sub(r"\s*\(\s*([A-Za-z]+)\s+(\d{4})\s*\)\s*$", repl, text)

    return text


def _strip_thinking_parenthetical(name: str) -> str:
    text = str(name).strip()
    if not text:
        return text

    def repl(match: re.Match[str]) -> str:
        inner = match.group(1)
        if "thinking" not in inner.lower():
            return match.group(0)
        cleaned = re.sub(r"(?i)\bno\s+thinking\b", "", inner)
        cleaned = re.sub(r"(?i)\b\d+(?:\.\d+)?\s*k?\s*thinking\b", "", cleaned)
        cleaned = re.sub(r"(?i)\bthinking\b", "", cleaned)
        cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,")
        return f" ({cleaned})" if cleaned else ""

    text = re.sub(r"\(([^)]*)\)", repl, text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_thinking_tokens(name: str) -> int | None:
    text = str(name).lower()
    if "thinking" not in text:
        return None
    if "no thinking" in text:
        return 0
    match = re.search(r"(\d+(?:\.\d+)?)\s*k\s*thinking", text)
    if match:
        return int(float(match.group(1)) * 1000)
    match = re.search(r"(\d+(?:\.\d+)?)\s*thinking", text)
    if match:
        return int(float(match.group(1)))
    return None


def _drop_redundant_thinking_variants(
    df: pd.DataFrame,
    *,
    name_col: str,
    provider_col: str | None = None,
) -> pd.DataFrame:
    if df.empty or name_col not in df.columns:
        return df
    out = df.copy()
    out["_thinking_base"] = out[name_col].map(_strip_thinking_parenthetical)
    out["_thinking_tokens"] = out[name_col].map(_extract_thinking_tokens)
    out["_is_no_thinking"] = out[name_col].str.contains("no thinking", case=False, na=False)
    out["_thinking_tokens"] = out["_thinking_tokens"].fillna(-1)

    group_cols = ["_thinking_base"]
    if provider_col and provider_col in out.columns:
        group_cols.insert(0, provider_col)

    out = out.sort_values(
        group_cols + ["_is_no_thinking", "_thinking_tokens"],
        ascending=[True] * len(group_cols) + [False, False],
    )
    out = out.drop_duplicates(subset=group_cols, keep="first")
    out[name_col] = out["_thinking_base"]
    return out.drop(columns=["_thinking_base", "_thinking_tokens", "_is_no_thinking"], errors="ignore")


def _eci_doc_label(row: pd.Series) -> str:
    provider = row.get("provider")
    model = row.get("model_global")

    source_id = row.get("source_id")
    doc_date = row.get("doc_date")
    kind = _doc_kind(source_id, doc_date=str(doc_date) if pd.notna(doc_date) else None)
    return f"{_format_model_only(provider, model)}, {kind}".strip(", ")


_DOC_KIND_ABBREV = {
    "Technical Report": "TR",
    "Model Card": "MC",
    "System Card": "SC",
    "Announcement": "Ann",
    "Paper": "Paper",
    "Report": "Report",
    "Document": "Doc",
}

_PROVIDER_ORDER = ["Google", "Anthropic", "OpenAI", "Meta", "Qwen", "DeepSeek"]
_PROVIDER_ORDER_MAP = {name.lower(): idx for idx, name in enumerate(_PROVIDER_ORDER)}


def _provider_group(name: str | None) -> str:
    text = str(name or "").strip().lower()
    if not text:
        return "Other"
    if "deepmind" in text or "google" in text or "gemini" in text:
        return "Google"
    if "qwen" in text or "alibaba" in text:
        return "Qwen"
    if "openai" in text or text.startswith("gpt"):
        return "OpenAI"
    if "meta" in text or "llama" in text:
        return "Meta"
    if "anthropic" in text or "claude" in text:
        return "Anthropic"
    if "deepseek" in text:
        return "DeepSeek"
    return "Other"


def _provider_sort_key(name: str | None) -> tuple[int, str]:
    group = _provider_group(name)
    order = _PROVIDER_ORDER_MAP.get(group.lower(), 99)
    return order, group


def _abbrev_doc_kind(kind: str) -> str:
    text = str(kind or "").strip()
    if not text:
        return ""
    for full, abbr in _DOC_KIND_ABBREV.items():
        if text.startswith(full):
            rest = text[len(full) :].strip()
            rest = rest.replace("Addendum", "Add").replace("Update", "Upd")
            out = abbr if not rest else f"{abbr} {rest}"
            return out.strip()
    return text


def _unique_in_order(items: list[str]) -> list[str]:
    seen = set()
    out: list[str] = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _provider_panel_specs(groups: list[str]) -> list[tuple[str, list[str]]]:
    specs: list[tuple[str, list[str]]] = []
    i = 0
    while i < len(groups):
        group = groups[i]
        if group == "Qwen" and "DeepSeek" in groups:
            specs.append(("Qwen + DeepSeek", ["Qwen", "DeepSeek"]))
            i += 1
            if i < len(groups) and groups[i] == "DeepSeek":
                i += 1
            continue
        if group == "DeepSeek" and "Qwen" in groups:
            i += 1
            continue
        specs.append((group, [group]))
        i += 1
    return specs


def _metr_doc_summary_by_model(doc_sources_path: Path) -> dict[str, str]:
    if not doc_sources_path.exists():
        return {}
    df = pd.read_csv(doc_sources_path)
    if df.empty or "epoch_id_model_version" not in df.columns:
        return {}

    out: dict[str, str] = {}
    for mid, g in df.groupby("epoch_id_model_version", dropna=False):
        if not isinstance(mid, str) or not mid.strip():
            continue
        g = g.dropna(subset=["source_id"]).copy()
        if g.empty:
            continue

        def summarize(role: str) -> tuple[str, int]:
            subset = g[g["report_role"] == role].copy()
            if subset.empty:
                return "", 0
            subset = subset.drop_duplicates(subset=["source_id"]).sort_values("doc_date", ascending=True)
            kinds = [_abbrev_doc_kind(k) for k in subset.get("doc_kind", []).tolist()]
            kinds = _unique_in_order(kinds)
            return "+".join(kinds), int(subset["source_id"].nunique())

        self_kinds, n_self = summarize("self")
        other_kinds, n_other = summarize("other")

        if self_kinds and not other_kinds:
            out[mid] = self_kinds
        elif self_kinds and other_kinds:
            other_part = other_kinds if n_other <= 2 else f"{n_other} docs"
            out[mid] = f"self {self_kinds}; other {other_part}"
        elif other_kinds:
            out[mid] = other_kinds if n_other <= 2 else f"other {n_other} docs"

    return out


def _prepare_eci_plot_df(
    eci_doc_path: Path,
    *,
    provider_only: bool,
    min_doc_benchmarks: int | None = None,
    doc_benchmark_counts: pd.Series | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(eci_doc_path)
    if df.empty:
        return df
    if provider_only and "provider_model" in df.columns:
        df = df[df["provider_model"] == True].copy()  # noqa: E712
    if min_doc_benchmarks is not None:
        if doc_benchmark_counts is not None and "source_id" in df.columns:
            df = df.copy()
            df["n_doc_benchmarks_total"] = df["source_id"].map(doc_benchmark_counts).fillna(0).astype(int)
            df = df[df["n_doc_benchmarks_total"] >= min_doc_benchmarks].copy()
        elif "n_doc_benchmarks_with_scores_doc" in df.columns:
            df = df[df["n_doc_benchmarks_with_scores_doc"] >= min_doc_benchmarks].copy()
    df["label"] = df.apply(_eci_doc_label, axis=1)
    df["_provider_group"] = df["provider"].map(_provider_group)
    df["_provider_order"] = df["_provider_group"].map(lambda g: _PROVIDER_ORDER_MAP.get(g.lower(), 99))
    df["_doc_date"] = pd.to_datetime(df.get("doc_date"), errors="coerce")

    epoch_ci_path = _REPO_ROOT / "data" / "raw" / "epoch_capabilities_index.csv"
    epoch_ci = pd.read_csv(epoch_ci_path) if epoch_ci_path.exists() else pd.DataFrame()
    if {"id_model_version", "eci_ci_low", "eci_ci_high"}.issubset(epoch_ci.columns):
        epoch_ci = epoch_ci[["id_model_version", "eci_ci_low", "eci_ci_high"]].copy()
        epoch_ci["eci_ci_low"] = pd.to_numeric(epoch_ci["eci_ci_low"], errors="coerce")
        epoch_ci["eci_ci_high"] = pd.to_numeric(epoch_ci["eci_ci_high"], errors="coerce")
        epoch_ci = epoch_ci.dropna(subset=["eci_ci_low", "eci_ci_high"]).drop_duplicates(subset=["id_model_version"])
        df = df.merge(
            epoch_ci.rename(columns={"id_model_version": "epoch_id_model_version_selected"}),
            on="epoch_id_model_version_selected",
            how="left",
        )
    else:
        df["eci_ci_low"] = np.nan
        df["eci_ci_high"] = np.nan

    return df


def _metr_doc_benchmark_counts(
    doc_sources_path: Path | None,
    doc_benchmark_counts: pd.Series | None,
) -> pd.Series:
    if doc_sources_path is None or doc_benchmark_counts is None or doc_benchmark_counts.empty:
        return pd.Series(dtype=int)
    if not doc_sources_path.exists():
        return pd.Series(dtype=int)
    doc_sources = pd.read_csv(doc_sources_path)
    if doc_sources.empty or not {"source_id", "epoch_id_model_version"}.issubset(doc_sources.columns):
        return pd.Series(dtype=int)
    doc_sources = doc_sources.copy()
    doc_sources["epoch_id_model_version"] = doc_sources["epoch_id_model_version"].astype(str).str.strip()
    doc_sources["n_doc_benchmarks_total"] = (
        doc_sources["source_id"].map(doc_benchmark_counts).fillna(0).astype(int)
    )
    return doc_sources.groupby("epoch_id_model_version")["n_doc_benchmarks_total"].max()


def plot_eci_predictions_vs_true(
    eci_doc_path: Path,
    outpath: Path,
    *,
    provider_only: bool = False,
    min_doc_benchmarks: int | None = None,
    doc_benchmark_counts: pd.Series | None = None,
) -> None:
    df = _prepare_eci_plot_df(
        eci_doc_path,
        provider_only=provider_only,
        min_doc_benchmarks=min_doc_benchmarks,
        doc_benchmark_counts=doc_benchmark_counts,
    )
    if df.empty:
        return

    df = df.sort_values(["_provider_order", "eci", "label"], ascending=[True, True, True])
    y = np.arange(len(df))

    true = df["eci"].to_numpy(float)
    true_lo = df["eci_ci_low"].to_numpy(float)
    true_hi = df["eci_ci_high"].to_numpy(float)
    has_true_ci = np.isfinite(true_lo) & np.isfinite(true_hi) & (true_hi >= true_lo)

    pred = df["eci_pred_predictive_p50"].to_numpy(float)
    pred_lo = df["eci_pred_predictive_p05"].to_numpy(float)
    pred_hi = df["eci_pred_predictive_p95"].to_numpy(float)
    has_pred = np.isfinite(pred) & np.isfinite(pred_lo) & np.isfinite(pred_hi) & (pred_hi >= pred_lo)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, max(6.0, 0.28 * len(df))))

    ax.scatter(true, y, color="black", label="Epoch ECI (true)", zorder=3)
    if has_true_ci.any():
        ax.errorbar(
            true[has_true_ci],
            y[has_true_ci],
            xerr=np.vstack(
                [
                    np.maximum(0.0, true[has_true_ci] - true_lo[has_true_ci]),
                    np.maximum(0.0, true_hi[has_true_ci] - true[has_true_ci]),
                ]
            ),
            fmt="none",
            ecolor="black",
            elinewidth=1,
            capsize=2,
            zorder=3,
        )

    if has_pred.any():
        ax.errorbar(
            pred[has_pred],
            y[has_pred],
            xerr=np.vstack(
                [
                    np.maximum(0.0, pred[has_pred] - pred_lo[has_pred]),
                    np.maximum(0.0, pred_hi[has_pred] - pred[has_pred]),
                ]
            ),
            fmt="o",
            color="#F58518",
            ecolor="#F58518",
            elinewidth=1,
            capsize=2,
            label="Release Predicted (p50 ± 90%)",
            zorder=2,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("ECI (scalar)")
    ax.set_title("ECI vs release-predicted ECI (doc features; predictive interval)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(outpath, dpi=_FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_eci_residuals(
    eci_doc_path: Path,
    outpath: Path,
    *,
    provider_only: bool = False,
    min_doc_benchmarks: int | None = None,
    doc_benchmark_counts: pd.Series | None = None,
) -> None:
    df = _prepare_eci_plot_df(
        eci_doc_path,
        provider_only=provider_only,
        min_doc_benchmarks=min_doc_benchmarks,
        doc_benchmark_counts=doc_benchmark_counts,
    )
    if df.empty:
        return

    df = df.sort_values(["_provider_order", "eci_residual_crossfit", "label"], ascending=[True, True, True])

    df["resid_p05"] = df["eci_pred_predictive_p05"] - df["eci"]
    df["resid_p95"] = df["eci_pred_predictive_p95"] - df["eci"]

    y = np.arange(len(df))
    x = df["eci_residual_crossfit"].to_numpy(float)
    xerr = np.vstack(
        [
            np.maximum(0.0, x - df["resid_p05"].to_numpy(float)),
            np.maximum(0.0, df["resid_p95"].to_numpy(float) - x),
        ]
    )

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, max(6.0, 0.28 * len(df))))
    ax.barh(y, x, color="#4C78A8")
    ax.errorbar(x, y, xerr=xerr, fmt="none", ecolor="black", elinewidth=1, capsize=2)
    ax.axvline(0.0, color="black", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("ECI residual (release-predicted − true)")
    ax.set_title("ECI residuals from document-reported benchmark scores")
    fig.tight_layout()
    fig.savefig(outpath, dpi=_FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_eci_predictions_vs_true_by_provider(
    eci_doc_path: Path,
    outpath: Path,
    *,
    provider_only: bool = False,
    min_doc_benchmarks: int | None = None,
    doc_benchmark_counts: pd.Series | None = None,
) -> None:
    df = _prepare_eci_plot_df(
        eci_doc_path,
        provider_only=provider_only,
        min_doc_benchmarks=min_doc_benchmarks,
        doc_benchmark_counts=doc_benchmark_counts,
    )
    if df.empty:
        return

    groups_present = [g for g in _PROVIDER_ORDER if g in set(df["_provider_group"])]
    if "Other" in set(df["_provider_group"]):
        groups_present.append("Other")
    if not groups_present:
        return

    # Qwen and DeepSeek are shown in one panel to reduce empty space while preserving labels.
    panel_specs = _provider_panel_specs(groups_present)

    # Compute global x-limits.
    true = df["eci"].to_numpy(float)
    true_lo = df["eci_ci_low"].to_numpy(float)
    true_hi = df["eci_ci_high"].to_numpy(float)
    pred = df["eci_pred_predictive_p50"].to_numpy(float)
    pred_lo = df["eci_pred_predictive_p05"].to_numpy(float)
    pred_hi = df["eci_pred_predictive_p95"].to_numpy(float)
    x_min = np.nanmin(np.concatenate([true_lo, pred_lo, true, pred]))
    x_max = np.nanmax(np.concatenate([true_hi, pred_hi, true, pred]))

    ncols = 2
    nrows = int(math.ceil(len(panel_specs) / ncols))
    max_group_size = max(df[df["_provider_group"].isin(members)].shape[0] for _, members in panel_specs)
    row_height = max(2.8, 0.25 * max_group_size)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, row_height * nrows), sharex=True)
    axes = np.atleast_1d(axes).reshape(nrows, ncols)

    sns.set_theme(style="whitegrid")
    for idx, (panel_name, members) in enumerate(panel_specs):
        ax = axes[idx // ncols, idx % ncols]
        gdf = df[df["_provider_group"].isin(members)].sort_values(
            ["_provider_order", "_doc_date", "eci", "label"], ascending=[True, False, True, True]
        )
        if gdf.empty:
            ax.axis("off")
            continue

        sep_positions: list[int] = []
        if len(members) > 1:
            y_positions: list[int] = []
            y_labels: list[str] = []
            y_val = 0
            last_provider: str | None = None
            for provider, label in zip(gdf["_provider_group"].tolist(), gdf["label"].tolist()):
                if last_provider is not None and provider != last_provider:
                    sep_positions.append(y_val)
                    y_val += 1
                y_positions.append(y_val)
                y_labels.append(f"{provider}: {label}")
                y_val += 1
                last_provider = provider
            gdf = gdf.copy()
            gdf["_y"] = y_positions
            gdf["_panel_label"] = y_labels
            y = gdf["_y"].to_numpy(int)
        else:
            y = np.arange(len(gdf))

        true = gdf["eci"].to_numpy(float)
        true_lo = gdf["eci_ci_low"].to_numpy(float)
        true_hi = gdf["eci_ci_high"].to_numpy(float)
        has_true_ci = np.isfinite(true_lo) & np.isfinite(true_hi) & (true_hi >= true_lo)

        pred = gdf["eci_pred_predictive_p50"].to_numpy(float)
        pred_lo = gdf["eci_pred_predictive_p05"].to_numpy(float)
        pred_hi = gdf["eci_pred_predictive_p95"].to_numpy(float)
        has_pred = np.isfinite(pred) & np.isfinite(pred_lo) & np.isfinite(pred_hi) & (pred_hi >= pred_lo)

        ax.scatter(true, y, color="black", zorder=3)
        if has_true_ci.any():
            ax.errorbar(
                true[has_true_ci],
                y[has_true_ci],
                xerr=np.vstack(
                    [
                        np.maximum(0.0, true[has_true_ci] - true_lo[has_true_ci]),
                        np.maximum(0.0, true_hi[has_true_ci] - true[has_true_ci]),
                    ]
                ),
                fmt="none",
                ecolor="black",
                elinewidth=1,
                capsize=2,
                zorder=3,
            )

        if has_pred.any():
            ax.errorbar(
                pred[has_pred],
                y[has_pred],
                xerr=np.vstack(
                    [
                        np.maximum(0.0, pred[has_pred] - pred_lo[has_pred]),
                        np.maximum(0.0, pred_hi[has_pred] - pred[has_pred]),
                    ]
                ),
                fmt="o",
                color="#F58518",
                ecolor="#F58518",
                elinewidth=1,
                capsize=2,
                zorder=2,
            )

        ax.set_yticks(y)
        if "_panel_label" in gdf.columns:
            ax.set_yticklabels(gdf["_panel_label"])
        else:
            ax.set_yticklabels(gdf["label"])
        ax.tick_params(axis="y", labelsize=11)
        ax.set_title(panel_name, fontsize=15)
        ax.set_xlim(x_min, x_max)
        ax.invert_yaxis()
        if sep_positions:
            for sep_y in sep_positions:
                ax.axhline(sep_y, color="#BBBBBB", linewidth=1.0, alpha=0.7, zorder=1)

    legend_handles = [
        Line2D([0], [0], marker="o", color="black", linestyle="none", label="Epoch ECI (true)"),
        Line2D([0], [0], marker="o", color="#F58518", linestyle="none", label="Model Card (Predicted)"),
    ]
    legend_slots = [
        axes[idx // ncols, idx % ncols] for idx in range(len(panel_specs), nrows * ncols)
    ]
    if legend_slots:
        legend_ax = legend_slots[0]
        legend_ax.axis("off")
        legend_ax.legend(
            handles=legend_handles,
            loc="center",
            bbox_to_anchor=(0.5, 0.58),
            frameon=True,
            fontsize=13,
            handlelength=1.2,
            borderpad=1.0,
        )
        for extra_ax in legend_slots[1:]:
            extra_ax.axis("off")
    else:
        fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=2, frameon=True, fontsize=12)

    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(outpath, dpi=_FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_eci_predictions_vs_true_collapsed(
    eci_doc_path: Path,
    outpath: Path,
    *,
    provider_only: bool = False,
    min_doc_benchmarks: int | None = None,
    doc_benchmark_counts: pd.Series | None = None,
) -> None:
    df = _prepare_eci_plot_df(
        eci_doc_path,
        provider_only=provider_only,
        min_doc_benchmarks=min_doc_benchmarks,
        doc_benchmark_counts=doc_benchmark_counts,
    )
    if df.empty:
        return

    if "eci_pred_predictive_p50" not in df.columns:
        return

    agg = (
        df.groupby(["epoch_id_model_version_selected", "provider", "model_global"], as_index=False)
        .agg(
            eci=("eci", "first"),
            eci_ci_low=("eci_ci_low", "first"),
            eci_ci_high=("eci_ci_high", "first"),
            pred_p50=("eci_pred_predictive_p50", "median"),
            pred_p05=("eci_pred_predictive_p05", lambda x: float(np.nanquantile(x, 0.05))),
            pred_p95=("eci_pred_predictive_p95", lambda x: float(np.nanquantile(x, 0.95))),
            n_docs=("source_id", "nunique"),
            doc_date_max=("_doc_date", "max"),
        )
        .reset_index(drop=True)
    )
    agg["label"] = agg.apply(lambda r: _format_model_only(r.get("provider"), r.get("model_global")), axis=1)
    agg["_provider_group"] = agg["provider"].map(_provider_group)
    agg["_provider_order"] = agg["_provider_group"].map(lambda g: _PROVIDER_ORDER_MAP.get(g.lower(), 99))
    agg = agg.sort_values(["_provider_order", "eci", "label"], ascending=[True, True, True])

    y = np.arange(len(agg))
    true = agg["eci"].to_numpy(float)
    true_lo = agg["eci_ci_low"].to_numpy(float)
    true_hi = agg["eci_ci_high"].to_numpy(float)
    pred = agg["pred_p50"].to_numpy(float)
    pred_lo = agg["pred_p05"].to_numpy(float)
    pred_hi = agg["pred_p95"].to_numpy(float)
    sizes = 30 + 20 * np.log1p(agg["n_docs"].to_numpy(float))

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, max(5.5, 0.28 * len(agg))))

    ax.scatter(true, y, color="black", label="Epoch ECI (true)", zorder=3)
    has_true_ci = np.isfinite(true_lo) & np.isfinite(true_hi) & (true_hi >= true_lo)
    if has_true_ci.any():
        ax.errorbar(
            true[has_true_ci],
            y[has_true_ci],
            xerr=np.vstack(
                [
                    np.maximum(0.0, true[has_true_ci] - true_lo[has_true_ci]),
                    np.maximum(0.0, true_hi[has_true_ci] - true[has_true_ci]),
                ]
            ),
            fmt="none",
            ecolor="black",
            elinewidth=1,
            capsize=2,
            zorder=3,
        )

    for yi, lo, hi in zip(y, pred_lo, pred_hi):
        if np.isfinite(lo) and np.isfinite(hi):
            ax.hlines(yi, lo, hi, color="#F58518", linewidth=1)
    ax.scatter(pred, y, color="#F58518", s=sizes, zorder=2, label="Release Predicted (median)")

    ax.set_yticks(y)
    ax.set_yticklabels(agg["label"])
    ax.set_xlabel("ECI (scalar)")
    ax.set_title("ECI vs release-predicted ECI (self-only; collapsed by model)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(outpath, dpi=_FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_eci_predictions_vs_true_collapsed_by_provider(
    eci_doc_path: Path,
    outpath: Path,
    *,
    provider_only: bool = False,
    min_doc_benchmarks: int | None = None,
    doc_benchmark_counts: pd.Series | None = None,
) -> None:
    df = _prepare_eci_plot_df(
        eci_doc_path,
        provider_only=provider_only,
        min_doc_benchmarks=min_doc_benchmarks,
        doc_benchmark_counts=doc_benchmark_counts,
    )
    if df.empty:
        return

    agg = (
        df.groupby(["epoch_id_model_version_selected", "provider", "model_global"], as_index=False)
        .agg(
            eci=("eci", "first"),
            eci_ci_low=("eci_ci_low", "first"),
            eci_ci_high=("eci_ci_high", "first"),
            pred_p50=("eci_pred_predictive_p50", "median"),
            pred_p05=("eci_pred_predictive_p05", lambda x: float(np.nanquantile(x, 0.05))),
            pred_p95=("eci_pred_predictive_p95", lambda x: float(np.nanquantile(x, 0.95))),
            n_docs=("source_id", "nunique"),
            doc_date_max=("_doc_date", "max"),
        )
        .reset_index(drop=True)
    )
    if agg.empty:
        return

    agg["label"] = agg.apply(lambda r: _format_model_only(r.get("provider"), r.get("model_global")), axis=1)
    agg["_provider_group"] = agg["provider"].map(_provider_group)
    agg["_provider_order"] = agg["_provider_group"].map(lambda g: _PROVIDER_ORDER_MAP.get(g.lower(), 99))

    groups = [g for g in _PROVIDER_ORDER if g in set(agg["_provider_group"])]
    if "Other" in set(agg["_provider_group"]):
        groups.append("Other")
    if not groups:
        return
    panel_specs = _provider_panel_specs(groups)

    true = agg["eci"].to_numpy(float)
    true_lo = agg["eci_ci_low"].to_numpy(float)
    true_hi = agg["eci_ci_high"].to_numpy(float)
    pred_lo = agg["pred_p05"].to_numpy(float)
    pred_hi = agg["pred_p95"].to_numpy(float)
    x_min = np.nanmin(np.concatenate([true_lo, pred_lo, true]))
    x_max = np.nanmax(np.concatenate([true_hi, pred_hi, true]))

    ncols = 2
    nrows = int(math.ceil(len(panel_specs) / ncols))
    max_group_size = max(agg[agg["_provider_group"].isin(members)].shape[0] for _, members in panel_specs)
    row_height = max(2.8, 0.25 * max_group_size)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, row_height * nrows), sharex=True)
    axes = np.atleast_1d(axes).reshape(nrows, ncols)

    sns.set_theme(style="whitegrid")
    for idx, (panel_name, members) in enumerate(panel_specs):
        ax = axes[idx // ncols, idx % ncols]
        gdf = agg[agg["_provider_group"].isin(members)].sort_values(
            ["_provider_order", "doc_date_max", "eci", "label"], ascending=[True, False, True, True]
        )
        if gdf.empty:
            ax.axis("off")
            continue
        sep_positions: list[int] = []
        if len(members) > 1:
            y_positions: list[int] = []
            y_labels: list[str] = []
            y_val = 0
            last_provider: str | None = None
            for provider, label in zip(gdf["_provider_group"].tolist(), gdf["label"].tolist()):
                if last_provider is not None and provider != last_provider:
                    sep_positions.append(y_val)
                    y_val += 1
                y_positions.append(y_val)
                y_labels.append(f"{provider}: {label}")
                y_val += 1
                last_provider = provider
            gdf = gdf.copy()
            gdf["_y"] = y_positions
            gdf["_panel_label"] = y_labels
            y = gdf["_y"].to_numpy(int)
        else:
            y = np.arange(len(gdf))
        true = gdf["eci"].to_numpy(float)
        true_lo = gdf["eci_ci_low"].to_numpy(float)
        true_hi = gdf["eci_ci_high"].to_numpy(float)
        pred = gdf["pred_p50"].to_numpy(float)
        pred_lo = gdf["pred_p05"].to_numpy(float)
        pred_hi = gdf["pred_p95"].to_numpy(float)
        sizes = 30 + 20 * np.log1p(gdf["n_docs"].to_numpy(float))

        ax.scatter(true, y, color="black", zorder=3)
        has_true_ci = np.isfinite(true_lo) & np.isfinite(true_hi) & (true_hi >= true_lo)
        if has_true_ci.any():
            ax.errorbar(
                true[has_true_ci],
                y[has_true_ci],
                xerr=np.vstack(
                    [
                        np.maximum(0.0, true[has_true_ci] - true_lo[has_true_ci]),
                        np.maximum(0.0, true_hi[has_true_ci] - true[has_true_ci]),
                    ]
                ),
                fmt="none",
                ecolor="black",
                elinewidth=1,
                capsize=2,
                zorder=3,
            )

        for yi, lo, hi in zip(y, pred_lo, pred_hi):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.hlines(yi, lo, hi, color="#F58518", linewidth=1)
        ax.scatter(pred, y, color="#F58518", s=sizes, zorder=2)

        ax.set_yticks(y)
        if "_panel_label" in gdf.columns:
            ax.set_yticklabels(gdf["_panel_label"])
        else:
            ax.set_yticklabels(gdf["label"])
        ax.tick_params(axis="y", labelsize=12)
        ax.set_title(panel_name, fontsize=15)
        ax.set_xlim(x_min, x_max)
        ax.invert_yaxis()
        if sep_positions:
            for sep_y in sep_positions:
                ax.axhline(sep_y, color="#BBBBBB", linewidth=1.0, alpha=0.7, zorder=1)

    legend_handles = [
        Line2D([0], [0], marker="o", color="black", linestyle="none", label="Epoch ECI (true)"),
        Line2D([0], [0], marker="o", color="#F58518", linestyle="none", label="Model Card (Predicted)"),
    ]
    legend_slots = [
        axes[idx // ncols, idx % ncols] for idx in range(len(panel_specs), nrows * ncols)
    ]
    if legend_slots:
        legend_ax = legend_slots[0]
        legend_ax.axis("off")
        legend_ax.legend(
            handles=legend_handles,
            loc="center",
            bbox_to_anchor=(0.5, 0.58),
            frameon=True,
            fontsize=13,
            handlelength=1.2,
            borderpad=1.0,
        )
        for extra_ax in legend_slots[1:]:
            extra_ax.axis("off")
    else:
        fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=2, frameon=True, fontsize=12)

    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(outpath, dpi=_FIG_DPI, bbox_inches="tight")
    plt.close(fig)
def plot_metr_horizon_predictions(
    pred_path: Path,
    outpath: Path,
    *,
    title: str,
    doc_sources_path: Path | None = None,
    min_doc_benchmarks: int | None = None,
    doc_benchmark_counts: pd.Series | None = None,
) -> None:
    df = pd.read_csv(pred_path)
    if df.empty:
        return
    if min_doc_benchmarks is not None:
        model_counts = _metr_doc_benchmark_counts(doc_sources_path, doc_benchmark_counts)
        if not model_counts.empty:
            df = df.copy()
            df["epoch_id_model_version"] = df["epoch_id_model_version"].astype(str).str.strip()
            df["n_doc_benchmarks_total"] = (
                df["epoch_id_model_version"].map(model_counts).fillna(0).astype(int)
            )
            df = df[df["n_doc_benchmarks_total"] >= min_doc_benchmarks].copy()
        elif "n_doc_benchmarks_with_scores" in df.columns:
            df = df[df["n_doc_benchmarks_with_scores"] >= min_doc_benchmarks].copy()
    df["_provider_group"] = df["organization"].map(_provider_group)
    df["_provider_order"] = df["_provider_group"].map(lambda g: _PROVIDER_ORDER_MAP.get(g.lower(), 99))
    df = df.sort_values(["_provider_order", "time_horizon_min"], ascending=[True, True]).copy()

    epoch_display_names = _load_epoch_model_display_names(_REPO_ROOT / "data" / "raw" / "epoch_capabilities_index.csv")
    df["display_name"] = df["epoch_id_model_version"].map(
        lambda mid: _clean_epoch_display_name(epoch_display_names.get(str(mid), str(mid)))
    )
    df = _drop_redundant_thinking_variants(
        df, name_col="display_name", provider_col="organization"
    )
    df["label_base"] = df.apply(
        lambda r: (
            _format_provider_model(r.get("organization"), r.get("display_name"))
            + ("*" if bool(r.get("aligned_is_approx")) else "")
        ),
        axis=1,
    )
    drop_pattern = r"GPT-4 Turbo Preview \(Nov '23\)"
    df = df[~df["label_base"].str.contains(drop_pattern, regex=True, na=False)].copy()
    df["label"] = df["label_base"]
    df = df.sort_values(["_provider_order", "time_horizon_min"], ascending=[True, True]).copy()

    # Doc-source details are written to CSV for reference; we keep plot labels compact.

    y = np.arange(len(df))

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10.5, max(5.5, 0.32 * len(df))))

    true = df["time_horizon_min"].to_numpy(float)
    true_lo = df["time_horizon_min_ci_low"].to_numpy(float)
    true_hi = df["time_horizon_min_ci_high"].to_numpy(float)
    ax.errorbar(
        true,
        y,
        xerr=np.vstack([np.maximum(0.0, true - true_lo), np.maximum(0.0, true_hi - true)]),
        fmt="o",
        color="black",
        ecolor="black",
        elinewidth=1,
        capsize=2,
        label="METR (true)",
        zorder=3,
    )

    pred = df["pred_min_p50"].to_numpy(float)
    pred_lo = df["pred_min_p05"].to_numpy(float)
    pred_hi = df["pred_min_p95"].to_numpy(float)
    ax.errorbar(
        pred,
        y,
        xerr=np.vstack([np.maximum(0.0, pred - pred_lo), np.maximum(0.0, pred_hi - pred)]),
        fmt="o",
        color="#F58518",
        ecolor="#F58518",
        elinewidth=1,
        capsize=2,
        label="Release Predicted (p50 ± 90%)",
        zorder=2,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlabel("Time horizon (minutes, log scale)")
    ax.set_xscale("log")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(outpath, dpi=_FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _prepare_metr_plot_df(
    pred_path: Path,
    *,
    doc_sources_path: Path | None = None,
    min_doc_benchmarks: int | None = None,
    doc_benchmark_counts: pd.Series | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(pred_path)
    if df.empty:
        return df

    if min_doc_benchmarks is not None:
        model_counts = _metr_doc_benchmark_counts(doc_sources_path, doc_benchmark_counts)
        if not model_counts.empty:
            df = df.copy()
            df["epoch_id_model_version"] = df["epoch_id_model_version"].astype(str).str.strip()
            df["n_doc_benchmarks_total"] = (
                df["epoch_id_model_version"].map(model_counts).fillna(0).astype(int)
            )
            df = df[df["n_doc_benchmarks_total"] >= min_doc_benchmarks].copy()
        elif "n_doc_benchmarks_with_scores" in df.columns:
            df = df[df["n_doc_benchmarks_with_scores"] >= min_doc_benchmarks].copy()

    df["_provider_group"] = df["organization"].map(_provider_group)
    df["_provider_order"] = df["_provider_group"].map(lambda g: _PROVIDER_ORDER_MAP.get(g.lower(), 99))

    epoch_display_names = _load_epoch_model_display_names(_REPO_ROOT / "data" / "raw" / "epoch_capabilities_index.csv")
    df["display_name"] = df["epoch_id_model_version"].map(
        lambda mid: _clean_epoch_display_name(epoch_display_names.get(str(mid), str(mid)))
    )
    df = _drop_redundant_thinking_variants(
        df, name_col="display_name", provider_col="organization"
    )
    df["label_provider"] = df.apply(
        lambda r: (
            _format_provider_model(r.get("organization"), r.get("display_name"))
            + ("*" if bool(r.get("aligned_is_approx")) else "")
        ),
        axis=1,
    )
    df["label_model"] = df.apply(
        lambda r: (
            _format_model_only(r.get("organization"), r.get("display_name"))
            + ("*" if bool(r.get("aligned_is_approx")) else "")
        ),
        axis=1,
    )

    drop_pattern = r"GPT-4 Turbo Preview \(Nov '23\)"
    df = df[~df["label_provider"].str.contains(drop_pattern, regex=True, na=False)].copy()
    return df


def plot_metr_horizon_predictions_collapsed_by_provider(
    pred_path: Path,
    outpath: Path,
    *,
    title: str,
    doc_sources_path: Path | None = None,
    min_doc_benchmarks: int | None = None,
    doc_benchmark_counts: pd.Series | None = None,
) -> None:
    df = _prepare_metr_plot_df(
        pred_path,
        doc_sources_path=doc_sources_path,
        min_doc_benchmarks=min_doc_benchmarks,
        doc_benchmark_counts=doc_benchmark_counts,
    )
    if df.empty:
        return

    groups = [g for g in _PROVIDER_ORDER if g in set(df["_provider_group"])]
    if "Other" in set(df["_provider_group"]):
        groups.append("Other")
    if not groups:
        return
    panel_specs = _provider_panel_specs(groups)

    true = df["time_horizon_min"].to_numpy(float)
    true_lo = df["time_horizon_min_ci_low"].to_numpy(float)
    true_hi = df["time_horizon_min_ci_high"].to_numpy(float)
    pred = df["pred_min_p50"].to_numpy(float)
    pred_lo = df["pred_min_p05"].to_numpy(float)
    pred_hi = df["pred_min_p95"].to_numpy(float)
    x_min = np.nanmin(np.concatenate([true_lo, pred_lo, true, pred]))
    x_max = np.nanmax(np.concatenate([true_hi, pred_hi, true, pred]))

    ncols = 2
    nrows = int(math.ceil(len(panel_specs) / ncols))
    max_group_size = max(df[df["_provider_group"].isin(members)].shape[0] for _, members in panel_specs)
    row_height = max(2.8, 0.25 * max_group_size)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, row_height * nrows), sharex=True)
    axes = np.atleast_1d(axes).reshape(nrows, ncols)

    sns.set_theme(style="whitegrid")
    for idx, (panel_name, members) in enumerate(panel_specs):
        ax = axes[idx // ncols, idx % ncols]
        gdf = df[df["_provider_group"].isin(members)].sort_values(
            ["_provider_order", "time_horizon_min", "label_model"], ascending=[True, True, True]
        )
        if gdf.empty:
            ax.axis("off")
            continue
        sep_positions: list[int] = []
        if len(members) > 1:
            y_positions: list[int] = []
            y_labels: list[str] = []
            y_val = 0
            last_provider: str | None = None
            for provider, label in zip(gdf["_provider_group"].tolist(), gdf["label_model"].tolist()):
                if last_provider is not None and provider != last_provider:
                    sep_positions.append(y_val)
                    y_val += 1
                y_positions.append(y_val)
                y_labels.append(f"{provider}: {label}")
                y_val += 1
                last_provider = provider
            gdf = gdf.copy()
            gdf["_y"] = y_positions
            gdf["_panel_label"] = y_labels
            y = gdf["_y"].to_numpy(int)
        else:
            y = np.arange(len(gdf))
        true = gdf["time_horizon_min"].to_numpy(float)
        true_lo = gdf["time_horizon_min_ci_low"].to_numpy(float)
        true_hi = gdf["time_horizon_min_ci_high"].to_numpy(float)
        pred = gdf["pred_min_p50"].to_numpy(float)
        pred_lo = gdf["pred_min_p05"].to_numpy(float)
        pred_hi = gdf["pred_min_p95"].to_numpy(float)
        sizes = 30 + 20 * np.log1p(gdf["n_doc_benchmarks_with_scores"].to_numpy(float))

        ax.scatter(true, y, color="black", zorder=3)
        has_true_ci = np.isfinite(true_lo) & np.isfinite(true_hi) & (true_hi >= true_lo)
        if has_true_ci.any():
            ax.errorbar(
                true[has_true_ci],
                y[has_true_ci],
                xerr=np.vstack(
                    [
                        np.maximum(0.0, true[has_true_ci] - true_lo[has_true_ci]),
                        np.maximum(0.0, true_hi[has_true_ci] - true[has_true_ci]),
                    ]
                ),
                fmt="none",
                ecolor="black",
                elinewidth=1,
                capsize=2,
                zorder=3,
            )

        for yi, lo, hi in zip(y, pred_lo, pred_hi):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.hlines(yi, lo, hi, color="#F58518", linewidth=1)
        ax.scatter(pred, y, color="#F58518", s=sizes, zorder=2)

        ax.set_yticks(y)
        if "_panel_label" in gdf.columns:
            ax.set_yticklabels(gdf["_panel_label"])
        else:
            ax.set_yticklabels(gdf["label_model"])
        ax.tick_params(axis="y", labelsize=12)
        ax.set_title(panel_name, fontsize=15)
        ax.set_xlim(x_min, x_max)
        ax.set_xscale("log")
        ax.invert_yaxis()
        if sep_positions:
            for sep_y in sep_positions:
                ax.axhline(sep_y, color="#BBBBBB", linewidth=1.0, alpha=0.7, zorder=1)

    legend_handles = [
        Line2D([0], [0], marker="o", color="black", linestyle="none", label="METR (true)"),
        Line2D([0], [0], marker="o", color="#F58518", linestyle="none", label="Release Predicted"),
    ]
    legend_slots = [
        axes[idx // ncols, idx % ncols] for idx in range(len(panel_specs), nrows * ncols)
    ]
    if legend_slots:
        legend_ax = legend_slots[0]
        legend_ax.axis("off")
        legend_ax.legend(
            handles=legend_handles,
            loc="center",
            bbox_to_anchor=(0.5, 0.58),
            frameon=True,
            fontsize=13,
            handlelength=1.2,
            borderpad=1.0,
        )
        for extra_ax in legend_slots[1:]:
            extra_ax.axis("off")
    else:
        fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=2, frameon=True, fontsize=12)

    fig.suptitle(title, y=0.995, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(outpath, dpi=_FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_metr_horizon_residuals(
    pred_path: Path,
    outpath: Path,
    *,
    title: str,
    doc_sources_path: Path | None = None,
    min_doc_benchmarks: int | None = None,
    doc_benchmark_counts: pd.Series | None = None,
) -> None:
    df = _prepare_metr_plot_df(
        pred_path,
        doc_sources_path=doc_sources_path,
        min_doc_benchmarks=min_doc_benchmarks,
        doc_benchmark_counts=doc_benchmark_counts,
    )
    if df.empty:
        return

    df = df.sort_values(["_provider_order", "residual_log_p50", "label_provider"], ascending=[True, True, True])
    y = np.arange(len(df))
    x = df["residual_log_p50"].to_numpy(float)
    xerr = np.vstack(
        [
            np.maximum(0.0, x - df["residual_log_p05"].to_numpy(float)),
            np.maximum(0.0, df["residual_log_p95"].to_numpy(float) - x),
        ]
    )

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, max(6.0, 0.28 * len(df))))
    ax.barh(y, x, color="#4C78A8")
    ax.errorbar(x, y, xerr=xerr, fmt="none", ecolor="black", elinewidth=1, capsize=2)
    ax.axvline(0.0, color="black", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label_provider"])
    ax.set_xlabel("Log residual (release-predicted − true)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=_FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_eci_latent_interpretability(latent_dir: Path, outdir: Path) -> None:
    eff_path = latent_dir / "latent_effective_benchmark_weights.csv"
    if eff_path.exists():
        eff = pd.read_csv(eff_path)
        if not eff.empty:
            top_n = 15
            pos = eff[eff["direction"] == "pos"].nlargest(top_n, "effective_weight")
            neg = eff[eff["direction"] == "neg"].nsmallest(top_n, "effective_weight")

            fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.35 * max(len(pos), len(neg)) + 3))
            axes[0].barh(pos["benchmark_join_key"], pos["effective_weight"], color="#4C78A8")
            axes[0].invert_yaxis()
            axes[0].set_title("Latent: top positive effective weights")
            axes[0].set_xlabel("Effective weight")

            axes[1].barh(neg["benchmark_join_key"], neg["effective_weight"], color="#E45756")
            axes[1].invert_yaxis()
            axes[1].set_title("Latent: top negative effective weights")
            axes[1].set_xlabel("Effective weight")

            fig.tight_layout()
            fig.savefig(outdir / "eci_latent_effective_weights.png", dpi=_FIG_DPI, bbox_inches="tight")
            plt.close(fig)

    factors_path = latent_dir / "latent_factor_weights.csv"
    if factors_path.exists():
        factors = pd.read_csv(factors_path)
        if not factors.empty:
            factors = factors.sort_values("abs_coef", ascending=True)
            fig, ax = plt.subplots(figsize=(8, 0.4 * len(factors) + 2.5))
            ax.barh(factors["factor"], factors["coef"], color="#72B7B2")
            ax.set_xlabel("Coefficient")
            ax.set_title("Latent factor coefficients (ridge on ECI)")
            fig.tight_layout()
            fig.savefig(outdir / "eci_latent_factor_coefficients.png", dpi=_FIG_DPI, bbox_inches="tight")
            plt.close(fig)

    top_path = latent_dir / "latent_factor_top_benchmarks.csv"
    if top_path.exists():
        top = pd.read_csv(top_path)
        if not top.empty:
            top_k = 8
            top = top[top["rank"] <= top_k].copy()
            pivot = top.pivot_table(
                index="benchmark_join_key",
                columns="factor",
                values="loading",
                aggfunc="max",
            )
            pivot = pivot.fillna(0.0)
            if not pivot.empty:
                pivot["max_abs"] = pivot.abs().max(axis=1)
                pivot = pivot.sort_values("max_abs", ascending=False).drop(columns=["max_abs"]).head(30)
                fig_h = 0.35 * len(pivot) + 2.0
                fig_w = max(8.0, 0.6 * pivot.shape[1] + 3.0)
                fig, ax = plt.subplots(figsize=(fig_w, fig_h))
                sns.heatmap(pivot, center=0.0, cmap="coolwarm", ax=ax, cbar_kws={"label": "Loading"})
                ax.set_title("Latent factor loadings (top benchmarks)")
                fig.tight_layout()
                fig.savefig(outdir / "eci_latent_factor_loadings_heatmap.png", dpi=_FIG_DPI, bbox_inches="tight")
                plt.close(fig)


def _dedup_doc_models(doc_models: pd.DataFrame) -> pd.DataFrame:
    dedup = doc_models.copy()
    dedup["_provider_model_sort"] = dedup["provider_model"].astype(int)
    dedup = (
        dedup.sort_values(["source_id", "model_reported", "_provider_model_sort"], ascending=[True, True, False])
        .drop_duplicates(subset=["source_id", "model_reported"], keep="first")
        .drop(columns=["_provider_model_sort"])
    )
    return dedup


def _load_metr_alignment_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if not {"epoch_id_model_version", "epoch_id_model_version_aligned"}.issubset(df.columns):
        return {}
    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        src = row.get("epoch_id_model_version")
        dst = row.get("epoch_id_model_version_aligned")
        if isinstance(src, str) and src.strip() and isinstance(dst, str) and dst.strip():
            mapping[src.strip()] = dst.strip()
    return mapping


def write_metr_plot_doc_sources(
    *,
    pred_path: Path,
    outpath: Path,
    include_competitors: bool,
    match_policy: str,
    benchmark_records_path: Path,
    doc_models_path: Path,
    epoch_matches_path: Path,
    alignment_map_path: Path,
    epoch_display_names: dict[str, str],
) -> None:
    preds = pd.read_csv(pred_path)
    if preds.empty:
        return
    target_ids = set(preds["epoch_id_model_version"].dropna().astype(str).str.strip())
    if not target_ids:
        return

    align_map = _load_metr_alignment_map(alignment_map_path)

    benchmark_records = pd.read_csv(benchmark_records_path)
    benchmark_records = benchmark_records[benchmark_records["source_kind"] == "announcement"].copy()
    benchmark_records["value"] = pd.to_numeric(benchmark_records.get("value"), errors="coerce")
    benchmark_records = benchmark_records[benchmark_records["value"].notna()].copy()

    doc_models = pd.read_csv(doc_models_path)
    doc_models = _dedup_doc_models(doc_models)
    joined = benchmark_records.merge(
        doc_models[["source_id", "model_reported", "doc_date", "model_global", "provider_model"]],
        on=["source_id", "model_reported"],
        how="inner",
        validate="many_to_one",
    )
    if not include_competitors:
        joined = joined[joined["provider_model"] == True].copy()  # noqa: E712

    epoch_matches = pd.read_csv(epoch_matches_path)
    if not include_competitors:
        epoch_matches = epoch_matches[epoch_matches["provider_model"] == True].copy()  # noqa: E712

    if match_policy == "timewindow_or_full":
        epoch_matches["epoch_id_model_version_selected"] = epoch_matches["epoch_id_model_version_timewindow"]
        missing = epoch_matches["epoch_id_model_version_selected"].isna()
        epoch_matches.loc[missing, "epoch_id_model_version_selected"] = epoch_matches.loc[
            missing, "epoch_id_model_version_full"
        ]
    elif match_policy == "full":
        epoch_matches["epoch_id_model_version_selected"] = epoch_matches["epoch_id_model_version_full"]
    elif match_policy == "timewindow":
        epoch_matches["epoch_id_model_version_selected"] = epoch_matches["epoch_id_model_version_timewindow"]
    else:
        raise ValueError(f"Unknown match_policy={match_policy!r}")

    epoch_matches["epoch_id_model_version_selected"] = epoch_matches[
        "epoch_id_model_version_selected"
    ].map(normalize_epoch_model_version)

    joined = joined.merge(
        epoch_matches[["source_id", "model_global", "provider_model", "epoch_id_model_version_selected"]],
        on=["source_id", "model_global", "provider_model"],
        how="left",
        validate="many_to_one",
    )
    joined = joined.dropna(subset=["epoch_id_model_version_selected"]).copy()
    joined["epoch_id_model_version_selected"] = joined["epoch_id_model_version_selected"].astype(str).str.strip()
    joined["epoch_id_model_version"] = joined["epoch_id_model_version_selected"].map(lambda m: align_map.get(m, m))
    joined = joined[joined["epoch_id_model_version"].isin(target_ids)].copy()

    preds = preds.copy()
    preds["plot_label"] = preds.apply(
        lambda r: (
            _format_provider_model(
                r.get("organization"),
                _clean_epoch_display_name(epoch_display_names.get(str(r.get("epoch_id_model_version")), str(r.get("epoch_id_model_version")))),
            )
            + ("*" if bool(r.get("aligned_is_approx")) else "")
        ),
        axis=1,
    )
    joined = joined.merge(
        preds[["epoch_id_model_version", "plot_label"]],
        on="epoch_id_model_version",
        how="left",
        validate="many_to_one",
    )

    joined["doc_kind"] = joined.apply(
        lambda r: _doc_kind(r["source_id"], doc_date=str(r["doc_date"]) if pd.notna(r["doc_date"]) else None),
        axis=1,
    )
    joined["doc_label"] = joined.apply(
        lambda r: f"{_format_provider_model(r['provider'], r['model_global'])}, {r['doc_kind']}".strip(", "),
        axis=1,
    )
    joined["report_role"] = np.where(joined["provider_model"] == True, "self", "other")  # noqa: E712

    out = (
        joined.groupby(
            ["epoch_id_model_version", "plot_label", "report_role", "source_id", "doc_label", "doc_kind", "doc_date"],
            as_index=False,
        )
        .agg(
            n_rows=("benchmark_canonical", "size"),
            n_unique_benchmarks=("benchmark_canonical", "nunique"),
        )
        .sort_values(["plot_label", "report_role", "n_unique_benchmarks"], ascending=[True, True, False])
    )
    out.to_csv(outpath, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate plots comparing provider documents to external evals.")
    parser.add_argument(
        "--eci-doc-preds",
        default="data/processed/analysis_results/eci_prediction_uncertainty/doc_eci_predictions_uncertainty.csv",
        help="ECI prediction uncertainty CSV (doc-level).",
    )
    parser.add_argument(
        "--metr-self-only",
        default="data/processed/analysis_results/metr_horizon_uncertainty/self_only/pred_uncertainty_lognormal.csv",
        help="METR horizon uncertainty predictions (self_only).",
    )
    parser.add_argument(
        "--metr-self-plus-other",
        default="data/processed/analysis_results/metr_horizon_uncertainty/self_plus_other/pred_uncertainty_lognormal.csv",
        help="METR horizon uncertainty predictions (self_plus_other).",
    )
    parser.add_argument(
        "--metr-self-only-timewindow",
        default="data/processed/analysis_results/metr_horizon_uncertainty_timewindow/self_only/pred_uncertainty_lognormal.csv",
        help="METR horizon uncertainty predictions (self_only, timewindow_or_full).",
    )
    parser.add_argument(
        "--metr-self-plus-other-timewindow",
        default="data/processed/analysis_results/metr_horizon_uncertainty_timewindow/self_plus_other/pred_uncertainty_lognormal.csv",
        help="METR horizon uncertainty predictions (self_plus_other, timewindow_or_full).",
    )
    parser.add_argument(
        "--outdir",
        default="data/processed/analysis_results/figures",
        help="Output directory for figures.",
    )
    parser.add_argument(
        "--benchmark-records",
        default="data/processed/benchmark_records.csv",
        help="Benchmark records CSV used to derive doc sources.",
    )
    parser.add_argument(
        "--doc-models",
        default="data/processed/analysis/doc_models.csv",
        help="Doc-model index CSV (maps model_reported -> model_global and provider_model).",
    )
    parser.add_argument(
        "--epoch-matches",
        default="data/processed/analysis/doc_model_global_epoch_matches.csv",
        help="Doc-model -> Epoch model-version matching CSV.",
    )
    parser.add_argument(
        "--metr-snaps-self-only",
        default="data/processed/analysis_results/metr_horizon_uncertainty/self_only/model_id_snaps.csv",
        help="Alignment map produced by METR horizon uncertainty (self_only).",
    )
    parser.add_argument(
        "--metr-snaps-self-plus-other",
        default="data/processed/analysis_results/metr_horizon_uncertainty/self_plus_other/model_id_snaps.csv",
        help="Alignment map produced by METR horizon uncertainty (self_plus_other).",
    )
    parser.add_argument(
        "--metr-snaps-self-only-timewindow",
        default="data/processed/analysis_results/metr_horizon_uncertainty_timewindow/self_only/model_id_snaps.csv",
        help="Alignment map produced by METR horizon uncertainty (self_only, timewindow_or_full).",
    )
    parser.add_argument(
        "--metr-snaps-self-plus-other-timewindow",
        default="data/processed/analysis_results/metr_horizon_uncertainty_timewindow/self_plus_other/model_id_snaps.csv",
        help="Alignment map produced by METR horizon uncertainty (self_plus_other, timewindow_or_full).",
    )
    parser.add_argument(
        "--eci-doc-preds-median-eval",
        default="data/processed/analysis_results/eci_prediction_uncertainty_median_eval/doc_eci_predictions_uncertainty.csv",
        help="ECI prediction uncertainty CSV (doc-level, median per-eval aggregation).",
    )
    parser.add_argument(
        "--eci-doc-preds-median-eval-timewindow",
        default="data/processed/analysis_results/eci_prediction_uncertainty_median_eval_timewindow/doc_eci_predictions_uncertainty.csv",
        help="ECI prediction uncertainty CSV (doc-level, median per-eval aggregation, timewindow_or_full match).",
    )
    parser.add_argument(
        "--eci-doc-preds-missingness",
        default="data/processed/analysis_results/eci_prediction_uncertainty_missingness/doc_eci_predictions_uncertainty.csv",
        help="ECI prediction uncertainty CSV (doc-level, missingness indicators).",
    )
    parser.add_argument(
        "--eci-doc-preds-median-eval-missingness",
        default="data/processed/analysis_results/eci_prediction_uncertainty_median_eval_missingness/doc_eci_predictions_uncertainty.csv",
        help="ECI prediction uncertainty CSV (doc-level, median per-eval aggregation + missingness).",
    )
    parser.add_argument(
        "--eci-doc-preds-latent",
        default="data/processed/analysis_results/eci_prediction_uncertainty_latent/doc_eci_predictions_uncertainty.csv",
        help="ECI prediction uncertainty CSV (doc-level, latent-factor features).",
    )
    parser.add_argument(
        "--eci-latent-dir",
        default="data/processed/analysis_results/eci_prediction_uncertainty_latent",
        help="Directory with latent-factor interpretability artifacts.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    doc_benchmark_counts = _doc_total_benchmark_counts(Path(args.benchmark_records))

    for old in [
        "benchmark_system_vs_non_logodds.png",
        "doc_type_benchmark_counts.png",
        "doc_type_eci_fraction.png",
        "overlap_jaccard_by_pair_type_90d.png",
        "system_card_benchmark_counts.png",
    ]:
        path = outdir / old
        if path.exists():
            path.unlink()

    eci_path = Path(args.eci_doc_preds)
    if eci_path.exists():
        plot_eci_predictions_vs_true(eci_path, outdir / "eci_predictions_vs_true.png", provider_only=True)
        plot_eci_residuals(eci_path, outdir / "eci_residuals_by_doc.png", provider_only=True)
        plot_eci_predictions_vs_true_by_provider(
            eci_path, outdir / "eci_predictions_vs_true_by_provider.png", provider_only=True
        )
        plot_eci_predictions_vs_true_collapsed(
            eci_path, outdir / "eci_predictions_vs_true_collapsed.png", provider_only=True
        )
        plot_eci_predictions_vs_true_collapsed_by_provider(
            eci_path, outdir / "eci_predictions_vs_true_collapsed_by_provider.png", provider_only=True
        )
        plot_eci_predictions_vs_true(
            eci_path,
            outdir / "eci_predictions_vs_true_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_residuals(
            eci_path,
            outdir / "eci_residuals_by_doc_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_by_provider(
            eci_path,
            outdir / "eci_predictions_vs_true_by_provider_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_collapsed(
            eci_path,
            outdir / "eci_predictions_vs_true_collapsed_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_collapsed_by_provider(
            eci_path,
            outdir / "eci_predictions_vs_true_collapsed_by_provider_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )

    eci_median_path = Path(args.eci_doc_preds_median_eval)
    if eci_median_path.exists():
        plot_eci_predictions_vs_true_collapsed_by_provider(
            eci_median_path,
            outdir / "eci_predictions_vs_true_collapsed_by_provider_median_eval.png",
            provider_only=True,
        )
        plot_eci_predictions_vs_true_collapsed_by_provider(
            eci_median_path,
            outdir / "eci_predictions_vs_true_collapsed_by_provider_median_eval_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )

    eci_median_timewindow_path = Path(args.eci_doc_preds_median_eval_timewindow)
    if eci_median_timewindow_path.exists():
        plot_eci_predictions_vs_true_collapsed_by_provider(
            eci_median_timewindow_path,
            outdir / "eci_predictions_vs_true_collapsed_by_provider_median_eval_timewindow.png",
            provider_only=True,
        )
        plot_eci_predictions_vs_true_collapsed_by_provider(
            eci_median_timewindow_path,
            outdir / "eci_predictions_vs_true_collapsed_by_provider_median_eval_timewindow_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )

    eci_latent_path = Path(args.eci_doc_preds_latent)
    if eci_latent_path.exists():
        plot_eci_predictions_vs_true(
            eci_latent_path, outdir / "eci_predictions_vs_true_latent.png", provider_only=True
        )
        plot_eci_predictions_vs_true_by_provider(
            eci_latent_path, outdir / "eci_predictions_vs_true_by_provider_latent.png", provider_only=True
        )
        plot_eci_predictions_vs_true_collapsed(
            eci_latent_path, outdir / "eci_predictions_vs_true_collapsed_latent.png", provider_only=True
        )
        plot_eci_predictions_vs_true_collapsed_by_provider(
            eci_latent_path,
            outdir / "eci_predictions_vs_true_collapsed_by_provider_latent.png",
            provider_only=True,
        )
        plot_eci_predictions_vs_true(
            eci_latent_path,
            outdir / "eci_predictions_vs_true_latent_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_by_provider(
            eci_latent_path,
            outdir / "eci_predictions_vs_true_by_provider_latent_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_collapsed(
            eci_latent_path,
            outdir / "eci_predictions_vs_true_collapsed_latent_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_collapsed_by_provider(
            eci_latent_path,
            outdir / "eci_predictions_vs_true_collapsed_by_provider_latent_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        latent_dir = Path(args.eci_latent_dir)
        if latent_dir.exists():
            plot_eci_latent_interpretability(latent_dir, outdir)

    eci_missing_path = Path(args.eci_doc_preds_missingness)
    if eci_missing_path.exists():
        plot_eci_predictions_vs_true(
            eci_missing_path,
            outdir / "eci_predictions_vs_true_missingness_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_residuals(
            eci_missing_path,
            outdir / "eci_residuals_by_doc_missingness_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_by_provider(
            eci_missing_path,
            outdir / "eci_predictions_vs_true_by_provider_missingness_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_collapsed(
            eci_missing_path,
            outdir / "eci_predictions_vs_true_collapsed_missingness_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_collapsed_by_provider(
            eci_missing_path,
            outdir / "eci_predictions_vs_true_collapsed_by_provider_missingness_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )

    eci_median_missing_path = Path(args.eci_doc_preds_median_eval_missingness)
    if eci_median_missing_path.exists():
        plot_eci_predictions_vs_true(
            eci_median_missing_path,
            outdir / "eci_predictions_vs_true_median_eval_missingness_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_residuals(
            eci_median_missing_path,
            outdir / "eci_residuals_by_doc_median_eval_missingness_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_by_provider(
            eci_median_missing_path,
            outdir / "eci_predictions_vs_true_by_provider_median_eval_missingness_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_collapsed(
            eci_median_missing_path,
            outdir / "eci_predictions_vs_true_collapsed_median_eval_missingness_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_eci_predictions_vs_true_collapsed_by_provider(
            eci_median_missing_path,
            outdir / "eci_predictions_vs_true_collapsed_by_provider_median_eval_missingness_min5.png",
            provider_only=True,
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_benchmark_counts=doc_benchmark_counts,
        )

    epoch_display_names = _load_epoch_model_display_names(_REPO_ROOT / "data" / "raw" / "epoch_capabilities_index.csv")

    metr_self_path = Path(args.metr_self_only)
    if metr_self_path.exists():
        doc_sources_self = outdir / "metr_horizon_doc_sources_self_only.csv"
        write_metr_plot_doc_sources(
            pred_path=metr_self_path,
            outpath=doc_sources_self,
            include_competitors=False,
            match_policy="timewindow_or_full",
            benchmark_records_path=Path(args.benchmark_records),
            doc_models_path=Path(args.doc_models),
            epoch_matches_path=Path(args.epoch_matches),
            alignment_map_path=Path(args.metr_snaps_self_only),
            epoch_display_names=epoch_display_names,
        )
        plot_metr_horizon_predictions(
            metr_self_path,
            outdir / "metr_horizon_predictions_self_only.png",
            title="METR horizon vs release-predicted horizon (self-only)",
            doc_sources_path=doc_sources_self,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_metr_horizon_predictions(
            metr_self_path,
            outdir / "metr_horizon_predictions_self_only_min5.png",
            title="METR horizon vs release-predicted horizon (self-only)",
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_sources_path=doc_sources_self,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_metr_horizon_predictions_collapsed_by_provider(
            metr_self_path,
            outdir / "metr_horizon_predictions_vs_true_collapsed_by_provider_min5.png",
            title="METR horizon vs release-predicted horizon (self-only)",
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_sources_path=doc_sources_self,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_metr_horizon_residuals(
            metr_self_path,
            outdir / "metr_horizon_residuals_by_model_min5.png",
            title="METR residuals from document-reported benchmark scores",
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_sources_path=doc_sources_self,
            doc_benchmark_counts=doc_benchmark_counts,
        )

    metr_other_path = Path(args.metr_self_plus_other)
    if metr_other_path.exists():
        doc_sources_other = outdir / "metr_horizon_doc_sources_self_plus_other.csv"
        write_metr_plot_doc_sources(
            pred_path=metr_other_path,
            outpath=doc_sources_other,
            include_competitors=True,
            match_policy="timewindow_or_full",
            benchmark_records_path=Path(args.benchmark_records),
            doc_models_path=Path(args.doc_models),
            epoch_matches_path=Path(args.epoch_matches),
            alignment_map_path=Path(args.metr_snaps_self_plus_other),
            epoch_display_names=epoch_display_names,
        )
        plot_metr_horizon_predictions(
            metr_other_path,
            outdir / "metr_horizon_predictions_self_plus_other.png",
            title="METR horizon vs release-predicted horizon (self+other)",
            doc_sources_path=doc_sources_other,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_metr_horizon_predictions(
            metr_other_path,
            outdir / "metr_horizon_predictions_self_plus_other_min5.png",
            title="METR horizon vs release-predicted horizon (self+other)",
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_sources_path=doc_sources_other,
            doc_benchmark_counts=doc_benchmark_counts,
        )

    metr_self_timewindow_path = Path(args.metr_self_only_timewindow)
    if metr_self_timewindow_path.exists():
        doc_sources_self = outdir / "metr_horizon_doc_sources_self_only_timewindow.csv"
        write_metr_plot_doc_sources(
            pred_path=metr_self_timewindow_path,
            outpath=doc_sources_self,
            include_competitors=False,
            match_policy="timewindow_or_full",
            benchmark_records_path=Path(args.benchmark_records),
            doc_models_path=Path(args.doc_models),
            epoch_matches_path=Path(args.epoch_matches),
            alignment_map_path=Path(args.metr_snaps_self_only_timewindow),
            epoch_display_names=epoch_display_names,
        )
        plot_metr_horizon_predictions(
            metr_self_timewindow_path,
            outdir / "metr_horizon_predictions_self_only_timewindow.png",
            title="METR horizon vs release-predicted horizon (self-only, timewindow)",
            doc_sources_path=doc_sources_self,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_metr_horizon_predictions(
            metr_self_timewindow_path,
            outdir / "metr_horizon_predictions_self_only_timewindow_min5.png",
            title="METR horizon vs release-predicted horizon (self-only, timewindow)",
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_sources_path=doc_sources_self,
            doc_benchmark_counts=doc_benchmark_counts,
        )

    metr_other_timewindow_path = Path(args.metr_self_plus_other_timewindow)
    if metr_other_timewindow_path.exists():
        doc_sources_other = outdir / "metr_horizon_doc_sources_self_plus_other_timewindow.csv"
        write_metr_plot_doc_sources(
            pred_path=metr_other_timewindow_path,
            outpath=doc_sources_other,
            include_competitors=True,
            match_policy="timewindow_or_full",
            benchmark_records_path=Path(args.benchmark_records),
            doc_models_path=Path(args.doc_models),
            epoch_matches_path=Path(args.epoch_matches),
            alignment_map_path=Path(args.metr_snaps_self_plus_other_timewindow),
            epoch_display_names=epoch_display_names,
        )
        plot_metr_horizon_predictions(
            metr_other_timewindow_path,
            outdir / "metr_horizon_predictions_self_plus_other_timewindow.png",
            title="METR horizon vs release-predicted horizon (self+other, timewindow)",
            doc_sources_path=doc_sources_other,
            doc_benchmark_counts=doc_benchmark_counts,
        )
        plot_metr_horizon_predictions(
            metr_other_timewindow_path,
            outdir / "metr_horizon_predictions_self_plus_other_timewindow_min5.png",
            title="METR horizon vs release-predicted horizon (self+other, timewindow)",
            min_doc_benchmarks=_MIN_DOC_BENCHMARKS_VARIANT,
            doc_sources_path=doc_sources_other,
            doc_benchmark_counts=doc_benchmark_counts,
        )

    manifests = []
    for pattern in ("*.png", "*.csv"):
        manifests.extend([p.name for p in outdir.glob(pattern)])
    manifests = sorted(set(manifests))
    (outdir / "plot_manifest.txt").write_text("\n".join(manifests) + ("\n" if manifests else ""))


if __name__ == "__main__":
    main()
