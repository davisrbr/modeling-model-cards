#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.lib.normalization import normalize_benchmark_key


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:  # noqa: BLE001
        pass
    return str(value).strip()


def _normalize_score(value: Any, unit: Optional[str]) -> Optional[float]:
    try:
        val = float(value)
    except Exception:  # noqa: BLE001
        return None
    if unit is not None and str(unit).strip() == "%":
        return val / 100.0
    return val

def _norm_key(value: Any) -> str:
    s = _clean_str(value).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_paren_suffix(value: Any) -> str:
    s = _clean_str(value)
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
    return s


def _strip_bracket_citations(value: Any) -> str:
    s = _clean_str(value)
    if not s:
        return ""
    # Remove bracketed numeric citations like "[11]" or "[12, 13]".
    return re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", "", s).strip()


def _clean_model_label_for_matching(value: Any) -> str:
    s = _strip_bracket_citations(value)
    # Some PDFs append footnote markers like "i", "ii" immediately before bracket citations; after citation removal
    # we can be left with a trailing run of "i" characters.
    s = re.sub(r"(?:\s|^)(i{1,4})$", "", s).strip()
    return re.sub(r"\s+", " ", s).strip()


def _model_label_invalid_reason(value: Any) -> Optional[str]:
    s = _clean_model_label_for_matching(value)
    if not s:
        return "empty"

    # Normalize common spacing artifacts around hyphens before token-based heuristics.
    s = re.sub(r"\s+-", "-", s)
    s = re.sub(r"-\s+", "-", s)

    # Placeholder column labels from misparsed tables (e.g., "col_1").
    if re.fullmatch(r"col[_\s-]*\d+", s, flags=re.IGNORECASE):
        return "table_placeholder_col"

    # Raw numeric strings are almost always mis-extracted cells, not models (e.g., "50.5", "0.17%").
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?%?", s):
        return "numeric_only"

    # Common caption/header stopwords that sometimes get interpreted as model names.
    tokens = s.split()
    if len(tokens) == 1:
        token = re.sub(r"[^a-z0-9]+", "", tokens[0].lower())
        caption_stopwords = {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "been",
            "being",
            "bold",
            "compared",
            "figure",
            "for",
            "from",
            "in",
            "is",
            "italic",
            "model",
            "models",
            "of",
            "on",
            "score",
            "scores",
            "section",
            "table",
            "their",
            "the",
            "to",
            "with",
            "without",
        }
        if token in caption_stopwords:
            return "caption_stopword"

    # Strategy/description labels that are not model names (common in safety/attack tables).
    if re.search(
        r"\b(direct optimization|public handcrafted|gain over|human language learner|strong human baseline|is compared with)\b",
        s,
        flags=re.IGNORECASE,
    ):
        return "non_model_label"

    # Strong prose markers (we do not expect commas or sentence breaks in model names).
    if "," in s or ";" in s or ":" in s:
        return "prose_punctuation"
    if re.search(r"\.\s", s):
        return "prose_sentence_break"

    if len(s) > 140:
        return "too_long"
    if len(tokens) > 10:
        return "too_many_tokens"

    # Merged multi-model headers often contain multiple model families in one whitespace-separated string.
    if len(tokens) >= 2:
        family_patterns = [
            r"\bGemini",
            r"\bQwen",
            r"\bGPT",
            r"\bClaude",
            r"\bLlama",
            r"\bGemma",
            r"\bDeepSeek",
            r"\bPaLM",
            r"\bChinchilla",
            r"\bMistral",
            r"\bMixtral",
            r"\bGrok",
        ]
        present = sum(bool(re.search(p, s, flags=re.IGNORECASE)) for p in family_patterns)
        if present >= 2:
            return "merged_multi_model_header"

    # Some Camelot headers concatenate multiple Qwen variants (e.g., "Qwen3-0.6B Qwen3-1.7B").
    if len(re.findall(r"\bQwen\d(?:\.\d)?-", s, flags=re.IGNORECASE)) >= 2:
        return "merged_multi_model_header"

    # Lowercase-leading prose fragments (allow common lowercase model prefixes).
    if s[0].islower() and not re.match(
        r"^(o\d|gpt|claude|gemini|qwen|deepseek|llama|mistral|mixtral|phi|gemma|falcon|palm)\b",
        s,
        flags=re.IGNORECASE,
    ):
        if len(tokens) >= 3:
            return "prose_lowercase_start"

    # Common prose words (only apply when the string is long enough to be suspicious).
    if len(tokens) >= 6 and re.search(r"\b(designed|below|we|show|rates?|figure|table)\b", s, flags=re.IGNORECASE):
        return "prose_tokens"

    return None


def _model_global_from_reported(model_reported: Any, overrides: Dict[str, Dict[str, str]]) -> str:
    s = _clean_model_label_for_matching(model_reported)
    if not s:
        return ""

    ov = overrides.get(_norm_key(s), {})
    override_global = _clean_str(ov.get("model_global"))
    if override_global:
        return override_global

    s = re.sub(r"\s+", " ", s).strip()

    # Normalize common spacing artifacts around hyphens.
    s = re.sub(r"\s+-", "-", s)
    s = re.sub(r"-\s+", "-", s)

    # If Camelot truncates a parenthetical suffix (e.g., "... (non-"), drop the trailing fragment.
    if "(" in s and ")" not in s:
        s = s.split("(", 1)[0].strip()

    # Strip common non-name prefixes used in tables.
    s = re.sub(r"^Metric\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^Ranger\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(
        r"^(?:Current|New)\s+(?=(?:GPT|Claude|Gemini|Qwen|DeepSeek|Llama|Mistral|Mixtral|o\d)\b)",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"^(?:Non[- ]contaminated|Contamination)\s+(?=(?:GPT|Claude|Gemini|Qwen|DeepSeek|Llama|Mistral|Mixtral|o\d)\b)",
        "",
        s,
        flags=re.IGNORECASE,
    )

    # Remove parenthetical evaluation/config annotations.
    s = re.sub(r"\(\s*(?:\d+-shot|0-shot)\s*\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\(\s*(?:thinking|non[- ]thinking|new)\s*\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\(\s*(?:pre|post)[- ]mitigation\s*\)", "", s, flags=re.IGNORECASE)
    s = re.sub(
        r"\(\s*(?:no vision|contaminated(?: only)?|non[- ]contaminated)\s*\)",
        "",
        s,
        flags=re.IGNORECASE,
    )

    # Remove trailing evaluation/config suffixes.
    s = re.sub(r"\s+maj@\d+\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+\d+-shot\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+0-shot\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+evaluated\s+few[- ]shot\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+normalized(?: by [A-Za-z0-9 ._+-]+)?\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+accuracy\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+pre[- ]trained(?: only)?\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+pre[- ]to post[- ]trained\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+non[- ]contam(?:inated)?\.?\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+contam(?:inated)?\.?\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"(?:-|\s)(?:deployed|early)\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"(?:-|\s)(?:text|audio)\s*$", "", s, flags=re.IGNORECASE)

    # Final cleanup.
    s = re.sub(r"\s+", " ", s).strip()
    return _canonicalize_model_global(s)


def _canonicalize_model_global(label: str) -> str:
    if not label:
        return label
    out = label
    out = re.sub(r"\bDeepSeek\s+V(?=\d)", "DeepSeek-V", out, flags=re.IGNORECASE)
    return out


_MODEL_GLOBAL_CANONICALIZE_PROVIDER_SOURCES = {
    # DeepMind model cards include columns like "Key Results for ..." and "… (in comparison to …)" which are not model names.
    # For these sources, prefer the canonical model name from `sources/announcements.yml` when the row is for a provider model.
    "deepmind_gemini_2_0_flash_lite_model_card",
    "deepmind_gemini_2_0_flash_model_card",
    "deepmind_gemini_2_5_pro_model_card",
    # Some Anthropic system cards include multi-column headers like "Claude family models Claude Opus 4.5" which
    # are not stable join keys; prefer the canonical model name for provider-model rows.
    "anthropic_claude_opus_4_5_system_card",
    "anthropic_claude_haiku_4_5_system_card",
    "anthropic_claude_sonnet_4_5_system_card",
}


def _model_global_from_record(
    *,
    source_id: str,
    model_reported: Any,
    model_canonical: Any,
    provider_model: bool,
    overrides: Dict[str, Dict[str, str]],
) -> str:
    base = _model_global_from_reported(model_reported, overrides)

    if not provider_model:
        return _canonicalize_model_global(base)

    canonical = _clean_model_label_for_matching(model_canonical)
    if not canonical:
        return base

    if source_id in _MODEL_GLOBAL_CANONICALIZE_PROVIDER_SOURCES:
        return _canonicalize_model_global(canonical)

    reported = _clean_model_label_for_matching(model_reported).lower()
    if reported.startswith("key results"):
        return _canonicalize_model_global(canonical)
    if "in comparison to" in reported:
        return _canonicalize_model_global(canonical)

    return _canonicalize_model_global(base)


def _clean_optional_str(value: Any) -> Optional[str]:
    s = _clean_str(value)
    return s if s else None


def _measurement_key(row: pd.Series) -> Tuple[str, Optional[str], Optional[str]]:
    bench = _clean_str(row.get("benchmark_join_key")) or _clean_str(row.get("benchmark_canonical"))
    return (bench, _clean_optional_str(row.get("row_label")), _clean_optional_str(row.get("unit")))


def _meas_sort_key(item: Tuple[str, Optional[str], Optional[str]]) -> Tuple[str, str, str]:
    bench, row_label, unit = item
    return (str(bench), str(row_label or ""), str(unit or ""))


def _parse_date(value: Any) -> pd.Timestamp:
    s = _clean_str(value)
    if not s:
        return pd.NaT
    return pd.to_datetime(s, errors="coerce")


def _load_provider_models_by_source(path: Path) -> Dict[str, set]:
    raw = yaml.safe_load(path.read_text())
    out: Dict[str, set] = {}
    for item in raw.get("announcements", []) or []:
        source_id = _clean_str(item.get("id"))
        if not source_id:
            continue
        models = set()
        for m in item.get("models", []) or []:
            name = _clean_str(m.get("name"))
            if name:
                models.add(_norm_key(name))
        out[source_id] = models
    return out


def _load_crosswalk_overrides(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path).fillna("")
    out: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        key = _clean_str(row.get("model_reported"))
        if not key:
            continue
        out[_norm_key(key)] = {
            "model_global": _clean_str(row.get("model_global")),
            "epoch_model_base": _clean_str(row.get("epoch_model_base")),
            "epoch_id_model_version": _clean_str(row.get("epoch_id_model_version")),
            "metr_model_reported": _clean_str(row.get("metr_model_reported")),
            "notes": _clean_str(row.get("notes")),
        }
    return out


def _attach_benchmark_join_key(df: pd.DataFrame, join_mode: str) -> pd.DataFrame:
    df = df.copy()
    if join_mode == "canonical":
        df["benchmark_join_key"] = df["benchmark_canonical"]
    elif join_mode == "llm_dataset":
        if "benchmark_join_llm_dataset" not in df.columns:
            raise ValueError("Missing benchmark_join_llm_dataset column for join_mode=llm_dataset.")
        df["benchmark_join_key"] = df["benchmark_join_llm_dataset"]
    elif join_mode == "llm_eval":
        if "benchmark_join_llm_eval" not in df.columns:
            raise ValueError("Missing benchmark_join_llm_eval column for join_mode=llm_eval.")
        df["benchmark_join_key"] = df["benchmark_join_llm_eval"]
    else:
        raise ValueError(f"Unsupported join_mode={join_mode!r}")
    df["benchmark_join_key"] = df["benchmark_join_key"].map(normalize_benchmark_key)
    return df


def _load_epoch_index(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    for col in ["Model", "id_model_version", "Version release date", "Publication date", "Display name", "Unique display name"]:
        if col not in df.columns:
            df[col] = ""

    # Pick a base name for rule-based matching. Prefer the "Model" column, which often includes
    # version tags in parentheses that we can strip.
    model = df["Model"].fillna("").astype(str).str.strip()
    unique = df["Unique display name"].fillna("").astype(str).str.strip()
    display = df["Display name"].fillna("").astype(str).str.strip()
    version = df["id_model_version"].fillna("").astype(str).str.strip()
    epoch_name_raw = model.where(model.ne(""), unique)
    epoch_name_raw = epoch_name_raw.where(epoch_name_raw.ne(""), display)
    epoch_name_raw = epoch_name_raw.where(epoch_name_raw.ne(""), version)
    df["epoch_name_raw"] = epoch_name_raw
    df["epoch_model_base"] = df["epoch_name_raw"].map(_strip_paren_suffix)

    version_date = df["Version release date"].map(_parse_date)
    pub_date = df["Publication date"].map(_parse_date)
    df["epoch_release_date"] = version_date.where(version_date.notna(), pub_date)

    df["epoch_model_base_norm"] = df["epoch_model_base"].map(_norm_key)
    df["id_model_version"] = df["id_model_version"].fillna("").astype(str).str.strip()
    return df


def _epoch_match_candidates(model_reported: str, model_canonical: Optional[str], override_base: str) -> List[Tuple[str, str]]:
    seen: set = set()
    out: List[Tuple[str, str]] = []

    def add(value: Any, label: str) -> None:
        s = _clean_str(value)
        if not s:
            return
        key = _norm_key(s)
        if not key or key in seen:
            return
        seen.add(key)
        out.append((s, label))

    def strip_suffixes(value: str) -> str:
        s = _clean_str(value)
        if not s:
            return ""

        # Normalize whitespace and common Camelot artifacts.
        s = re.sub(r"\s+", " ", s).strip()

        # Drop common evaluation/context suffixes that appear in tables but are not part of Epoch model names.
        # Keep 'instruct'/'chat' as meaningful by default; we add variants without them separately.
        s = re.sub(r"\s+non[- ]contam(?:inated)?\.?\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+contaminated\.?\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+post[- ]mitigation\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+pre[- ]mitigation\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+mitigation\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+pre[- ]trained(?: only)?\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+pre[- ]to post[- ]trained\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+\d+-shot\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+0-shot\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+maj@\d+\s*$", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s+base\s*$", "", s, flags=re.IGNORECASE)

        # Also drop parenthetical shot annotations anywhere (e.g., "Gemini Ultra (0-shot) Maj@32").
        s = re.sub(r"\(\s*\d+-shot\s*\)", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\(\s*0-shot\s*\)", "", s, flags=re.IGNORECASE)

        return re.sub(r"\s+", " ", s).strip()

    def add_variants(value: str, label: str) -> None:
        add(value, label)
        base = strip_suffixes(value)
        if base and base != value:
            add(base, f"{label}_stripped")

        def add_drop_instruct_chat(value2: str, label2: str) -> None:
            v = _clean_str(value2)
            v = re.sub(r"\s+", " ", v).strip()
            if re.search(r"(?:-|\s)(instruct|chat)\s*$", v, flags=re.IGNORECASE):
                dropped = re.sub(r"(?:-|\s)(instruct|chat)\s*$", "", v, flags=re.IGNORECASE).strip()
                if dropped and dropped != v:
                    add(dropped, label2)

        # If the source includes an explicit "-Instruct"/"-Chat" suffix but Epoch's base name omits it,
        # try a variant without the suffix. Keep this lower priority than the full reported name.
        add_drop_instruct_chat(value, f"{label}_drop_instruct_chat")
        if base and base != value:
            add_drop_instruct_chat(base, f"{label}_stripped_drop_instruct_chat")

    if override_base:
        add_variants(override_base, "override_base")

    add_variants(model_reported, "reported")
    add_variants(_strip_paren_suffix(model_reported), "reported_paren_stripped")

    if model_canonical:
        add_variants(model_canonical, "canonical")
        add_variants(_strip_paren_suffix(model_canonical), "canonical_paren_stripped")

    return out


def _epoch_match_for_doc_model(
    *,
    epoch_index: pd.DataFrame,
    model_reported: str,
    model_canonical: Optional[str],
    doc_date: pd.Timestamp,
    overrides: Dict[str, Dict[str, str]],
    mode: str,
) -> Tuple[Optional[str], Optional[pd.Timestamp], str, str]:
    """
    Returns:
      (epoch_id_model_version, epoch_release_date, match_base_used, match_method)
    """
    model_reported = _clean_model_label_for_matching(model_reported)
    model_canonical = _clean_model_label_for_matching(model_canonical)

    ov = overrides.get(_norm_key(model_reported), {})
    override_id = _clean_str(ov.get("epoch_id_model_version"))
    if override_id:
        sub = epoch_index[epoch_index["id_model_version"] == override_id]
        if sub.empty:
            return None, None, "", "override_id_not_found"
        best = sub.sort_values(["epoch_release_date", "id_model_version"], ascending=[False, False]).iloc[0]
        rel = best["epoch_release_date"]
        if mode == "timewindow" and pd.notna(rel) and pd.notna(doc_date) and rel > doc_date:
            return None, rel, _clean_str(best["epoch_model_base"]), "override_id_after_doc_date"
        return override_id, rel, _clean_str(best["epoch_model_base"]), "override_id"

    override_base = _clean_str(ov.get("epoch_model_base"))
    candidates = _epoch_match_candidates(model_reported, model_canonical, override_base)
    primary_base = candidates[0][0] if candidates else model_reported

    matched_after_doc_date: Optional[Tuple[pd.Timestamp, str]] = None

    for match_base, label in candidates:
        match_norm = _norm_key(match_base)
        if not match_norm:
            continue

        sub = epoch_index[epoch_index["epoch_model_base_norm"] == match_norm].copy()
        method_label = label

        # Small heuristic: Epoch often uses "Gemini 1.0 Pro" while papers say "Gemini Pro".
        if sub.empty and match_base.lower().startswith("gemini ") and not re.search(r"\d", match_base):
            alt = "Gemini 1.0 " + match_base[len("Gemini ") :]
            sub = epoch_index[epoch_index["epoch_model_base_norm"] == _norm_key(alt)].copy()
            if not sub.empty:
                match_base = alt

        if sub.empty:
            # If the reported name is already an Epoch id_model_version (common for open-weights instruct variants),
            # match directly on id_model_version.
            sub = epoch_index[epoch_index["id_model_version"] == match_base].copy()
            if not sub.empty:
                method_label = f"{label}_id_model_version_exact"

        sub = sub[sub["epoch_release_date"].notna()].copy()
        if sub.empty:
            continue

        if mode == "timewindow" and pd.notna(doc_date):
            before = sub[sub["epoch_release_date"] <= doc_date].copy()
            if before.empty:
                after = sub[sub["epoch_release_date"] > doc_date].copy()
                if not after.empty:
                    best_after = after.sort_values(["epoch_release_date", "id_model_version"], ascending=[True, True]).iloc[0]
                    rel_after = best_after["epoch_release_date"]
                    if pd.notna(rel_after):
                        matched_after_doc_date = (rel_after, _clean_str(best_after["epoch_model_base"]))
                continue
            sub = before

        best = sub.sort_values(["epoch_release_date", "id_model_version"], ascending=[False, False]).iloc[0]
        return (
            _clean_str(best["id_model_version"]),
            best["epoch_release_date"],
            _clean_str(best["epoch_model_base"]),
            f"rule_based:{method_label}",
        )

    if mode == "timewindow" and matched_after_doc_date:
        rel, base = matched_after_doc_date
        return None, rel, base, "no_match_before_doc_date"

    return None, None, primary_base, "no_match"


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile doc-level model×benchmark reporting matrices and external comparisons.")
    ap.add_argument("--input", type=Path, default=Path("data/processed/benchmark_records.csv"))
    ap.add_argument("--announcements", type=Path, default=Path("sources/announcements.yml"))
    ap.add_argument("--epoch_index", type=Path, default=Path("data/raw/epoch_capabilities_index.csv"))
    ap.add_argument("--crosswalk_overrides", type=Path, default=Path("analysis/model_crosswalk_overrides.csv"))
    ap.add_argument("--outdir", type=Path, default=Path("data/processed/analysis"))
    ap.add_argument("--join-mode", choices=["canonical", "llm_dataset", "llm_eval"], default="canonical")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    provider_models_by_source = _load_provider_models_by_source(args.announcements)
    overrides = _load_crosswalk_overrides(args.crosswalk_overrides)

    df = pd.read_csv(args.input)
    df = _attach_benchmark_join_key(df, args.join_mode)

    # Announcement/doc-level reporting.
    ann = df[df["source_kind"] == "announcement"].copy()
    ann = ann.dropna(subset=["source_id", "provider", "source_released", "model_reported", "benchmark_canonical"])
    ann["provider_model"] = ann.apply(
        lambda r: _norm_key(r.get("model_canonical")) in provider_models_by_source.get(_clean_str(r.get("source_id")), set()),
        axis=1,
    )
    ann["doc_date"] = ann["source_released"].map(_parse_date)
    ann["model_reported_invalid_reason"] = ann["model_reported"].map(_model_label_invalid_reason)
    ann["model_reported_is_valid"] = ann["model_reported_invalid_reason"].isna()
    ann["model_global"] = ann.apply(
        lambda r: _model_global_from_record(
            source_id=_clean_str(r.get("source_id")),
            model_reported=r.get("model_reported"),
            model_canonical=r.get("model_canonical"),
            provider_model=bool(r.get("provider_model")),
            overrides=overrides,
        ),
        axis=1,
    )

    invalid_models = (
        ann[ann["model_reported_is_valid"] == False]  # noqa: E712
        .loc[
            :,
            [
                "source_id",
                "provider",
                "source_released",
                "doc_date",
                "model_reported",
                "model_canonical",
                "provider_model",
                "model_reported_invalid_reason",
            ],
        ]
        .drop_duplicates()
        .sort_values(["provider", "doc_date", "source_id", "model_reported"], kind="mergesort")
    )
    if not invalid_models.empty:
        invalid_models.to_csv(args.outdir / "doc_model_invalid_model_labels.csv", index=False)

    # Drop clearly invalid "model" strings (usually merged table headers or prose fragments).
    ann = ann[ann["model_reported_is_valid"] == True].copy()  # noqa: E712
    ann = ann[ann["model_global"].fillna("").astype(str).str.strip().ne("")].copy()

    doc_model_measurements = (
        ann[
            [
                "source_id",
                "provider",
                "source_released",
                "doc_date",
                "model_reported",
                "model_global",
                "model_canonical",
                "provider_model",
                "benchmark_canonical",
                "benchmark_join_key",
                "benchmark_family",
                "row_label",
                "unit",
                "eci_constituent",
                "eci_constituent_type",
            ]
        ]
        .drop_duplicates()
        .sort_values(["provider", "doc_date", "source_id", "model_global", "model_reported", "benchmark_canonical"], kind="mergesort")
    )
    doc_model_measurements.to_csv(args.outdir / "doc_model_measurements_reported.csv", index=False)

    doc_model_benchmarks = (
        doc_model_measurements.drop(columns=["row_label", "unit"], errors="ignore")
        .drop_duplicates()
        .assign(reported=1)
        .sort_values(["provider", "doc_date", "source_id", "model_global", "model_reported", "benchmark_canonical"], kind="mergesort")
    )
    doc_model_benchmarks.to_csv(args.outdir / "doc_model_benchmarks_reported.csv", index=False)

    doc_models = (
        doc_model_measurements[
            ["source_id", "provider", "source_released", "doc_date", "model_reported", "model_global", "model_canonical", "provider_model"]
        ]
        .drop_duplicates()
        .sort_values(["provider", "doc_date", "source_id", "model_global", "model_reported"], kind="mergesort")
    )
    doc_models.to_csv(args.outdir / "doc_models.csv", index=False)

    # Precompute reported benchmark sets for quick joins.
    reported_bench_by_doc_model = (
        doc_model_measurements.groupby(["source_id", "model_reported"])["benchmark_join_key"]
        .apply(lambda s: set(s.dropna()))
        .to_dict()
    )
    reported_measurements_by_doc_model = (
        doc_model_measurements.groupby(["source_id", "model_reported"])
        .apply(lambda g: set(g.apply(_measurement_key, axis=1)))
        .to_dict()
    )

    # Strategy-agnostic aggregation: collapse shot-count / evaluation-setting variants into a per-document `model_global`.
    reported_bench_by_doc_model_global = (
        doc_model_measurements.groupby(["source_id", "model_global"])["benchmark_join_key"]
        .apply(lambda s: set(s.dropna()))
        .to_dict()
    )
    reported_measurements_by_doc_model_global = (
        doc_model_measurements.groupby(["source_id", "model_global"])
        .apply(lambda g: set(g.apply(_measurement_key, axis=1)))
        .to_dict()
    )

    doc_model_globals = (
        doc_model_measurements.groupby(
            ["source_id", "provider", "source_released", "doc_date", "model_global"], dropna=False, as_index=False
        )
        .agg(provider_model=("provider_model", "max"))
        .sort_values(["provider", "doc_date", "source_id", "model_global"], kind="mergesort")
    )
    doc_model_globals.to_csv(args.outdir / "doc_model_globals.csv", index=False)

    doc_model_global_benchmarks = (
        doc_model_measurements.drop(columns=["model_reported", "row_label", "unit", "provider_model"], errors="ignore")
        .drop_duplicates()
        .assign(reported=1)
        .sort_values(["provider", "doc_date", "source_id", "model_global", "benchmark_canonical"], kind="mergesort")
    )
    doc_model_global_benchmarks = doc_model_global_benchmarks.merge(
        doc_model_globals[["source_id", "model_global", "provider_model"]],
        on=["source_id", "model_global"],
        how="left",
    )
    variant_counts = (
        doc_model_measurements.groupby(["source_id", "model_global"])["model_reported"]
        .nunique()
        .reset_index(name="n_model_reported_variants")
    )
    doc_model_global_benchmarks = doc_model_global_benchmarks.merge(variant_counts, on=["source_id", "model_global"], how="left")
    doc_model_global_benchmarks.to_csv(args.outdir / "doc_model_global_benchmarks_reported.csv", index=False)

    # External model × benchmark matrix across all external sources.
    external = df[df["source_kind"] == "external"].copy()
    external = external[external["benchmark_join_key"].notna()].copy()
    external = external[external["model_canonical"].apply(_clean_str).ne("")].copy()
    # Exclude ECI index-derived rows (including CI bounds) to avoid target leakage.
    external = external[external["source_id"].apply(_clean_str).str.lower().ne("epoch_capabilities_index")].copy()
    canonical_clean = external["benchmark_canonical"].apply(_clean_str).str.upper()
    join_clean = external["benchmark_join_key"].apply(_clean_str).str.upper()
    external = external[~canonical_clean.str.startswith("ECI")].copy()
    external = external[~join_clean.str.startswith("ECI")].copy()
    external["value_norm"] = external.apply(lambda r: _normalize_score(r["value"], r.get("unit")), axis=1)
    external = external.dropna(subset=["value_norm"]).copy()

    if not external.empty:
        def _preferred_value_norm(group: pd.DataFrame) -> float:
            epoch_mask = group["source_id"].apply(_clean_str).str.lower().eq("epoch_benchmark_data")
            epoch_vals = group.loc[epoch_mask, "value_norm"]
            if not epoch_vals.empty:
                return float(epoch_vals.max())
            return float(group["value_norm"].max())

        grouped = external.groupby(["model_canonical", "benchmark_join_key"])
        value_norm = grouped.apply(_preferred_value_norm).rename("value_norm").reset_index()
        meta = grouped.agg(
            benchmark_canonical=("benchmark_canonical", lambda s: next((v for v in s.tolist() if _clean_str(v)), None)),
            benchmark_family=("benchmark_family", lambda s: next((v for v in s.tolist() if _clean_str(v)), None)),
            eci_constituent=("eci_constituent", "max"),
            eci_constituent_type=("eci_constituent_type", lambda s: next((v for v in s.tolist() if _clean_str(v)), None)),
            source_ids=("source_id", lambda s: ";".join(sorted({str(v) for v in s.tolist() if _clean_str(v)}))),
            source_count=("source_id", "nunique"),
        )
        external_matrix = value_norm.merge(meta, on=["model_canonical", "benchmark_join_key"], how="left")
        external_matrix = external_matrix.sort_values(["model_canonical", "benchmark_join_key"], kind="mergesort")
        external_matrix.to_csv(args.outdir / "external_model_benchmark_matrix.csv", index=False)

    # Epoch matching + availability.
    epoch_index = _load_epoch_index(args.epoch_index)
    epoch_bench = df[(df["source_kind"] == "external") & (df["source_id"] == "epoch_benchmark_data")].copy()
    epoch_bench = epoch_bench.dropna(subset=["model_canonical", "benchmark_canonical", "benchmark_join_key"])

    bench_meta_df = (
        epoch_bench.groupby("benchmark_join_key", dropna=False)
        .agg(
            benchmark_canonical=("benchmark_canonical", lambda s: next((v for v in s.tolist() if _clean_str(v)), None)),
            eci_constituent=("eci_constituent", "max"),
            eci_constituent_type=(
                "eci_constituent_type",
                lambda s: next((v for v in s.tolist() if _clean_str(v)), None),
            ),
        )
        .reset_index()
    )
    bench_meta = bench_meta_df.set_index("benchmark_join_key").to_dict(orient="index")

    epoch_bench_by_id = epoch_bench.groupby("model_canonical")["benchmark_join_key"].apply(lambda s: set(s.dropna())).to_dict()

    epoch_eci_bench_by_id = (
        epoch_bench[epoch_bench["eci_constituent"] == True]  # noqa: E712
        .groupby("model_canonical")["benchmark_join_key"]
        .apply(lambda s: set(s.dropna()))
        .to_dict()
    )

    epoch_eci_measurements_by_id = (
        epoch_bench[epoch_bench["eci_constituent"] == True]  # noqa: E712
        .assign(
            row_label=lambda d: d["row_label"].map(_clean_optional_str),
            unit=lambda d: d["unit"].map(_clean_optional_str),
        )
        .groupby("model_canonical")
        .apply(lambda g: set(zip(g["benchmark_join_key"], g["row_label"], g["unit"])))
        .to_dict()
    )

    match_rows: List[Dict[str, Any]] = []
    for _, row in doc_models.iterrows():
        source_id = _clean_str(row["source_id"])
        model_reported = _clean_str(row["model_reported"])
        doc_date = row["doc_date"]

        epoch_id_tw, epoch_rel_tw, match_base, method_tw = _epoch_match_for_doc_model(
            epoch_index=epoch_index,
            model_reported=model_reported,
            model_canonical=row.get("model_canonical"),
            doc_date=doc_date,
            overrides=overrides,
            mode="timewindow",
        )
        epoch_id_full, epoch_rel_full, _, method_full = _epoch_match_for_doc_model(
            epoch_index=epoch_index,
            model_reported=model_reported,
            model_canonical=row.get("model_canonical"),
            doc_date=doc_date,
            overrides=overrides,
            mode="full",
        )

        match_rows.append(
            {
                "source_id": source_id,
                "provider": _clean_str(row["provider"]),
                "source_released": _clean_str(row["source_released"]),
                "doc_date": doc_date,
                "model_reported": model_reported,
                "model_global": _clean_str(row.get("model_global")),
                "model_canonical": _clean_str(row.get("model_canonical")),
                "provider_model": bool(row.get("provider_model")),
                "epoch_match_base": match_base,
                "epoch_id_model_version_timewindow": epoch_id_tw,
                "epoch_release_date_timewindow": epoch_rel_tw,
                "epoch_match_method_timewindow": method_tw,
                "epoch_id_model_version_full": epoch_id_full,
                "epoch_release_date_full": epoch_rel_full,
                "epoch_match_method_full": method_full,
            }
        )

    doc_model_epoch_matches = pd.DataFrame(match_rows)
    doc_model_epoch_matches.to_csv(args.outdir / "doc_model_epoch_matches.csv", index=False)

    coverage_rows: List[Dict[str, Any]] = []
    matrix_tw_rows: List[Dict[str, Any]] = []
    matrix_full_rows: List[Dict[str, Any]] = []
    matrix_tw_meas_rows: List[Dict[str, Any]] = []
    matrix_full_meas_rows: List[Dict[str, Any]] = []

    for _, row in doc_model_epoch_matches.iterrows():
        doc_key = (_clean_str(row["source_id"]), _clean_str(row["model_reported"]))
        reported = reported_bench_by_doc_model.get(doc_key, set())
        reported_meas = reported_measurements_by_doc_model.get(doc_key, set())

        def summarize(epoch_id: Optional[str]) -> Tuple[int, int, int, int]:
            if not epoch_id:
                return (0, 0, 0, 0)
            avail = epoch_bench_by_id.get(epoch_id, set())
            avail_eci = epoch_eci_bench_by_id.get(epoch_id, set())
            overlap = reported & avail
            overlap_eci = reported & avail_eci
            return (len(avail), len(overlap), len(avail_eci), len(overlap_eci))

        n_avail_tw, n_overlap_tw, n_avail_eci_tw, n_overlap_eci_tw = summarize(row.get("epoch_id_model_version_timewindow"))
        n_avail_full, n_overlap_full, n_avail_eci_full, n_overlap_eci_full = summarize(row.get("epoch_id_model_version_full"))

        def rate(n: int, d: int) -> Optional[float]:
            if d == 0:
                return None
            return n / d

        coverage_rows.append(
            {
                "source_id": row["source_id"],
                "provider": row["provider"],
                "source_released": row["source_released"],
                "doc_date": row["doc_date"],
                "model_reported": row["model_reported"],
                "model_global": row.get("model_global"),
                "model_canonical": row["model_canonical"],
                "provider_model": row["provider_model"],
                "reported_benchmarks_in_doc": len(reported),
                "epoch_id_model_version_timewindow": row.get("epoch_id_model_version_timewindow"),
                "epoch_available_benchmarks_timewindow": n_avail_tw,
                "epoch_reported_overlap_timewindow": n_overlap_tw,
                "epoch_coverage_rate_timewindow": rate(n_overlap_tw, n_avail_tw),
                "epoch_available_eci_benchmarks_timewindow": n_avail_eci_tw,
                "epoch_reported_eci_overlap_timewindow": n_overlap_eci_tw,
                "epoch_eci_coverage_rate_timewindow": rate(n_overlap_eci_tw, n_avail_eci_tw),
                "epoch_id_model_version_full": row.get("epoch_id_model_version_full"),
                "epoch_available_benchmarks_full": n_avail_full,
                "epoch_reported_overlap_full": n_overlap_full,
                "epoch_coverage_rate_full": rate(n_overlap_full, n_avail_full),
                "epoch_available_eci_benchmarks_full": n_avail_eci_full,
                "epoch_reported_eci_overlap_full": n_overlap_eci_full,
                "epoch_eci_coverage_rate_full": rate(n_overlap_eci_full, n_avail_eci_full),
            }
        )

        # Build benchmark-level reporting matrices for Epoch-available benchmarks only.
        epoch_id_tw = row.get("epoch_id_model_version_timewindow")
        if epoch_id_tw:
            for bench in sorted(epoch_bench_by_id.get(epoch_id_tw, set())):
                meta = bench_meta.get(bench, {})
                matrix_tw_rows.append(
                    {
                        "source_id": row["source_id"],
                        "provider": row["provider"],
                        "source_released": row["source_released"],
                        "doc_date": row["doc_date"],
                        "model_reported": row["model_reported"],
                        "model_global": row.get("model_global"),
                        "provider_model": row["provider_model"],
                        "epoch_id_model_version": epoch_id_tw,
                        "benchmark_join_key": bench,
                        "benchmark_canonical": meta.get("benchmark_canonical") if meta else bench,
                        "eci_constituent": bool(meta.get("eci_constituent")) if meta else False,
                        "eci_constituent_type": meta.get("eci_constituent_type") if meta else None,
                        "reported_in_doc": int(bench in reported),
                    }
                )

            for bench, row_label, unit in sorted(epoch_eci_measurements_by_id.get(epoch_id_tw, set()), key=_meas_sort_key):
                meta = bench_meta.get(bench, {})
                matrix_tw_meas_rows.append(
                    {
                        "source_id": row["source_id"],
                        "provider": row["provider"],
                        "source_released": row["source_released"],
                        "doc_date": row["doc_date"],
                        "model_reported": row["model_reported"],
                        "model_global": row.get("model_global"),
                        "provider_model": row["provider_model"],
                        "epoch_id_model_version": epoch_id_tw,
                        "benchmark_join_key": bench,
                        "benchmark_canonical": meta.get("benchmark_canonical") if meta else bench,
                        "row_label": row_label,
                        "unit": unit,
                        "eci_constituent": True,
                        "eci_constituent_type": meta.get("eci_constituent_type") if meta else None,
                        "reported_in_doc": int((bench, row_label, unit) in reported_meas),
                    }
                )

        epoch_id_full = row.get("epoch_id_model_version_full")
        if epoch_id_full:
            for bench in sorted(epoch_bench_by_id.get(epoch_id_full, set())):
                meta = bench_meta.get(bench, {})
                matrix_full_rows.append(
                    {
                        "source_id": row["source_id"],
                        "provider": row["provider"],
                        "source_released": row["source_released"],
                        "doc_date": row["doc_date"],
                        "model_reported": row["model_reported"],
                        "model_global": row.get("model_global"),
                        "provider_model": row["provider_model"],
                        "epoch_id_model_version": epoch_id_full,
                        "benchmark_join_key": bench,
                        "benchmark_canonical": meta.get("benchmark_canonical") if meta else bench,
                        "eci_constituent": bool(meta.get("eci_constituent")) if meta else False,
                        "eci_constituent_type": meta.get("eci_constituent_type") if meta else None,
                        "reported_in_doc": int(bench in reported),
                    }
                )

            for bench, row_label, unit in sorted(epoch_eci_measurements_by_id.get(epoch_id_full, set()), key=_meas_sort_key):
                meta = bench_meta.get(bench, {})
                matrix_full_meas_rows.append(
                    {
                        "source_id": row["source_id"],
                        "provider": row["provider"],
                        "source_released": row["source_released"],
                        "doc_date": row["doc_date"],
                        "model_reported": row["model_reported"],
                        "model_global": row.get("model_global"),
                        "provider_model": row["provider_model"],
                        "epoch_id_model_version": epoch_id_full,
                        "benchmark_join_key": bench,
                        "benchmark_canonical": meta.get("benchmark_canonical") if meta else bench,
                        "row_label": row_label,
                        "unit": unit,
                        "eci_constituent": True,
                        "eci_constituent_type": meta.get("eci_constituent_type") if meta else None,
                        "reported_in_doc": int((bench, row_label, unit) in reported_meas),
                    }
                )

    doc_model_epoch_coverage = pd.DataFrame(coverage_rows).sort_values(
        ["provider", "doc_date", "source_id", "model_reported"], kind="mergesort"
    )
    doc_model_epoch_coverage.to_csv(args.outdir / "doc_model_epoch_coverage.csv", index=False)

    if matrix_tw_rows:
        pd.DataFrame(matrix_tw_rows).sort_values(
            ["provider", "doc_date", "source_id", "model_reported", "benchmark_canonical"], kind="mergesort"
        ).to_csv(args.outdir / "doc_model_epoch_matrix_timewindow.csv", index=False)

    if matrix_full_rows:
        pd.DataFrame(matrix_full_rows).sort_values(
            ["provider", "doc_date", "source_id", "model_reported", "benchmark_canonical"], kind="mergesort"
        ).to_csv(args.outdir / "doc_model_epoch_matrix_full.csv", index=False)

    if matrix_tw_meas_rows:
        pd.DataFrame(matrix_tw_meas_rows).sort_values(
            ["provider", "doc_date", "source_id", "model_reported", "benchmark_canonical", "row_label", "unit"], kind="mergesort"
        ).to_csv(args.outdir / "doc_model_epoch_matrix_timewindow_measurements.csv", index=False)

    if matrix_full_meas_rows:
        pd.DataFrame(matrix_full_meas_rows).sort_values(
            ["provider", "doc_date", "source_id", "model_reported", "benchmark_canonical", "row_label", "unit"], kind="mergesort"
        ).to_csv(args.outdir / "doc_model_epoch_matrix_full_measurements.csv", index=False)

    # Epoch matching + availability at strategy-agnostic `model_global` level.
    global_match_rows: List[Dict[str, Any]] = []
    for _, row in doc_model_globals.iterrows():
        source_id = _clean_str(row["source_id"])
        model_global = _clean_str(row["model_global"])
        doc_date = row["doc_date"]

        epoch_id_tw, epoch_rel_tw, match_base, method_tw = _epoch_match_for_doc_model(
            epoch_index=epoch_index,
            model_reported=model_global,
            model_canonical=None,
            doc_date=doc_date,
            overrides=overrides,
            mode="timewindow",
        )
        epoch_id_full, epoch_rel_full, _, method_full = _epoch_match_for_doc_model(
            epoch_index=epoch_index,
            model_reported=model_global,
            model_canonical=None,
            doc_date=doc_date,
            overrides=overrides,
            mode="full",
        )

        global_match_rows.append(
            {
                "source_id": source_id,
                "provider": _clean_str(row["provider"]),
                "source_released": _clean_str(row["source_released"]),
                "doc_date": doc_date,
                "model_global": model_global,
                "provider_model": bool(row.get("provider_model")),
                "epoch_match_base": match_base,
                "epoch_id_model_version_timewindow": epoch_id_tw,
                "epoch_release_date_timewindow": epoch_rel_tw,
                "epoch_match_method_timewindow": method_tw,
                "epoch_id_model_version_full": epoch_id_full,
                "epoch_release_date_full": epoch_rel_full,
                "epoch_match_method_full": method_full,
            }
        )

    doc_model_global_epoch_matches = pd.DataFrame(global_match_rows)
    doc_model_global_epoch_matches.to_csv(args.outdir / "doc_model_global_epoch_matches.csv", index=False)

    global_coverage_rows: List[Dict[str, Any]] = []
    global_matrix_tw_rows: List[Dict[str, Any]] = []
    global_matrix_full_rows: List[Dict[str, Any]] = []
    global_matrix_tw_meas_rows: List[Dict[str, Any]] = []
    global_matrix_full_meas_rows: List[Dict[str, Any]] = []

    for _, row in doc_model_global_epoch_matches.iterrows():
        doc_key = (_clean_str(row["source_id"]), _clean_str(row["model_global"]))
        reported = reported_bench_by_doc_model_global.get(doc_key, set())
        reported_meas = reported_measurements_by_doc_model_global.get(doc_key, set())

        def summarize(epoch_id: Optional[str]) -> Tuple[int, int, int, int]:
            if not epoch_id:
                return (0, 0, 0, 0)
            avail = epoch_bench_by_id.get(epoch_id, set())
            avail_eci = epoch_eci_bench_by_id.get(epoch_id, set())
            overlap = reported & avail
            overlap_eci = reported & avail_eci
            return (len(avail), len(overlap), len(avail_eci), len(overlap_eci))

        n_avail_tw, n_overlap_tw, n_avail_eci_tw, n_overlap_eci_tw = summarize(row.get("epoch_id_model_version_timewindow"))
        n_avail_full, n_overlap_full, n_avail_eci_full, n_overlap_eci_full = summarize(row.get("epoch_id_model_version_full"))

        def rate(n: int, d: int) -> Optional[float]:
            if d == 0:
                return None
            return n / d

        global_coverage_rows.append(
            {
                "source_id": row["source_id"],
                "provider": row["provider"],
                "source_released": row["source_released"],
                "doc_date": row["doc_date"],
                "model_global": row["model_global"],
                "provider_model": row["provider_model"],
                "reported_benchmarks_in_doc": len(reported),
                "epoch_id_model_version_timewindow": row.get("epoch_id_model_version_timewindow"),
                "epoch_available_benchmarks_timewindow": n_avail_tw,
                "epoch_reported_overlap_timewindow": n_overlap_tw,
                "epoch_coverage_rate_timewindow": rate(n_overlap_tw, n_avail_tw),
                "epoch_available_eci_benchmarks_timewindow": n_avail_eci_tw,
                "epoch_reported_eci_overlap_timewindow": n_overlap_eci_tw,
                "epoch_eci_coverage_rate_timewindow": rate(n_overlap_eci_tw, n_avail_eci_tw),
                "epoch_id_model_version_full": row.get("epoch_id_model_version_full"),
                "epoch_available_benchmarks_full": n_avail_full,
                "epoch_reported_overlap_full": n_overlap_full,
                "epoch_coverage_rate_full": rate(n_overlap_full, n_avail_full),
                "epoch_available_eci_benchmarks_full": n_avail_eci_full,
                "epoch_reported_eci_overlap_full": n_overlap_eci_full,
                "epoch_eci_coverage_rate_full": rate(n_overlap_eci_full, n_avail_eci_full),
            }
        )

        epoch_id_tw = row.get("epoch_id_model_version_timewindow")
        if epoch_id_tw:
            for bench in sorted(epoch_bench_by_id.get(epoch_id_tw, set())):
                meta = bench_meta.get(bench, {})
                global_matrix_tw_rows.append(
                    {
                        "source_id": row["source_id"],
                        "provider": row["provider"],
                        "source_released": row["source_released"],
                        "doc_date": row["doc_date"],
                        "model_global": row["model_global"],
                        "provider_model": row["provider_model"],
                        "epoch_id_model_version": epoch_id_tw,
                        "benchmark_join_key": bench,
                        "benchmark_canonical": meta.get("benchmark_canonical") if meta else bench,
                        "eci_constituent": bool(meta.get("eci_constituent")) if meta else False,
                        "eci_constituent_type": meta.get("eci_constituent_type") if meta else None,
                        "reported_in_doc": int(bench in reported),
                    }
                )

            for bench, row_label, unit in sorted(epoch_eci_measurements_by_id.get(epoch_id_tw, set()), key=_meas_sort_key):
                meta = bench_meta.get(bench, {})
                global_matrix_tw_meas_rows.append(
                    {
                        "source_id": row["source_id"],
                        "provider": row["provider"],
                        "source_released": row["source_released"],
                        "doc_date": row["doc_date"],
                        "model_global": row["model_global"],
                        "provider_model": row["provider_model"],
                        "epoch_id_model_version": epoch_id_tw,
                        "benchmark_join_key": bench,
                        "benchmark_canonical": meta.get("benchmark_canonical") if meta else bench,
                        "row_label": row_label,
                        "unit": unit,
                        "eci_constituent": True,
                        "eci_constituent_type": meta.get("eci_constituent_type") if meta else None,
                        "reported_in_doc": int((bench, row_label, unit) in reported_meas),
                    }
                )

        epoch_id_full = row.get("epoch_id_model_version_full")
        if epoch_id_full:
            for bench in sorted(epoch_bench_by_id.get(epoch_id_full, set())):
                meta = bench_meta.get(bench, {})
                global_matrix_full_rows.append(
                    {
                        "source_id": row["source_id"],
                        "provider": row["provider"],
                        "source_released": row["source_released"],
                        "doc_date": row["doc_date"],
                        "model_global": row["model_global"],
                        "provider_model": row["provider_model"],
                        "epoch_id_model_version": epoch_id_full,
                        "benchmark_join_key": bench,
                        "benchmark_canonical": meta.get("benchmark_canonical") if meta else bench,
                        "eci_constituent": bool(meta.get("eci_constituent")) if meta else False,
                        "eci_constituent_type": meta.get("eci_constituent_type") if meta else None,
                        "reported_in_doc": int(bench in reported),
                    }
                )

            for bench, row_label, unit in sorted(epoch_eci_measurements_by_id.get(epoch_id_full, set()), key=_meas_sort_key):
                meta = bench_meta.get(bench, {})
                global_matrix_full_meas_rows.append(
                    {
                        "source_id": row["source_id"],
                        "provider": row["provider"],
                        "source_released": row["source_released"],
                        "doc_date": row["doc_date"],
                        "model_global": row["model_global"],
                        "provider_model": row["provider_model"],
                        "epoch_id_model_version": epoch_id_full,
                        "benchmark_join_key": bench,
                        "benchmark_canonical": meta.get("benchmark_canonical") if meta else bench,
                        "row_label": row_label,
                        "unit": unit,
                        "eci_constituent": True,
                        "eci_constituent_type": meta.get("eci_constituent_type") if meta else None,
                        "reported_in_doc": int((bench, row_label, unit) in reported_meas),
                    }
                )

    doc_model_global_epoch_coverage = pd.DataFrame(global_coverage_rows).sort_values(
        ["provider", "doc_date", "source_id", "model_global"], kind="mergesort"
    )
    doc_model_global_epoch_coverage.to_csv(args.outdir / "doc_model_global_epoch_coverage.csv", index=False)

    if global_matrix_tw_rows:
        pd.DataFrame(global_matrix_tw_rows).sort_values(
            ["provider", "doc_date", "source_id", "model_global", "benchmark_canonical"], kind="mergesort"
        ).to_csv(args.outdir / "doc_model_global_epoch_matrix_timewindow.csv", index=False)

    if global_matrix_full_rows:
        pd.DataFrame(global_matrix_full_rows).sort_values(
            ["provider", "doc_date", "source_id", "model_global", "benchmark_canonical"], kind="mergesort"
        ).to_csv(args.outdir / "doc_model_global_epoch_matrix_full.csv", index=False)

    if global_matrix_tw_meas_rows:
        pd.DataFrame(global_matrix_tw_meas_rows).sort_values(
            ["provider", "doc_date", "source_id", "model_global", "benchmark_canonical", "row_label", "unit"], kind="mergesort"
        ).to_csv(args.outdir / "doc_model_global_epoch_matrix_timewindow_measurements.csv", index=False)

    if global_matrix_full_meas_rows:
        pd.DataFrame(global_matrix_full_meas_rows).sort_values(
            ["provider", "doc_date", "source_id", "model_global", "benchmark_canonical", "row_label", "unit"], kind="mergesort"
        ).to_csv(args.outdir / "doc_model_global_epoch_matrix_full_measurements.csv", index=False)

    # Suggest Epoch base-name matches for models that are still unmatched (useful for filling overrides).
    epoch_bases = (
        epoch_index[["epoch_model_base", "epoch_model_base_norm"]]
        .drop_duplicates()
        .dropna()
        .assign(tokens=lambda d: d["epoch_model_base_norm"].apply(lambda s: set(str(s).split())))
    )
    unmatched = doc_model_epoch_matches[doc_model_epoch_matches["epoch_id_model_version_timewindow"].isna()].copy()
    suggest_rows: List[Dict[str, Any]] = []
    for _, row in unmatched.iterrows():
        model_base = _strip_paren_suffix(row["model_reported"])
        tokens = set(_norm_key(model_base).split())
        if not tokens:
            continue
        scored: List[Tuple[float, str]] = []
        for _, er in epoch_bases.iterrows():
            score = _jaccard(tokens, er["tokens"])
            if score <= 0:
                continue
            scored.append((score, er["epoch_model_base"]))
        scored.sort(key=lambda t: (-t[0], t[1]))
        top = scored[:5]
        if not top:
            continue
        suggest_rows.append(
            {
                "source_id": row["source_id"],
                "provider": row["provider"],
                "source_released": row["source_released"],
                "model_reported": row["model_reported"],
                "suggest_epoch_model_base_1": top[0][1],
                "suggest_score_1": top[0][0],
                "suggest_epoch_model_base_top5": "; ".join(f"{name} ({score:.2f})" for score, name in top),
            }
        )
    if suggest_rows:
        (
            pd.DataFrame(suggest_rows)
            .drop_duplicates(subset=["source_id", "model_reported"], keep="first")
            .sort_values(["provider", "source_released", "model_reported"], kind="mergesort")
            .to_csv(args.outdir / "epoch_match_suggestions.csv", index=False)
        )

    # Same suggestions, but at the strategy-agnostic `model_global` level (usually fewer rows).
    global_unmatched = doc_model_global_epoch_matches[doc_model_global_epoch_matches["epoch_id_model_version_timewindow"].isna()].copy()
    global_suggest_rows: List[Dict[str, Any]] = []
    for _, row in global_unmatched.iterrows():
        model_base = _strip_paren_suffix(row["model_global"])
        tokens = set(_norm_key(model_base).split())
        if not tokens:
            continue
        scored: List[Tuple[float, str]] = []
        for _, er in epoch_bases.iterrows():
            score = _jaccard(tokens, er["tokens"])
            if score <= 0:
                continue
            scored.append((score, er["epoch_model_base"]))
        scored.sort(key=lambda t: (-t[0], t[1]))
        top = scored[:5]
        if not top:
            continue
        global_suggest_rows.append(
            {
                "source_id": row["source_id"],
                "provider": row["provider"],
                "source_released": row["source_released"],
                "model_global": row["model_global"],
                "suggest_epoch_model_base_1": top[0][1],
                "suggest_score_1": top[0][0],
                "suggest_epoch_model_base_top5": "; ".join(f"{name} ({score:.2f})" for score, name in top),
            }
        )
    if global_suggest_rows:
        (
            pd.DataFrame(global_suggest_rows)
            .drop_duplicates(subset=["source_id", "model_global"], keep="first")
            .sort_values(["provider", "source_released", "model_global"], kind="mergesort")
            .to_csv(args.outdir / "epoch_match_suggestions_global.csv", index=False)
        )

    # METR time horizons: map by exact override first, otherwise by base-name match.
    metr = df[(df["source_kind"] == "external") & (df["source_id"] == "metr_time_horizon_table")].copy()
    if not metr.empty:
        metr["metr_model_base"] = metr["model_reported"].map(_strip_paren_suffix)
        metr["metr_model_base_norm"] = metr["metr_model_base"].map(_norm_key)
        metr_models = metr[["model_reported", "metr_model_base_norm"]].drop_duplicates()

        metr_source_date = _parse_date(metr["source_released"].dropna().iloc[0]) if metr["source_released"].notna().any() else pd.NaT

        metr_match_rows: List[Dict[str, Any]] = []
        metr_matrix_rows: List[Dict[str, Any]] = []
        for _, dm in doc_models.iterrows():
            model_reported = _clean_str(dm["model_reported"])
            model_global = _clean_str(dm.get("model_global"))
            doc_date = dm["doc_date"]
            ov = overrides.get(_norm_key(model_reported), {})
            override_metr = _clean_str(ov.get("metr_model_reported"))

            if override_metr:
                matched = metr[metr["model_reported"] == override_metr].copy()
            else:
                base_norm = _norm_key(_strip_paren_suffix(model_reported))
                matched = metr[metr["metr_model_base_norm"] == base_norm].copy()

            if matched.empty:
                continue

            for metr_model in sorted(set(matched["model_reported"].tolist())):
                metr_match_rows.append(
                    {
                        "source_id": dm["source_id"],
                        "provider": dm["provider"],
                        "source_released": dm["source_released"],
                        "doc_date": dm["doc_date"],
                        "model_reported": model_reported,
                        "model_global": model_global,
                        "provider_model": bool(dm.get("provider_model")),
                        "metr_model_reported": metr_model,
                        "metr_available_by_doc_date": bool(pd.notna(doc_date) and pd.notna(metr_source_date) and doc_date >= metr_source_date),
                    }
                )

                reported = reported_bench_by_doc_model.get((_clean_str(dm["source_id"]), model_reported), set())
                for _, mr in matched[matched["model_reported"] == metr_model].iterrows():
                    metr_matrix_rows.append(
                        {
                            "source_id": dm["source_id"],
                            "provider": dm["provider"],
                            "source_released": dm["source_released"],
                            "doc_date": dm["doc_date"],
                            "model_reported": model_reported,
                            "model_global": model_global,
                            "provider_model": bool(dm.get("provider_model")),
                            "metr_model_reported": metr_model,
                            "metr_benchmark_canonical": mr["benchmark_canonical"],
                            "metr_value": mr["value"],
                            "metr_unit": mr["unit"],
                            "reported_in_doc": int(mr["benchmark_canonical"] in reported),
                        }
                    )

        global_metr_match_rows: List[Dict[str, Any]] = []
        global_metr_matrix_rows: List[Dict[str, Any]] = []
        for _, dm in doc_model_globals.iterrows():
            model_global = _clean_str(dm["model_global"])
            doc_date = dm["doc_date"]
            ov = overrides.get(_norm_key(model_global), {})
            override_metr = _clean_str(ov.get("metr_model_reported"))

            if override_metr:
                matched = metr[metr["model_reported"] == override_metr].copy()
            else:
                base_norm = _norm_key(_strip_paren_suffix(model_global))
                matched = metr[metr["metr_model_base_norm"] == base_norm].copy()

            if matched.empty:
                continue

            for metr_model in sorted(set(matched["model_reported"].tolist())):
                global_metr_match_rows.append(
                    {
                        "source_id": dm["source_id"],
                        "provider": dm["provider"],
                        "source_released": dm["source_released"],
                        "doc_date": dm["doc_date"],
                        "model_global": model_global,
                        "provider_model": bool(dm.get("provider_model")),
                        "metr_model_reported": metr_model,
                        "metr_available_by_doc_date": bool(pd.notna(doc_date) and pd.notna(metr_source_date) and doc_date >= metr_source_date),
                    }
                )

                reported = reported_bench_by_doc_model_global.get((_clean_str(dm["source_id"]), model_global), set())
                for _, mr in matched[matched["model_reported"] == metr_model].iterrows():
                    global_metr_matrix_rows.append(
                        {
                            "source_id": dm["source_id"],
                            "provider": dm["provider"],
                            "source_released": dm["source_released"],
                            "doc_date": dm["doc_date"],
                            "model_global": model_global,
                            "provider_model": bool(dm.get("provider_model")),
                            "metr_model_reported": metr_model,
                            "metr_benchmark_canonical": mr["benchmark_canonical"],
                            "metr_value": mr["value"],
                            "metr_unit": mr["unit"],
                            "reported_in_doc": int(mr["benchmark_canonical"] in reported),
                        }
                    )

        if metr_match_rows:
            pd.DataFrame(metr_match_rows).sort_values(
                ["provider", "doc_date", "source_id", "model_reported", "metr_model_reported"], kind="mergesort"
            ).to_csv(args.outdir / "doc_model_metr_matches.csv", index=False)
        if metr_matrix_rows:
            pd.DataFrame(metr_matrix_rows).sort_values(
                ["provider", "doc_date", "source_id", "model_reported", "metr_model_reported", "metr_benchmark_canonical"],
                kind="mergesort",
            ).to_csv(args.outdir / "doc_model_metr_matrix.csv", index=False)

        if global_metr_match_rows:
            pd.DataFrame(global_metr_match_rows).sort_values(
                ["provider", "doc_date", "source_id", "model_global", "metr_model_reported"], kind="mergesort"
            ).to_csv(args.outdir / "doc_model_global_metr_matches.csv", index=False)
        if global_metr_matrix_rows:
            pd.DataFrame(global_metr_matrix_rows).sort_values(
                ["provider", "doc_date", "source_id", "model_global", "metr_model_reported", "metr_benchmark_canonical"],
                kind="mergesort",
            ).to_csv(args.outdir / "doc_model_global_metr_matrix.csv", index=False)

    print(f"Wrote compilation outputs to {args.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
