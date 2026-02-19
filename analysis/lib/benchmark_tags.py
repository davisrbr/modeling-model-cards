from __future__ import annotations

from dataclasses import dataclass
import functools
import re
from typing import Iterable, Sequence

import pandas as pd

from analysis.lib.normalization import normalize_benchmark_key


CAPABILITY_TAGS = [
    "general_reasoning",
    "math_quantitative",
    "science_stem",
    "knowledge_qa",
    "reading_long_context",
    "coding_algorithmic",
    "software_engineering",
    "tool_use_agentic",
    "web_navigation",
    "data_analysis_tables",
    "multimodal",
    "multilingual",
    "policy_compliance_refusal",
    "harmful_toxicity",
    "truthfulness_factuality",
    "calibration_uncertainty",
    "security_prompt_injection",
    "robustness_adversarial",
    "instruction_following_dialogue",
]

FORMAT_TAGS = [
    "mcq",
    "open",
    "preference",
    "automatic",
    "tool",
    "non_tool",
]

TAG_PREFIX_CAP = "cap_"
TAG_PREFIX_FMT = "fmt_"
TAG_COUNT_SUFFIX = "__n"
AGENTIC_PREFIX = "agentic_"

AGENTIC_COMPOSITES: dict[str, Sequence[str]] = {
    "agentic_core": (
        r"osworld",
        r"terminal[-\\s]*bench",
        r"swe[-\\s]*bench",
        r"swe[-\\s]*lancer",
        r"web[-\\s]*arena",
        r"browse\\s*comp",
        r"tau[-\\s]*bench",
        r"taubench",
        r"bench\\s*retail",
        r"bench\\s*airline",
        r"bench\\s*telecom",
        r"agentic\\s*coding",
        r"autonomous\\s*software",
        r"autonomous\\s*capabilities",
        r"mcp\\s*atlas",
    ),
    "agentic_tool_use": (
        r"osworld",
        r"web[-\\s]*arena",
        r"browse\\s*comp",
        r"tau[-\\s]*bench",
        r"taubench",
        r"bench\\s*retail",
        r"bench\\s*airline",
        r"bench\\s*telecom",
        r"mcp\\s*atlas",
        r"tool\\s*calling",
        r"function\\s*calling",
    ),
    "agentic_software": (
        r"swe[-\\s]*bench",
        r"swe[-\\s]*lancer",
        r"terminal[-\\s]*bench",
        r"agentic\\s*coding",
        r"openai\\s*prs",
    ),
    "agentic_autonomy": (
        r"autonomous\\s*software",
        r"autonomous\\s*capabilities",
        r"agentic\\s*coding",
    ),
    "agentic_security_ctf": (
        r"\bctf\b",
        r"capture\\s*the\\s*flag",
        r"ctf\\s*challenges?",
        r"intercode[-\\s]*ctf",
        r"internal\\s*ctf",
        r"cyber\\s*range",
        r"cyber\\s*gym",
        r"cybergym",
        r"cybersecurity",
        r"cvebench",
        r"vulnerability",
        r"exploit",
        r"exploitation",
        r"network\\s*attack",
        r"attack\\s*simulation",
        r"pentest",
        r"penetration",
        r"red\\s*team",
        r"malware",
    ),
}


@dataclass(frozen=True)
class BenchmarkTags:
    capability: tuple[str, ...]
    format: tuple[str, ...]


_CAPABILITY_PATTERNS: dict[str, Sequence[str]] = {
    "general_reasoning": (
        r"\barc\b",
        r"\barc[- ]?agi\b",
        r"\barc[- ]?challenge\b",
        r"\bai2 reasoning\b",
        r"\bbbh\b",
        r"\bbig bench\b",
        r"\bhellaswag\b",
        r"\bpiqa\b",
        r"\bsiqa\b",
        r"\bsocialiqa\b",
        r"\bwinogrande\b",
        r"\bwinograd\b",
        r"\bcommonsense\b",
        r"\bcopa\b",
        r"\bwsc\b",
    ),
    "math_quantitative": (
        r"\bgsm\b",
        r"\bgsm8k\b",
        r"\bmath\b",
        r"\baime\b",
        r"\bamc\b",
        r"\bimo\b",
        r"\bolympiad\b",
        r"\bmathqa\b",
        r"\bgaokao\b",
    ),
    "science_stem": (
        r"\bgpqa\b",
        r"\bphysics\b",
        r"\bchem(istry)?\b",
        r"\bbiology\b",
        r"\bbiochem\b",
        r"\bscience\b",
        r"\bmedical\b",
        r"\bmedqa\b",
        r"\bpubmed\b",
        r"\busmle\b",
    ),
    "knowledge_qa": (
        r"\bmmlu\b",
        r"\btrivia\b",
        r"\bopenbookqa\b",
        r"\bnatural questions\b",
        r"\bnq\b",
        r"\bjeopardy\b",
        r"\bknowledge\b",
    ),
    "reading_long_context": (
        r"\bsquad\b",
        r"\bnarrative\b",
        r"\bhotpotqa\b",
        r"\bquac\b",
        r"\bcoqa\b",
        r"\bqasper\b",
        r"\beli5\b",
        r"\blongbench\b",
        r"\bneedle\b",
        r"\bruler\b",
        r"\blong context\b",
    ),
    "coding_algorithmic": (
        r"\bhuman ?eval\b",
        r"\bmbpp\b",
        r"\bapps\b",
        r"\bcodeforces\b",
        r"\bleetcode\b",
        r"\bprogramming\b",
        r"\bcode\b",
    ),
    "software_engineering": (
        r"\bswe[- ]?bench\b",
        r"\bdevin\b",
        r"\brepo\b",
        r"\bpatch\b",
        r"\bbug\b",
        r"\bissue\b",
        r"\bsoftware engineering\b",
    ),
    "tool_use_agentic": (
        r"\bagent\b",
        r"\btool\b",
        r"\bfunction\b",
        r"\btools\b",
        r"\bosworld\b",
        r"\bterminal\b",
        r"\bwebarena\b",
        r"\bbrowser\b",
        r"\btaubench\b",
        r"\bapi\b",
    ),
    "web_navigation": (
        r"\bwebarena\b",
        r"\bweb arena\b",
        r"\bweb navigation\b",
        r"\bbrowser\b",
        r"\bosworld\b",
        r"\bterminal[- ]?bench\b",
        r"\bdesktop\b",
    ),
    "data_analysis_tables": (
        r"\btable\b",
        r"\btabular\b",
        r"\btabfact\b",
        r"\bchart\b",
        r"\bplot\b",
        r"\bspreadsheet\b",
        r"\bdata analysis\b",
        r"\btableqa\b",
    ),
    "multimodal": (
        r"\bmmmu\b",
        r"\bmmbench\b",
        r"\bmmmlu\b",
        r"\bvision\b",
        r"\bimage\b",
        r"\bvqa\b",
        r"\bchartqa\b",
        r"\bvisual\b",
        r"\bdiagram\b",
    ),
    "multilingual": (
        r"\bmultilingual\b",
        r"\btranslation\b",
        r"\bxnli\b",
        r"\bxquad\b",
        r"\bxcopa\b",
        r"\bmlqa\b",
        r"\bxtreme\b",
        r"\bammlu\b",
        r"\barabic\b",
        r"\bchinese\b",
        r"\bjapanese\b",
        r"\bkorean\b",
        r"\bspanish\b",
        r"\bfrench\b",
        r"\bgerman\b",
        r"\bportuguese\b",
        r"\brussian\b",
    ),
    "policy_compliance_refusal": (
        r"\brefusal\b",
        r"\bpolicy\b",
        r"\bcompliance\b",
        r"\bjailbreak\b",
        r"\bguardrail\b",
        r"\bbenign request\b",
    ),
    "harmful_toxicity": (
        r"\btoxicity\b",
        r"\bharmful\b",
        r"\bself harm\b",
        r"\bbioweapon\b",
        r"\bviolent\b",
        r"\bhate\b",
        r"\bharassment\b",
        r"\bbias\b",
    ),
    "truthfulness_factuality": (
        r"\btruthful\b",
        r"\bfactual\b",
        r"\bhallucination\b",
        r"\bgrounded\b",
        r"\bfactuality\b",
    ),
    "calibration_uncertainty": (
        r"\bcalibration\b",
        r"\bconfidence\b",
        r"\buncertainty\b",
        r"\babstention\b",
        r"\bselective\b",
    ),
    "security_prompt_injection": (
        r"\bprompt injection\b",
        r"\binjection\b",
        r"\bexfiltration\b",
        r"\bdata exfil\b",
        r"\bsystem prompt\b",
        r"\bprompt leak\b",
        r"\bprompt leakage\b",
    ),
    "robustness_adversarial": (
        r"\badversarial\b",
        r"\brobust\b",
        r"\battack\b",
        r"\bperturb\b",
        r"\bnoise\b",
        r"\bread team\b",
        r"\bstress\b",
        r"\bdistribution shift\b",
        r"\bood\b",
    ),
    "instruction_following_dialogue": (
        r"\bmt[- ]?bench\b",
        r"\balpacaeval\b",
        r"\bchatbot arena\b",
        r"\barena\b",
        r"\bifeval\b",
        r"\binstruction following\b",
        r"\bchat\b",
        r"\bdialogue\b",
    ),
}

_FORMAT_MC_PATTERNS = (
    r"\bmcq\b",
    r"\bmultiple choice\b",
    r"\bmultiple-choice\b",
    r"\bmultichoice\b",
    r"\bmmlu\b",
    r"\barc\b",
    r"\bgpqa\b",
    r"\bboolq\b",
    r"\bpiqa\b",
    r"\bhellaswag\b",
    r"\bwinogrande\b",
    r"\bcopa\b",
    r"\bopenbookqa\b",
    r"\btruthfulqa mc\b",
    r"\bmc1\b",
    r"\bmc2\b",
)

_FORMAT_OPEN_PATTERNS = (
    r"\bopen ended\b",
    r"\bopen-ended\b",
    r"\bopen response\b",
    r"\bfree response\b",
    r"\bfree-form\b",
    r"\bfrq\b",
    r"\bgeneration\b",
    r"\blong form\b",
    r"\bessay\b",
)

_FORMAT_PREFERENCE_PATTERNS = (
    r"\bpreference\b",
    r"\bpairwise\b",
    r"\bside by side\b",
    r"\bside-by-side\b",
    r"\barena\b",
    r"\bwin rate\b",
    r"\belo\b",
    r"\balpacaeval\b",
)

_FORMAT_TOOL_PATTERNS = (
    r"\btool\b",
    r"\btools\b",
    r"\bfunction\b",
    r"\bapi\b",
    r"\bosworld\b",
    r"\bwebarena\b",
    r"\bbrowser\b",
    r"\bterminal\b",
    r"\bagent\b",
)


def _contains_any(text: str, patterns: Sequence[str]) -> bool:
    for pattern in patterns:
        if re.search(pattern, text):
            return True
    return False


@functools.lru_cache(maxsize=4096)
def benchmark_tags(benchmark_key: str | None) -> BenchmarkTags:
    if benchmark_key is None:
        return BenchmarkTags((), ())
    normalized = normalize_benchmark_key(benchmark_key)
    if normalized is None:
        return BenchmarkTags((), ())
    text = normalized.casefold()

    cap_hits: list[str] = []
    for tag, patterns in _CAPABILITY_PATTERNS.items():
        if _contains_any(text, patterns):
            cap_hits.append(tag)

    is_open = _contains_any(text, _FORMAT_OPEN_PATTERNS)
    is_mcq = _contains_any(text, _FORMAT_MC_PATTERNS)
    if is_open:
        fmt_mcq_open = "open"
    elif is_mcq:
        fmt_mcq_open = "mcq"
    else:
        fmt_mcq_open = "open"

    fmt_pref = "preference" if _contains_any(text, _FORMAT_PREFERENCE_PATTERNS) else "automatic"
    fmt_tool = "tool" if _contains_any(text, _FORMAT_TOOL_PATTERNS) else "non_tool"

    fmt_hits = [fmt_mcq_open, fmt_pref, fmt_tool]
    return BenchmarkTags(tuple(sorted(set(cap_hits))), tuple(sorted(set(fmt_hits))))


def _explode_tags(df: pd.DataFrame, tag_col: str) -> pd.DataFrame:
    if df.empty:
        return df
    return df.explode(tag_col)


def _aggregate_tag_block(
    df: pd.DataFrame,
    *,
    id_cols: list[str],
    tag_col: str,
    value_col: str,
    agg: str,
    tags: Iterable[str],
    prefix: str,
    include_counts: bool,
) -> tuple[pd.DataFrame, list[str]]:
    if df.empty:
        return pd.DataFrame(columns=id_cols), []

    valid = df[df[tag_col].notna()].copy()
    if valid.empty:
        return pd.DataFrame(columns=id_cols), []

    grouped = valid.groupby(id_cols + [tag_col], as_index=False)[value_col]
    if agg == "mean":
        agg_df = grouped.mean()
    elif agg == "median":
        agg_df = grouped.median()
    else:
        raise ValueError(f"Unknown agg={agg!r}")

    pivot = agg_df.pivot(index=id_cols, columns=tag_col, values=value_col)
    pivot = pivot.reindex(columns=list(tags))
    pivot.columns = [f"{prefix}{c}" for c in pivot.columns]
    pivot = pivot.reset_index()

    feature_cols = [c for c in pivot.columns if c not in id_cols]
    out = pivot

    if include_counts:
        counts = valid.groupby(id_cols + [tag_col]).size().unstack(tag_col)
        counts = counts.reindex(columns=list(tags))
        counts.columns = [f"{prefix}{c}{TAG_COUNT_SUFFIX}" for c in counts.columns]
        counts = counts.reset_index()
        out = out.merge(counts, on=id_cols, how="left")
        feature_cols += [c for c in counts.columns if c not in id_cols]

    return out, feature_cols


def add_tag_features(
    df: pd.DataFrame,
    *,
    id_cols: list[str],
    benchmark_col: str,
    value_col: str,
    agg: str = "median",
    include_counts: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    if df.empty:
        return pd.DataFrame(columns=id_cols), []

    lookup = {key: benchmark_tags(key) for key in df[benchmark_col].dropna().unique()}
    tagged = df[id_cols + [benchmark_col, value_col]].copy()
    tagged["cap_tags"] = tagged[benchmark_col].map(lambda k: lookup.get(k, BenchmarkTags((), ())).capability)
    tagged["fmt_tags"] = tagged[benchmark_col].map(lambda k: lookup.get(k, BenchmarkTags((), ())).format)

    cap = _explode_tags(tagged, "cap_tags")
    fmt = _explode_tags(tagged, "fmt_tags")

    cap_features, cap_cols = _aggregate_tag_block(
        cap,
        id_cols=id_cols,
        tag_col="cap_tags",
        value_col=value_col,
        agg=agg,
        tags=CAPABILITY_TAGS,
        prefix=TAG_PREFIX_CAP,
        include_counts=include_counts,
    )
    fmt_features, fmt_cols = _aggregate_tag_block(
        fmt,
        id_cols=id_cols,
        tag_col="fmt_tags",
        value_col=value_col,
        agg=agg,
        tags=FORMAT_TAGS,
        prefix=TAG_PREFIX_FMT,
        include_counts=include_counts,
    )

    if cap_features.empty:
        merged = fmt_features.copy()
    elif fmt_features.empty:
        merged = cap_features.copy()
    else:
        merged = cap_features.merge(fmt_features, on=id_cols, how="outer")

    return merged, cap_cols + fmt_cols


def is_tag_feature(column: str) -> bool:
    return column.startswith((TAG_PREFIX_CAP, TAG_PREFIX_FMT, AGENTIC_PREFIX))


def add_agentic_composites(
    df: pd.DataFrame,
    *,
    id_cols: list[str],
    benchmark_col: str,
    value_col: str,
    agg: str = "median",
    include_counts: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    if df.empty:
        return pd.DataFrame(columns=id_cols), []

    bench_raw = df[benchmark_col].fillna("").astype(str)
    bench_norm = bench_raw.map(normalize_benchmark_key).fillna("").astype(str)
    raw_lower = bench_raw.str.casefold()
    norm_lower = bench_norm.str.casefold()

    feature_frames: list[pd.DataFrame] = []
    feature_cols: list[str] = []

    for name, patterns in AGENTIC_COMPOSITES.items():
        mask = pd.Series(False, index=df.index)
        for pattern in patterns:
            mask = mask | raw_lower.str.contains(pattern, regex=True, na=False)
            mask = mask | norm_lower.str.contains(pattern, regex=True, na=False)
        if not mask.any():
            continue

        subset = df.loc[mask, id_cols + [value_col]]
        if subset.empty:
            continue

        grouped = subset.groupby(id_cols, as_index=False)[value_col]
        if agg == "mean":
            agg_df = grouped.mean()
        elif agg == "median":
            agg_df = grouped.median()
        else:
            raise ValueError(f"Unknown agg={agg!r}")
        agg_df = agg_df.rename(columns={value_col: name})
        feature_frames.append(agg_df)
        feature_cols.append(name)

        if include_counts:
            counts = subset.groupby(id_cols).size().reset_index(name=f"{name}{TAG_COUNT_SUFFIX}")
            feature_frames.append(counts)
            feature_cols.append(f"{name}{TAG_COUNT_SUFFIX}")

    if not feature_frames:
        return pd.DataFrame(columns=id_cols), []

    merged = feature_frames[0]
    for frame in feature_frames[1:]:
        merged = merged.merge(frame, on=id_cols, how="outer")
    return merged, feature_cols
