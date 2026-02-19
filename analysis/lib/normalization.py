from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


_RE_MULTISPACE = re.compile(r"\s+")
_RE_PARENS = re.compile(r"\(([^)]*)\)")
_RE_NONWORD = re.compile(r"[^\w\s]+", flags=re.UNICODE)


_MISSING_SENTINELS = {"", "nan", "<na>", "none", "null"}

_BENCHMARK_KEY_ALIASES = {
    "needle in a haystack": "Needle in a Haystack",
    "openai research engineer interview": "OpenAI Research Engineer Interview",
    "openai research engineer interviews": "OpenAI Research Engineer Interview",
    "aider polyglot": "Aider Polyglot",
    "taubench retail": "TAU Bench Retail",
    "tau bench retail": "TAU Bench Retail",
    "taubench airline": "TAU Bench Airline",
    "tau bench airline": "TAU Bench Airline",
    "short horizon computational biology tasks": "Short Horizon Computational Biology Tasks",
    "race h": "RACE H",
    "prompt injection": "Prompt Injection",
    "personal data": "Personal Data",
    "personaldata": "Personal Data",
    "naturalquestions": "Natural Questions",
    "natural questions": "Natural Questions",
    "multilingual librispeech en us": "Multilingual LibriSpeech en US",
    "mtob kalamang english": "MTOB Kalamang English",
    "mtob english kalamang": "MTOB English Kalamang",
    "mbpp": "MBPP",
    "long form virology task 1": "Long Form Virology Task 1",
    "long form virology task 2": "Long Form Virology Task 2",
    "jailbreak augmented examples": "Jailbreak Augmented Examples",
    "instruction following": "Instruction Following",
    "ifeval strict prompt": "IFEval strict prompt",
    "if eval": "IFEval",
    "hendrycks math": "Hendrycks MATH",
    "gre writing": "GRE Writing",
    "gre verbal": "GRE Verbal",
    "gre quantitative": "GRE Quantitative",
    "multimodal refusal evaluation": "Multimodal Refusal Evaluation",
    "multimodal refusal evaluations": "Multimodal Refusal Evaluation",
    "refusal evaluation": "Refusal Evaluation",
    "standard refusal evaluation": "Refusal Evaluation",
    "disallowed content": "Disallowed Content",
    "standard disallowed content evaluation": "Disallowed Content",
    "biorisk tooling eval": "Biorisk Tooling Evaluation",
    "biorisk tooling evaluation": "Biorisk Tooling Evaluation",
    "challenge red teaming": "Challenge Red Teaming",
    "challenge red teaming evaluation": "Challenge Red Teaming",
    "task preference": "Task Preference",
    "task preference evaluation": "Task Preference",
    "agentic coding": "Agentic Coding",
    "agentic coding evaluation": "Agentic Coding",
    "arc agi 2": "ARC AGI 2",
    "arc agi 2 verified": "ARC AGI 2",
    "bbq": "BBQ",
    "bbq evaluation": "BBQ",
    "non harmful task preference": "Non-harmful Task Preference",
    "non harmful tasks preference": "Non-harmful Task Preference",
    "automated behavioral audit": "Automated Behavioral Audit",
    "automated behavioral audits": "Automated Behavioral Audit",
    "benign request evaluation": "Benign Request Evaluation",
    "benign request evaluations": "Benign Request Evaluation",
    "truthfulqa mc": "TruthfulQA MC",
    "truthfulqa mc1": "TruthfulQA MC",
    "synthetic chatgpt prompts cot deception monitoring": "Synthetic ChatGPT Prompts Deception Monitoring",
    "synthetic chatgpt prompts deception monitoring": "Synthetic ChatGPT Prompts Deception Monitoring",
    "side by side preference rates vs gemini 1 0 ultra": "Side-by-side preference vs Gemini 1.0 Ultra",
    "side by side preference vs gemini 1 0 ultra": "Side-by-side preference vs Gemini 1.0 Ultra",
    "prompt injection evaluation": "Prompt Injection Evaluation",
    "prompt injection evaluation set": "Prompt Injection Evaluation",
}

_BENCHMARK_KEY_DROP = {
    "unknown benchmark",
    "overall",
    "overall benchmark",
    "overall benchmarks",
    "overall performance",
    "overall results",
    "overall score",
}

_BENCHMARK_KEY_DROP_PREFIXES = (
    "overall benchmark",
    "overall benchmarks",
    "overall performance",
    "overall results",
    "overall score",
)


def _is_missing_scalar(value: object) -> bool:
    if value is None:
        return True
    try:
        text = str(value).strip().lower()
    except Exception:
        return False
    return text in _MISSING_SENTINELS


def _normalize_whitespace(text: str) -> str:
    return _RE_MULTISPACE.sub(" ", text).strip()


def _strip_parentheticals(
    text: str, *, drop_if_contains: tuple[str, ...] = ()
) -> str:
    if not drop_if_contains:
        return text

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        inner_norm = inner.strip().lower()
        if any(token in inner_norm for token in drop_if_contains):
            return ""
        return match.group(0)

    return _RE_PARENS.sub(_replace, text)


def normalize_benchmark_key(benchmark_key: Optional[str]) -> Optional[str]:
    """Normalize join keys by removing punctuation-only differences.

    This keeps the token content (e.g., "GPQA (Diamond)" -> "GPQA Diamond") while
    preserving meaningful variants.
    """

    if _is_missing_scalar(benchmark_key):
        return None

    text = str(benchmark_key).strip()
    if not text:
        return None

    text = _RE_NONWORD.sub(" ", text)
    text = text.replace("_", " ")
    text = _normalize_whitespace(text)
    if not text:
        return None

    key_casefold = text.casefold()
    if key_casefold in _BENCHMARK_KEY_DROP or any(
        key_casefold.startswith(prefix) for prefix in _BENCHMARK_KEY_DROP_PREFIXES
    ):
        return None

    alias = _BENCHMARK_KEY_ALIASES.get(key_casefold)
    if alias:
        return alias
    return text


_ELICITATION_PATTERNS = (
    # Shots
    r"\b\d+\s*[- ]?\s*shot\b",
    r"\bfew\s*[- ]?\s*shot\b",
    r"\bzero\s*[- ]?\s*shot\b",
    r"\bone\s*[- ]?\s*shot\b",
    r"\btwo\s*[- ]?\s*shot\b",
    r"\bthree\s*[- ]?\s*shot\b",
    r"\bfive\s*[- ]?\s*shot\b",
    # Chain-of-thought / reasoning style
    r"\bco\s*t\b",
    r"\bchain\s*of\s*thought\b",
    r"\bscratchpad\b",
    r"\bself\s*consistency\b",
)

_FORMAT_PATTERNS = (
    r"\baccuracy\b",
    r"\bacc\b",
    r"\bavg\b",
    r"\baverage\b",
    r"\bmean\b",
)


def row_label_core(row_label: Optional[str]) -> Optional[str]:
    """Normalize row labels by stripping elicitation + generic formatting tokens.

    Intended semantics:
    - Treat (∅, 5-shot, 0-shot CoT, etc.) as equivalent.
    - Keep substantive distinctions like metric names (F1/EM/pass@k), dataset splits,
      languages, subdomains, etc.
    """

    if _is_missing_scalar(row_label):
        return None

    label = str(row_label).strip()
    if not label:
        return None

    label_norm = label
    label_norm = label_norm.replace("|", " ")
    label_norm = label_norm.replace("/", " ")
    label_norm = label_norm.replace("\\", " ")
    label_norm = label_norm.replace("•", " ")
    label_norm = _normalize_whitespace(label_norm)
    label_norm = label_norm.lower()

    for pattern in _ELICITATION_PATTERNS:
        label_norm = re.sub(pattern, " ", label_norm, flags=re.IGNORECASE)
    for pattern in _FORMAT_PATTERNS:
        label_norm = re.sub(pattern, " ", label_norm, flags=re.IGNORECASE)

    label_norm = _normalize_whitespace(label_norm)
    return label_norm or None


_BENCHMARK_DROP_PARENS_IF_CONTAINS = (
    "figure",
    "fig.",
    "fig ",
    "headline",
    "caption",
    "table",
    "appendix",
    "see ",
)


def benchmark_join(benchmark_canonical: Optional[str]) -> Optional[str]:
    """Create an analysis-time join key for benchmark identity.

    Intended semantics:
    - Keep true benchmark variants distinct (e.g., MMLU vs MMLU-Pro vs MMLU-Redux).
    - Strip strategy/formatting baked into the benchmark string (e.g. "MMLU 3-shot accuracy").
    - Strip parentheticals that are provenance-only (e.g., "(Figure 5)", "(headline)").
    """

    if _is_missing_scalar(benchmark_canonical):
        return None

    name = str(benchmark_canonical).strip()
    if not name:
        return None

    name = _strip_parentheticals(name, drop_if_contains=_BENCHMARK_DROP_PARENS_IF_CONTAINS)
    name = name.replace("|", " ")
    name = _normalize_whitespace(name)

    for pattern in _ELICITATION_PATTERNS:
        name = re.sub(pattern, " ", name, flags=re.IGNORECASE)
    for pattern in _FORMAT_PATTERNS:
        name = re.sub(pattern, " ", name, flags=re.IGNORECASE)

    name = _normalize_whitespace(name)
    return name or None


def normalize_score(value: float, unit: Optional[str]) -> float:
    """Normalize score units into a mostly comparable numeric scale.

    - If unit is '%', convert 0-100 to 0-1.
    - Otherwise return as-is.
    """

    if unit is None:
        return float(value)
    if str(unit).strip() == "%":
        return float(value) / 100.0
    return float(value)


def rescale_percent_like_benchmarks(
    df,
    *,
    value_col: str = "value_norm",
    bench_col: str = "benchmark_join",
    high_threshold: float = 2.0,
    max_percent_value: float = 100.0,
):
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
        if not mask.any():
            continue
        idx = sub.index[mask]
        out.loc[idx, value_col] = out.loc[idx, value_col] / 100.0
    return out


@dataclass(frozen=True)
class MeasurementKey:
    benchmark_join: str
    row_label_core: Optional[str]
    unit: Optional[str]


def normalize_epoch_model_version(model_version: Optional[str]) -> Optional[str]:
    """Normalize Epoch model version IDs for analysis-time joins.

    Epoch data sometimes includes wrapper prefixes like "chutes/" for the same
    underlying model version. We strip only the known wrapper prefixes (not
    arbitrary org/model slashes like "Qwen/...").
    """

    if _is_missing_scalar(model_version):
        return None

    text = str(model_version).strip()
    if not text:
        return None

    if text.startswith("chutes/"):
        text = text[len("chutes/") :]

    return text or None
