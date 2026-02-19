from analysis.lib.normalization import normalize_benchmark_key


_ECI_BENCHMARKS_RAW = [
    # internal_evaluations
    "FrontierMath Tiers 1-3",
    "FrontierMath Tier 4",
    "GPQA Diamond",
    "MATH Level 5",
    "OTIS Mock AIME2024-2025",
    "SimpleQA Verified",
    # external_benchmark_leaderboards
    "Aider Polyglot",
    "BALROG",
    "DeepResearch Bench",
    "Fiction.liveBench",
    "GeoBench",
    "GSO",
    "SimpleBench",
    "SWE-Bench (Bash Only)",
    "Terminal-Bench",
    "VPCT",
    "WeirdML V2",
    # developer_reported_scores
    "ANLI",
    "ARC AI2",
    "ARC-AGI",
    "BIG-Bench Hard",
    "CADEval",
    "Cybench",
    "GSM8K",
    "HellaSwag",
    "LAMBADA",
    "Lech Mazur Writing",
    "LiveBench",
    "MMLU",
    "OpenBookQA",
    "OSWorld",
    "PIQA",
    "ScienceQA",
    "SuperGLUE",
    "TriviaQA",
    "Video MME",
    "WinoGrande",
]

_norm = normalize_benchmark_key
ECI_BENCHMARKS = []
for bench in _ECI_BENCHMARKS_RAW:
    normed = _norm(bench)
    if normed and normed not in ECI_BENCHMARKS:
        ECI_BENCHMARKS.append(normed)
