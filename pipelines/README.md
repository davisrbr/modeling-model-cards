# Public Pipelines

This folder contains the two top-level workflows used for public reproduction.

## 1) LLM ingestion + normalization + joins

```bash
python pipelines/run_llm_data_pipeline.py --llm-model gemini-2.5-pro
```

This runs:

1. `scripts/collect_benchmarks.py` (LLM parser)
2. `scripts/llm_normalize_records.py`
3. `scripts/llm_join_benchmarks.py`
4. `scripts/compile_reporting_matrix.py`

The parser step runs with strict source failure checks and writes `parse_manifest.csv` in the configured output directory.

## 2) Core analysis (ECI + METR + CIs + plots)

```bash
python pipelines/run_core_analysis.py --n-boot 200
```

This runs:

1. `analysis/run_overlap_uncertainty.py`
2. `analysis/run_eci_prediction_uncertainty.py`
3. `analysis/run_metr_horizon_uncertainty.py`
4. `analysis/run_bias_qc.py`
5. `analysis/make_plots.py`
