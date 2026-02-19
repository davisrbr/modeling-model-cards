# Modeling model cards

This project quantitatively studies system cards (also called model cards). We do this by parsing the evaluations discussed in these documents and then attempting to predict external / held out capabilities (namely Epoch ECI and METR horizons) from these documents. This allows us to make claims about the usefulness of system cards, as well as  

The main write-up describing the pipeline for building our dataset of system card evaluations and our analysis pipeline is in [model_generated_report.md](analysis/model_generated_report.md).

## Public Workflows

### 1) Build dataset with LLM parsing + normalization + joins

```bash
uv run --python .venv/bin/python python pipelines/run_llm_data_pipeline.py --llm-model gemini-2.5-pro
```

This runs, in order:

1. `scripts/collect_benchmarks.py` (LLM parsing)
2. `scripts/llm_normalize_records.py`
3. `scripts/llm_join_benchmarks.py`
4. `scripts/compile_reporting_matrix.py`

`collect_benchmarks.py` runs in strict mode from this pipeline (`--strict-source-failures`) and writes a per-source parsing manifest to `data/processed/llm_flash_full/parse_manifest.csv`.

Key outputs:

- `data/processed/llm_flash_full/benchmark_records.csv`
- `data/processed/llm_flash_full/benchmark_records_llm_normalized.csv`
- `data/processed/llm_flash_full/benchmark_records_llm_joined.csv`
- `data/processed/analysis/doc_model_measurements_reported.csv`

### 2) Run core analysis (standard ECI + METR predictions/CIs)

```bash
uv run --python .venv/bin/python python pipelines/run_core_analysis.py --n-boot 200
```

This runs, in order:

1. `analysis/run_overlap_uncertainty.py`
2. `analysis/run_eci_prediction_uncertainty.py`
3. `analysis/run_metr_horizon_uncertainty.py`
4. `analysis/run_bias_qc.py`
5. `analysis/make_plots.py`

Key outputs:

- `data/processed/analysis_results/eci_prediction_uncertainty/`
- `data/processed/analysis_results/metr_horizon_uncertainty/`
- `data/processed/analysis_results/bias_qc/`
- `data/processed/analysis_results/figures/`

## Released Datasets (ML-oriented overview)

The dataset in this repo is built from a large collection of model cards, system cards, technical reports, and release announcements. We use Gemini/OpenAI-capable LLM parsing to extract tables and figures into structured benchmark rows, then run normalization/join steps so the rows are comparable across sources.

For the committed release artifact in `data/processed/llm_flash_full/benchmark_records.csv`, extraction method tags are `llm_gemini_3_pro_*`, indicating a Gemini 3 Pro parsing run for the table/figure extraction stage.
The artifact stores this run-family tag directly in-row; it does not separately persist an API endpoint slug beyond the encoded method label.

For a formal schema and usage notes, see `DATASET_CARD.md`.

In plain terms:

- The raw extracted rows are noisy and provider-specific (different benchmark names, metric labels, and units).
- We normalize names/units and map semantically similar benchmark mentions into a shared identity space.
- This makes the resulting tables much closer to a standard ML benchmark matrix, while keeping provenance so rows can still be traced back to their source document.

Examples of normalization/join behavior:

- score units are standardized (for example, percentages are converted to fractions where appropriate);
- naming variants that refer to the same benchmark family are aligned to a shared key;
- benchmark setup variants that are meaningfully different can still remain distinct.

### Main files

Row-level parsed/normalized data:

- `data/processed/llm_flash_full/benchmark_records.csv`
  - direct LLM extraction output (row-level benchmark evidence with provenance)
- `data/processed/llm_flash_full/benchmark_records_llm_normalized.csv`
  - normalized names and cleaned fields
- `data/processed/llm_flash_full/benchmark_records_llm_joined.csv`
  - benchmark identity joins into a shared key space
- `data/processed/llm_flash_full/benchmark_join_llm_map.csv`
  - join map emitted by the LLM join stage (useful for auditing entity resolution decisions)

Analysis-ready modeling tables:

- `data/processed/analysis/doc_models.csv`
  - document-model inventory
- `data/processed/analysis/doc_model_measurements_reported.csv`
  - document-model-benchmark evidence table used for most analysis
- `data/processed/analysis/doc_model_global_epoch_matches.csv`
  - model crosswalk to Epoch IDs (for ECI analyses)
- `data/processed/analysis/doc_model_global_metr_matches.csv`
  - model crosswalk to METR IDs (for METR horizon analyses)

Final analysis outputs (tables/figures):

- `data/processed/analysis_results/`

## Environment

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Or with `uv`:

```bash
uv pip install -r requirements.txt
```

If using Gemini/OpenAI-backed parsing/joining, set API keys as needed:

- `GEMINI_API_KEY` (or `GOOGLE_API_KEY`)
- `OPENAI_API_KEY` (only if using OpenAI model variants)

## Notes

- `analysis/run_all.py` is kept as a compatibility wrapper and now delegates to `pipelines/run_core_analysis.py`.
- This repo is intentionally organized around the two workflows above; one-off debug/inspection shell scripts were removed for public clarity.
