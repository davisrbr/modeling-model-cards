# Dataset Card: Model Release Benchmark Evidence

## What this dataset is

This dataset is a collection of evaluations and benchmarks built from frontier provider (OpenAI, Anthropic, GDM, DeepSeek, Qwen) system cards, model cards, technical reports, and release announcements. We also include some external benchmark reference tables used for comparison/additional analysis.

The goal is to provide a reproducible, analysis-ready benchmark matrix for questions like:

- how release-document evidence aligns with external capability targets;
- which benchmark families are shared across providers;
- how predictive release-document benchmark evidence is for downstream external evaluations.

## How it was built (high-level)

1. **Source collection**
   - Release-document source lists are maintained in `sources/announcements.yml`.
   - External references are maintained in `sources/external.yml`.
   - Raw files are cached in `data/raw/`.

2. **LLM extraction**
   - The released row-level artifact was parsed with Gemini. In `benchmark_records.csv`, extraction tags are `llm_gemini_3_pro_*`, which identify the parsing run family used for table/figure extraction.
   - The dataset preserves this run-family label in each row; it does not carry a separate API endpoint slug beyond the extraction method tag.
   - Output rows keep provenance (document ID, model mention, benchmark string, row/metric context, numeric value, units, and extraction metadata).

3. **LLM normalization and entity resolution**
   - A normalization pass canonicalizes model/benchmark naming variants and related fields.
   - A join pass maps benchmark mentions into a shared identity space so cross-document comparisons are possible.

4. **Compilation to analysis-ready tables**
   - Row-level evidence is compiled into document-model inventories, benchmark evidence tables, and crosswalks to external target IDs (Epoch ECI and METR).

## Released files

### A) Parsed/normalized/joined row-level evidence

- `data/processed/llm_flash_full/benchmark_records.csv`
  - Row unit: one extracted benchmark mention.
  - Key columns: `source_id`, `provider`, `model_reported`, `benchmark`, `row_label`, `value`, `unit`, `extraction_method`.
  - Current artifact provenance columns include: `llm_metric`, `llm_elicitation_type`, `llm_elicitation_shots`, `llm_table_ref`, `llm_notes`, `llm_chunk_id`.
  - Newer parser runs additionally emit explicit parser-run provenance fields such as `llm_provider`, `llm_model`, `llm_evidence_snippet`, `llm_parse_salvaged`, `llm_parse_cache_fingerprint`, and `llm_parse_errors`.

- `data/processed/llm_flash_full/benchmark_records_llm_normalized.csv`
  - Row unit: one extracted mention after normalization.
  - Adds normalized columns such as: `model_reported_llm`, `benchmark_llm`, `row_label_llm`.

- `data/processed/llm_flash_full/benchmark_records_llm_joined.csv`
  - Row unit: one normalized mention with benchmark join keys.
  - Key join columns: `benchmark_join_llm_dataset`, `benchmark_join_llm_eval`.

- `data/processed/llm_flash_full/benchmark_join_llm_map.csv`
  - Row unit: one join mapping decision used by the LLM join stage.

### B) Analysis-ready modeling tables

- `data/processed/analysis/doc_models.csv`
  - Row unit: one `(document, model)` pair.
  - Key columns: `source_id`, `doc_date`, `model_global`, `provider_model`.

- `data/processed/analysis/doc_model_measurements_reported.csv`
  - Row unit: one `(document, model, benchmark)` evidence row.
  - Key columns: `source_id`, `model_global`, `benchmark_canonical`, `benchmark_join_key`, `provider_model`.

- `data/processed/analysis/doc_model_global_epoch_matches.csv`
  - Row unit: one `(document, model)` to Epoch-ID matching result.
  - Includes time-window/full matching outputs and methods.

- `data/processed/analysis/doc_model_global_metr_matches.csv`
  - Row unit: one `(document, model)` to METR-ID matching result.

## Canonical file conventions

- The canonical joined row-level file is:
  - `data/processed/llm_flash_full/benchmark_records_llm_joined.csv`
- A previously duplicated alias filename (`benchmark_records_llm_joined_with_external.csv`) is deprecated/removed from release tracking to avoid ambiguity.

## Normalization/join behavior (examples)

- Unit standardization:
  - percentage-like values are normalized to a consistent numeric scale when appropriate.
- Naming alignment:
  - benchmark/model naming variants are normalized so semantically similar items can be compared.
- Variant preservation:
  - benchmark variants that are meaningfully different can remain separate rather than being over-merged.

## Data quality and limitations

- LLM extraction can miss or duplicate rows in complex table/figure layouts.
- Benchmark naming can be ambiguous; some joins are approximate by necessity.
- Reported benchmark coverage is sparse and provider-specific (missingness is informative, not random).
- Crosswalks to external model IDs can include approximate mappings for edge cases.

## Recommended use

Use these files for:

- benchmark overlap and coverage analysis;
- predictive modeling against external capability targets;
- descriptive measurement of release-surface reporting patterns.

Avoid treating this dataset as:

- a universal ground-truth leaderboard;
- a causal estimate of provider intent.

## Reproducibility pointers

- Pipeline entrypoints:
  - `pipelines/run_llm_data_pipeline.py`
  - `pipelines/run_core_analysis.py`
- Main analysis writeup:
  - `analysis/model_generated_report.md`
