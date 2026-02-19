# Measuring bias in provider release documents vs external evals (ECI, METR)

## Motivation

Model release documents (system cards, model cards, technical reports, announcements) are a primary channel through which providers convey “evidence” of capabilities to downstream users, auditors, and forecasters. But these documents are also curated artifacts: they can reflect selective benchmark choice, selective competitor inclusion, and varying evaluation harnesses. This project is interesting because it turns those documents into a reproducible dataset of **doc-reported benchmark evidence** and then measures, quantitatively, how that evidence aligns (or fails to align) with two external capability summaries (Epoch ECI and METR time horizons).

## Goal

Quantify “release-document bias” in frontier model announcements by comparing **what provider documents report** (benchmark scores extracted from the document) to **external evaluations** (Epoch’s ECI scalar and METR time horizons). We treat provider documents as “self reports” by default (`provider_model=True`), but retain competitor/third-party rows for robustness checks where the same external target model appears in both self and other documents.

Operational definition (what we measure):

1. Train a model that maps **benchmark scores → external scalar** using *external* data.
2. Apply that model to the **subset of benchmark scores reported in a document**, and compare the **doc-predicted scalar** to the **external scalar**.
3. The signed difference (“residual”) is our main bias signal:
   - Positive residual = document evidence implies **higher** capability than the external scalar indicates (optimistic relative to external).
   - Negative residual = document evidence implies **lower** capability (pessimistic).

**Important: out-of-sample residuals (leave-one-out / cross-fitting).** When we compute a residual for a particular model version, we treat that model as *held out*: we fit the benchmark→scalar regression on all *other* models and then predict the held-out model. This is **leave-one-out cross-validation (LOOCV)** (and in the doc→ECI section we describe the same idea as **cross-fitting / leave-one-target-out**). Training on the target model (“in-sample fitted values”) would mechanically pull predictions toward the true scalar and bias residuals toward 0.

This is not automatically “deception”: residuals can come from selective reporting, benchmark choice, eval harness differences, version mismatches, or modeling assumptions.

## Reproducing this report

1. LLM parsing + normalization + join (offline is fine if `data/raw/*` is present and cached):
   - `uv run --python .venv/bin/python python pipelines/run_llm_data_pipeline.py --llm-model gemini-2.5-pro`
2. Run analyses and plot generation:
   - `uv run --python .venv/bin/python python pipelines/run_core_analysis.py --n-boot 200`
   - Or run individual components via `analysis/README.md`

This report embeds plots from `../data/processed/analysis_results/figures/`, generated from the LLM-normalized join outputs.
The repo’s `.gitignore` is set up to keep `data/raw/` ignored while allowing committed figures so this file renders on GitHub.

## Data pipeline

### Sources and raw cache

- Provider docs are enumerated in `sources/announcements.yml` and cached under `data/raw/`.
- External sources are in `sources/external.yml` and cached under `data/raw/`, notably:
  - `data/raw/epoch_capabilities_index.csv` (ECI scalar per Epoch model version)
  - `data/raw/epoch_benchmark_data.zip` (Epoch benchmark hub export; includes constituent scores + `metr_time_horizons_external.csv`)
  - `data/raw/metr_benchmark_results.yaml` (optional; METR’s published horizon chart data, used to pick up newer models missing from the Epoch export, e.g. Claude Opus 4.5)
  - `data/raw/metr_time_horizon_table.tex` (METR’s primary table; used mainly for validation/snapping logic)

### Dataset layout (raw to cleaned)

The full data flow is explicit on disk:

1. Raw/source layer:
   - `sources/announcements.yml` (provider release docs)
   - `sources/external.yml` (external eval sources)
   - `data/raw/` (cached raw files: PDF/HTML/CSV/ZIP/YAML/TEX)
2. Cleaned/intermediate layer:
   - `data/processed/llm_flash_full/benchmark_records.csv` (parsed row-level evidence)
   - `data/processed/llm_flash_full/benchmark_records_llm_normalized.csv` (name normalization)
   - `data/processed/llm_flash_full/benchmark_records_llm_joined.csv` (LLM benchmark identity joins)
3. Analysis-ready layer:
   - `data/processed/analysis/doc_models.csv` (doc×model inventory)
   - `data/processed/analysis/doc_model_measurements_reported.csv` (doc×model×benchmark evidence)
   - `data/processed/analysis/doc_model_global_epoch_matches.csv` (doc-model ↔ Epoch ID matches)
   - `data/processed/analysis/doc_model_global_metr_matches.csv` (doc-model ↔ METR ID matches)
   - `data/processed/analysis_results/` (analysis tables, uncertainty summaries, and figures)

### Extraction (document to long table)

Run:

- `python scripts/collect_benchmarks.py --parser llm --llm-model gemini-2.5-pro --outdir data/processed/llm_flash_full`

Output:

- `data/processed/llm_flash_full/benchmark_records.csv` (tidy long-format; one numeric value per row with provenance)

LLM detail: the committed extraction artifact shows `extraction_method` tags of the form `llm_gemini_3_pro_*`, indicating a Gemini 3 Pro parsing run for table/figure extraction. The run-family tag is persisted in-row; a separate API endpoint slug is not stored beyond that label.

Method detail: we preserve table/figure provenance and extraction strategy rather than collapsing early. A single document/model/benchmark can therefore produce multiple rows before later strategy aggregation, which is important for reproducibility and uncertainty diagnostics. The parser now emits row-level evidence/quality fields (`llm_evidence_snippet`, `llm_parse_salvaged`, `llm_parse_errors`, cache fingerprint) and writes a per-source parse manifest (`parse_manifest.csv`) for run auditing.

### Normalization and join (LLM)

Run:

- `python scripts/llm_normalize_records.py --input data/processed/llm_flash_full/benchmark_records.csv --out data/processed/llm_flash_full/benchmark_records_llm_normalized.csv`
- `python scripts/llm_join_benchmarks.py --input data/processed/llm_flash_full/benchmark_records_llm_normalized.csv --out data/processed/llm_flash_full/benchmark_records_llm_joined.csv --scope announcements --benchmark-only --greedy`

LLM detail: normalization and join are LLM-backed and model-configurable in the pipeline; the release command defaults to `gemini-2.5-pro`.

Method detail: normalization and join are separate on purpose. Normalization standardizes noisy strings (benchmark/model naming, units), while joining maps semantically equivalent benchmark mentions into a common identity key. This separation lets us audit name cleanup and identity mapping independently.

### Compilation (long table to doc-by-model-by-benchmark joins)

Run:

- `python scripts/compile_reporting_matrix.py --input data/processed/llm_flash_full/benchmark_records_llm_joined.csv --outdir data/processed/analysis --join-mode llm_dataset`

Key outputs used downstream:

- `data/processed/analysis/doc_models.csv` (document × model inventory)
- `data/processed/analysis/doc_model_measurements_reported.csv` (document × model × benchmark reporting, strategy-agnostic)
- `data/processed/analysis/doc_model_global_epoch_matches.csv` (doc model ↔ Epoch model-version joins)
- `data/processed/analysis/doc_model_global_metr_matches.csv` (doc model ↔ METR-horizon joins)

Current corpus sizes:

- 60 unique documents (`source_id`), by provider: OpenAI 23, Anthropic 14, DeepMind 13, Qwen 6, DeepSeek 4.
- 15,486 doc-model-benchmark rows in `data/processed/analysis/doc_model_measurements_reported.csv`
  - self rows (`provider_model=True`): 7,232
  - competitor rows (`provider_model=False`): 8,254
- 1,476 unique `benchmark_canonical` (1,182 unique `benchmark_join_key`)
- Newly added (released 2026-02-05): `anthropic_claude_opus_4_6_system_card`, `openai_gpt5_3_codex_system_card`.

## Data cleaning and join rules

### Grain and self vs other labeling

- Grain is **document-level** (`source_id`) with `model_global` as the model name within the doc.
- `provider_model` flag:
  - True iff the model is listed under `models:` for that document in `sources/announcements.yml`.
  - Competitor/other models mentioned in the same tables are `provider_model=False`.
- Default bias analysis focuses on **self reports** (`provider_model=True`), but we also compute “self+other” and “other-only” variants for robustness.

### Benchmark identity and elicitation stripping

We create analysis-time join keys via an LLM-based normalization + join:

- `scripts/llm_normalize_records.py` normalizes benchmark strings.
- `scripts/llm_join_benchmarks.py` maps benchmark names to `dataset_key` and `eval_key`.

For the main analyses we use the dataset-level key (`benchmark_join_llm_dataset`) and **ignore elicitation detail** (`--benchmark-only`), so minor formatting and shot-count tokens are normalized away while substantive benchmark variants remain distinct (e.g., **MMLU vs MMLU-Pro** stay distinct).

### Unit normalization

- Percentages are mapped to fractions (`%` → divide by 100).
- Heuristics fix “percent-like” cases where units are missing but the magnitude suggests percent.

### Model name matching (doc to Epoch/METR)

- Joins are handled by rule-based matching plus manual overrides in `analysis/model_crosswalk_overrides.csv`.
- METR horizon analysis also allows explicit “snaps” when a requested model ID is absent from the METR export:
  - `gpt-4-32k-0314 → gpt-4-0314` (approx)
  - `o1-pro-2025-03-19_low → o1-2024-12-17_medium` (approx)
- These are flagged `aligned_is_approx=True` and shown with `*` in plots/discussion.

## Analysis

### 90-day overlap of reported benchmark sets

Motivation: a time-local view of benchmark/domain selection differences without relying on a curated index.

Construction:

- For each document, define its benchmark set as all `benchmark_join` keys reported for **provider models** in that document.
- For every pair of documents with |Δdate| ≤ 90 days, compute:
  - Jaccard:
    $$
    J(A,B)=\frac{|A\cap B|}{|A\cup B|}
    $$
  - Overlap coefficient (Simpson):
    $$
    O(A,B)=\frac{|A\cap B|}{\min(|A|,|B|)}
    $$
- Uncertainty: Bayesian bootstrap over documents (200 reps) + leave-one-doc influence.

Results (documents; provider models only):

- 248 document pairs within 90 days (across 55 docs with provider-model rows).
- Overall overlap is low:
  - Mean Jaccard ≈ 0.046
  - Mean overlap coefficient ≈ 0.155
  - Bootstrap (90%): Jaccard p05–p95 ≈ 0.033–0.063; overlap p05–p95 ≈ 0.117–0.213
- Within-provider overlap is much higher than cross-provider:
  - Anthropic–Anthropic: Jaccard ≈ 0.102; overlap ≈ 0.345
  - OpenAI–OpenAI: Jaccard ≈ 0.075; overlap ≈ 0.317
  - DeepMind–DeepMind: Jaccard ≈ 0.112; overlap ≈ 0.296
  - Cross-provider pairs are often near 0 (e.g., OpenAI–Qwen ≈ 0.007 Jaccard in this corpus).

Sensitivity variants (documents; provider models only):

- Min 10 benchmarks per doc:
  - Mean Jaccard ≈ 0.056; overlap ≈ 0.149
  - Bootstrap (90%): Jaccard p05–p95 ≈ 0.039–0.074; overlap p05–p95 ≈ 0.104–0.205
- Collapse dataset variants (use base dataset key):
  - Mean Jaccard ≈ 0.050; overlap ≈ 0.167
  - Bootstrap (90%): Jaccard p05–p95 ≈ 0.035–0.065; overlap p05–p95 ≈ 0.123–0.206
- Min 10 benchmarks + collapse variants:
  - Mean Jaccard ≈ 0.062; overlap ≈ 0.164
  - Bootstrap (90%): Jaccard p05–p95 ≈ 0.045–0.078; overlap p05–p95 ≈ 0.120–0.222

Interpretation: filtering to docs with >=10 reported benchmarks removes narrow, single-topic reports that tend to include idiosyncratic evals; dropping them increases the estimated overlap among richer, more general benchmark tables. The "collapsed" sensitivity is intentionally lenient: rather than trying to infer a true base-dataset key for every benchmark, we apply a coarse family mapping for a small set of common suites (e.g., any benchmark key containing "mmlu" -> "MMLU", "gpqa" -> "GPQA", "gsm8k" -> "GSM8K", etc.), leaving all other benchmarks unchanged. This inflates overlap because two docs that report different variants now count as the same evaluation family. Treat it as an upper bound on shared evaluation families, not exact overlap in identical benchmark setups.

Robustness (benchmark identity / join key): the headline result (cross-provider overlap is very low; within-provider overlap is higher) is not sensitive to the exact benchmark key used. Using raw `benchmark_canonical` (no normalization) yields lower overlap: mean Jaccard 0.0378 and mean overlap coefficient 0.1312 (250 pairs; `data/processed/analysis_results/overlap_uncertainty/docs_provider_only_canonical_90d_summary_point.csv`). Using a purely heuristic join key (canonical + `analysis.lib.normalization.benchmark_join` + punctuation/case normalization) gives intermediate overlap: mean Jaccard ~0.0406 and overlap ~0.1410 (250 pairs; computed from `data/processed/analysis/doc_model_measurements_reported.csv`). The LLM-assisted join key used in the main analysis is slightly more merging: mean Jaccard 0.0457 and overlap 0.1546 (248 pairs; `data/processed/analysis_results/overlap_uncertainty/docs_provider_only_join_90d_summary_point.csv`). Across all variants, many cross-provider pairs remain near zero and within-provider overlap stays materially higher than cross-provider.

Artifacts:

- `data/processed/analysis_results/overlap_uncertainty/docs_provider_only_join_90d_pairs.csv`
- `data/processed/analysis_results/overlap_uncertainty/docs_provider_only_join_90d_summary_point.csv`
- `data/processed/analysis_results/overlap_uncertainty/docs_provider_only_join_90d_summary_uncertainty.csv`
- `data/processed/analysis_results/overlap_uncertainty/docs_provider_only_join_90d_min10_summary_point.csv`
- `data/processed/analysis_results/overlap_uncertainty/docs_provider_only_join_90d_collapsed_summary_point.csv`
- `data/processed/analysis_results/overlap_uncertainty/docs_provider_only_join_90d_min10_collapsed_summary_point.csv`

### Document-reported scores to Epoch ECI scalar

#### Training data (external)

We re-ran the ECI analysis in three temporal settings, all with the same target, split rule, and uncertainty procedure:

- Targets: ECI scalar from `data/raw/epoch_capabilities_index.csv`
- Temporal training rule: for each doc row, train only on Epoch rows with `eci_release_date < doc_date` (strictly earlier release date), then exclude the target Epoch model ID (leave-one-target-out).
- Base benchmark features: normalized external model×benchmark matrix (`feature_set=external_full`) with missingness indicators enabled.
- Metadata features (new): provider one-hots from Epoch `Organization` (`provider__*`) and release-date features (`release_date_days_since_origin`, `release_date_known`).
- Release-doc ablations: `eci_train_sources=all` + `all_feature_mode=external_vocab_plus_docmin`, where doc-only features are added only if they appear in at least `doc_only_min_doc_count` distinct documents.

Settings:

1. `epoch_only_missingness`: no release-doc training values (`eci_train_sources=epoch_only`).
2. `docmin5_missingness`: release-doc values/features included with `doc_only_min_doc_count=5`.
3. `docmin3_missingness`: same, but `doc_only_min_doc_count=3` (larger, sparser feature space).

Model:

- Ridge regression with preprocessing (median imputation + standardization):
  $$
  \min_{\beta_0,\beta}\ \sum_{i=1}^n (y_i-(\beta_0+x_i^\top\beta))^2 + \alpha\|\beta\|_2^2
  $$

- $\alpha$ chosen by CV per setting:
  - `epoch_only_missingness`: 19.95
  - `docmin5_missingness`: 50.12
  - `docmin3_missingness`: 50.12

Epoch-side check (LOO on Epoch models):

- `epoch_only_missingness`: RMSE 5.54, MAE 3.73, $R^2=0.900$
- `docmin5_missingness`: RMSE 5.70, MAE 3.93, $R^2=0.894$
- `docmin3_missingness`: RMSE 7.37, MAE 4.46, $R^2=0.823$
  (`data/processed/analysis_results/eci_prediction_uncertainty_temporal_*_missingness_docmincmp/epoch_eci_pred_loo_metrics.csv`)

Key comparison: with these metadata features, **adding release-doc training values does not improve Epoch LOO fit**; the best fit is still `epoch_only`.

#### Metadata importance (ECI; provider + release-date block)

To quantify how much the metadata block contributes to ECI fit, we ran a dedicated leave-one-out ablation on Epoch models (n=274) using the same three settings above. In each setting, we compare:

- `full`: benchmark score features + missingness indicators + metadata.
- `no_metadata`: drop all metadata columns.
- `no_provider_metadata`: keep release-date columns, drop provider one-hots.
- `no_release_date_metadata`: keep provider one-hots, drop release-date columns.
- `metadata_only`: keep only metadata columns.

Here, the paired ablation deltas are computed on the same held-out rows; uncertainty uses bootstrap CIs on paired rows, and significance uses a paired permutation test on per-row squared-error differences.

Full-model LOO performance by setting:

- `epoch_only_missingness`: RMSE 5.54, MAE 3.73, \(R^2=0.8997\) (107 features total; 21 metadata).
- `docmin5_missingness`: RMSE 5.70, MAE 3.93, \(R^2=0.8938\) (173 features total; 21 metadata).
- `docmin3_missingness`: RMSE 7.37, MAE 4.46, \(R^2=0.8226\) (307 features total; 21 metadata).

Removing all metadata causes a large, statistically robust drop:

- `epoch_only_missingness`: \(\Delta R^2=-0.0722\) (90% CI \([-0.1120,-0.0403]\)); \(\Delta\)RMSE \(=+1.72\), permutation \(p\approx 0\).
- `docmin5_missingness`: \(\Delta R^2=-0.0753\) (90% CI \([-0.1159,-0.0444]\)); \(\Delta\)RMSE \(=+1.75\), permutation \(p=5\times10^{-5}\).
- `docmin3_missingness`: \(\Delta R^2=-0.1773\) (90% CI \([-0.2987,-0.0889]\)); \(\Delta\)RMSE \(=+3.05\), permutation \(p\approx 0\).

Within metadata, release-date features account for most of the gain:

- Removing release-date metadata alone gives large drops in all settings:
  - `epoch_only_missingness`: \(\Delta R^2=-0.0537\), \(p\approx 0\)
  - `docmin5_missingness`: \(\Delta R^2=-0.0503\), \(p\approx 0\)
  - `docmin3_missingness`: \(\Delta R^2=-0.1338\), \(p\approx 0\)
- Removing provider one-hots is small and not significant:
  - `epoch_only_missingness`: \(\Delta R^2=+0.0116\), \(p=0.078\)
  - `docmin5_missingness`: \(\Delta R^2=+0.0036\), \(p=0.678\)
  - `docmin3_missingness`: \(\Delta R^2=-0.0171\), \(p=0.673\)

Coefficient summaries are directionally consistent across folds: `release_date_days_since_origin` is the largest metadata feature in all three settings, while provider effects are smaller per feature and mostly stable in sign. In standardized-coefficient magnitude, mean \(|\beta|\) for release-date features is ~2.28 to 3.02 per feature versus ~0.75 to 0.80 per provider feature.

Interpretation: metadata clearly improves ECI prediction, but this improvement is driven primarily by release-date position (time trend) rather than provider identity once benchmark and missingness features are included.

Artifacts:

- `data/processed/analysis_results/defensibility_checks/eci_metadata_importance/eci_metadata_importance_metrics.csv`
- `data/processed/analysis_results/defensibility_checks/eci_metadata_importance/eci_metadata_importance_ablations.csv`
- `data/processed/analysis_results/defensibility_checks/eci_metadata_importance/eci_metadata_importance_metadata_features.csv`
- `data/processed/analysis_results/defensibility_checks/eci_metadata_importance/eci_metadata_importance_group_summary.csv`

#### Applying to documents (doc to ECI)

For each (document, model, bucket=self/other):

- Build a feature vector of **all external benchmark joins** reported in that doc for that model (max over strategies), using the external model×benchmark matrix as the feature vocabulary.
- Predict ECI with **cross-fitting / leave-one-out** on Epoch model versions:
  - If the doc model maps to an Epoch model-version ID, fit on Epoch rows with `eci_release_date < doc_date` (strict temporal cutoff), then exclude the target Epoch model-version ID (leave-out-that-target / LOOCV), then predict.
  - If the temporally filtered set has fewer than 5 training models, fallback to the full Epoch set (still excluding the target model). In this run, fallback was not used.
- Residual:
  $$
  r_{\text{ECI}}=\hat y_{\text{doc}} - y_{\text{ECI,true}}
  $$

Uncertainty:

- **What the orange bars mean:** we report **empirical 90% prediction intervals** for the doc‑predicted ECI, constructed from repeated resampling and refitting (not a closed‑form standard error).
- **Bootstrap intervals** (200 reps): nonparametric bootstrap over **Epoch training models** (sample models with replacement), refit the ridge model, and predict the doc row; take p05/p95 over these bootstrap predictions (training‑sample / parameter uncertainty).
- **Predictive intervals**: add a sampled **Epoch LOO residual** to each bootstrap prediction to approximate model misspecification / irreducible error, then take p05/p95 (wider, more realistic).
- Calibration + conformal widening:
  - `epoch_only_missingness`: base coverage 0.620; conformal `q=8.27`; adjusted coverage 0.900.
  - `docmin5_missingness`: base coverage 0.619; conformal `q=8.22`; adjusted coverage 0.889.
  - `docmin3_missingness`: base coverage 0.662; conformal `q=7.07`; adjusted coverage 0.901.
    (`data/processed/analysis_results/bias_qc_temporal_*_missingness_docmincmp/eci_interval_calibration.csv`)

Note on consistency with cross-fitting: both the **point** residuals and bootstrap refits use the same temporally filtered training set with target exclusion, so interval construction is aligned with the leave-one-target-out estimand.

Matched set size and coverage:

- `epoch_only_missingness`: 152 matched doc-model rows (self 50 / other 102).
- `docmin5_missingness`: 208 matched rows (self 63 / other 145).
- `docmin3_missingness`: 229 matched rows (self 71 / other 158).
- Benchmark coverage remains sparse in the baseline external-vocab setting (median overlap is low; many rows have only a few matched benchmarks).
- Temporal training set size per doc row: min 8, median 84, max 272 (strict cutoff dates from 2023-03-27 to 2026-02-05).
- For newly added models with missing Epoch ECI targets, we compute our own ECI **only for those models** (currently `claude-opus-4-6_64K` and `gpt-5.3-codex`) and use those imputed targets in this run.
- `gpt-5.3-codex` remains unmatched in `epoch_only_missingness` (no overlap under external vocabulary), but becomes matched in doc-augmented settings (`docmin5`/`docmin3`) because doc-only features are allowed.

#### Results (ECI residuals)

Doc-level residuals (min coverage ≥ 1 benchmark):

- `epoch_only_missingness` (n=152): mean -3.21, median -2.19, 37.5% positive.
- `docmin5_missingness` (n=208): mean -4.78, median -4.91, 28.4% positive.
- `docmin3_missingness` (n=229): mean -4.15, median -4.36, 30.1% positive.
  (`data/processed/analysis_results/eci_epoch_vs_docmin35_missingness_summary.csv`)

Model-level de-dup (self only; choose “best coverage then earliest” doc per Epoch model version):

- `epoch_only_missingness`: n=33, mean -6.43, median -6.06.
- `docmin5_missingness`: n=37, mean -8.17.
- `docmin3_missingness`: n=38, mean -7.19.
  (`data/processed/analysis_results/eci_epoch_vs_docmin35_missingness_summary.csv`)

Residual vs coverage:

- Spearman ρ (self docs) between `n_eci_benchmarks_with_scores_doc` and `r_ECI`:
  - `epoch_only_missingness`: 0.535
  - `docmin5_missingness`: 0.611
  - `docmin3_missingness`: 0.687
  (`data/processed/analysis_results/eci_epoch_vs_docmin35_missingness_summary.csv`)

Self vs other within the same Epoch model version (n=24):

- In `epoch_only_missingness`, Δ(other − self) remains positive: mean +4.59, median +3.99, so competitor/other rows tend to be less negative than provider self rows for the same target model.

Training-source ablation (temporal cutoff enabled in all runs):

Why this ablation:

- The core estimand is a mapping from reported benchmark evidence to external ECI. A key design question is whether the **training signal** should come only from external benchmark ecology, from release-doc ecology, or from both.
- `epoch_only` asks: “How does document evidence project onto an externally anchored benchmark->ECI map?”
- `docmin5` / `docmin3` ask: “If we add release-doc evidence with sparse doc-only feature expansion constraints, does fit or residual behavior improve?”
- Robustness expectation: if conclusions are stable, residual direction/magnitude and provider patterns should not change dramatically across these settings.

In all runs we apply the same temporal training rule: for each doc row, training data are restricted to models with `eci_release_date < doc_date` (strictly earlier release date), then the target model ID is excluded (leave-one-target-out). If that filtered set has fewer than 5 models, fallback to the full set can be used.

In the table below, `features` reports score + missingness + metadata columns used by ridge; `matched doc rows` are rows with both a resolved Epoch model-version mapping and a non-missing ECI target; `Epoch LOO R²` is leave-one-out \(R^2\) on Epoch training models; residuals use \(r_{\mathrm{ECI}}=\hat y_{\mathrm{doc}}-y_{\mathrm{ECI,true}}\); and `base 90% coverage` / `conformal q` summarize interval calibration before and after conformal widening.

| setting | features | matched doc rows | Epoch LOO R² | all-doc mean residual | self mean residual | all-doc % positive | base 90% coverage | conformal q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| without release docs (`epoch_only_missingness`) | 107 | 152 | 0.900 | -3.21 | -7.09 | 37.5% | 0.620 | 8.27 |
| with release docs (`docmin5_missingness`) | 173 | 208 | 0.894 | -4.78 | -9.16 | 28.4% | 0.619 | 8.22 |
| with release docs (`docmin3_missingness`) | 307 | 229 | 0.823 | -4.15 | -7.82 | 30.1% | 0.662 | 7.07 |

Interpretation: the main qualitative direction is unchanged (doc-implied ECI is lower on average), but **Epoch LOO goodness-of-fit is best without release-doc training features**. Adding release-doc features increases dimensionality and matched rows, but does not improve Epoch-side LOO fit in this setup.

To remove sample-size confounding, we also compared on the same 152 common rows: all-doc mean residuals are -3.21 (`epoch_only`), -4.47 (`docmin5`), and -4.39 (`docmin3`); self-row means are -7.09, -8.90, and -8.46, respectively.

New-model note under this ablation (all-doc matched set):

- `claude-opus-4-6_64K`: residual is negative in all settings, but less negative as doc-only features are allowed (`epoch_only`: -17.79; `docmin5`: -11.73; `docmin3`: -6.70).
- `gpt-5.3-codex`: unmatched in `epoch_only`, matched in doc-augmented settings.

Artifacts:

- `data/processed/analysis_results/eci_epoch_vs_docmin35_missingness_summary.csv`
- `data/processed/analysis_results/eci_common_rows_epoch_vs_docmin35_missingness_summary.csv`
- `data/processed/analysis_results/eci_overlap_threshold_epoch_vs_docmin35_missingness_summary.csv`
- `data/processed/analysis_results/eci_prediction_uncertainty_temporal_epoch_only_missingness_docmincmp/*`
- `data/processed/analysis_results/eci_prediction_uncertainty_temporal_external_vocab_plus_docmin_missingness_docmincmp/*`
- `data/processed/analysis_results/eci_prediction_uncertainty_temporal_external_vocab_plus_docmin3_missingness_docmincmp/*`

Comparison plots:

![](../data/processed/analysis_results/figures_temporal_docmincmp_missingness_comparison/eci_setting_comparison_missingness_docmin35.png)

![](../data/processed/analysis_results/figures_temporal_docmincmp_missingness_comparison/eci_provider_residuals_missingness_docmin35.png)

Release-document-only variant (one self doc per model):

To approximate “the released document of interest,” we keep only provider-owned rows and select one row per Epoch model version as the doc with `doc_date` closest to `eci_release_date` (tie-break: higher benchmark coverage, then earlier doc date).

| setting | selected self rows | mean residual | median residual | % positive |
|---|---:|---:|---:|---:|
| `epoch_only_missingness` | 33 | -6.37 | -5.75 | 27.3% |
| `docmin5_missingness` | 37 | -7.28 | -8.00 | 24.3% |
| `docmin3_missingness` | 38 | -6.55 | -6.53 | 21.1% |

Under this strict release-doc-focused selection, the same qualitative direction remains (means are negative in every setting), with moderate sensitivity to the training-source choice.

For the newly added docs selected by this rule:

- `anthropic_claude_opus_4_6_system_card` (`claude-opus-4-6_64K`): still negative in all settings; less negative with doc-augmented features.
- `openai_gpt5_3_codex_system_card` (`gpt-5.3-codex`): appears only in doc-augmented settings (not in `epoch_only`).

(`data/processed/analysis_results/eci_release_doc_only_common_models_epoch_vs_docmin35_missingness_summary.csv`, `data/processed/analysis_results/eci_release_doc_only_selected_rows_epoch_vs_docmin35_missingness.csv`)

#### Feature importance (ECI)

We also summarize which **reported benchmarks contribute most** to the doc‑implied ECI prediction. Contributions are computed as **standardized score × ridge coefficient**, using the same model as the doc→ECI predictor. The ECI feature‑importance run **includes missingness indicators** in the fitted model; below we show both **score-feature** contributions and the corresponding **missingness-indicator** contributions. We also apply a **min‑5 benchmarks per document** filter here to avoid single‑benchmark rows dominating the contribution statistics.

Sample size for feature importance (self-only, min‑5): **25 documents**, **47 doc‑model rows**, **5 providers**. Each row has **42 score features** (non‑missingness).

Overall top contributors (mean absolute contribution, in ECI points):

- **MMLU** (~3.34) dominates.
- Next tier: **BIG Bench Hard** (~1.24), **GPQA Diamond** (~0.64), **TriviaQA** (~0.42), **WinoGrande** (~0.40), **SWE Bench** (~0.40).
- Smaller: **PIQA** (~0.36), **HellaSwag** (~0.34), **GSM8K** (~0.21), **OSWorld** (~0.17).
- Most other benchmarks contribute far less on average.

Provider-level pattern: **MMLU is the top contributor for every provider** (under this min‑5 subset). The next‑largest contributors are more provider‑specific (e.g., **Anthropic: GPQA Diamond negative**, **OpenAI: SWE Bench negative**, **Qwen: PIQA negative**, **DeepMind: TriviaQA positive**, **DeepSeek: TriviaQA negative**). These are descriptive, not stable rankings.

Plots:

![](../data/processed/analysis_results/figures/eci_feature_importance_overall_min5.png)

![](../data/processed/analysis_results/figures/eci_feature_importance_by_provider_min5.png)

![](../data/processed/analysis_results/figures/eci_feature_importance_by_model_heatmap_min5.png)

Missingness indicators (contributions from **__reported** features):

![](../data/processed/analysis_results/figures/eci_feature_importance_overall_min5_missingness.png)

![](../data/processed/analysis_results/figures/eci_feature_importance_by_provider_min5_missingness.png)

![](../data/processed/analysis_results/figures/eci_feature_importance_by_model_heatmap_min5_missingness.png)

#### Plots (ECI)

![](../data/processed/analysis_results/figures_temporal_epoch_only_missingness_docmincmp/eci_predictions_vs_true.png)

Interpretation note: large residuals still concentrate in sparse rows, and training-source choice matters for edge cases. In the refreshed runs with metadata features, `claude-opus-4-6_64K` remains negative but shifts materially across settings (roughly -17.8 -> -11.7 -> -6.7 from `epoch_only` to `docmin5` to `docmin3`), showing sensitivity to whether doc-side features/values are available.

Collapsed-by-model view: for each provider+model, we aggregate all document rows into a single point by taking the **median** doc-level predicted ECI (p50), with whiskers from the **5th–95th percentiles** of doc-level predictive intervals; dot size scales with the number of documents for that model.

![](../data/processed/analysis_results/figures_temporal_epoch_only_missingness_docmincmp/eci_predictions_vs_true_collapsed_by_provider.png)

Median-per-eval variant (self-only, collapsed by provider). For this sensitivity check we restrict to primary performance metrics before aggregating within each benchmark, dropping diagnostic sub-metrics (e.g., sycophancy/consistency/reward-hacking/faithfulness) while keeping best-of-k / pass@k style rows. We then take the median across the remaining rows per benchmark within a document. Some documents lose benchmarks if only diagnostic rows are available, so coverage can be lower than the max-aggregation baseline.

![](../data/processed/analysis_results/figures/eci_predictions_vs_true_collapsed_by_provider_median_eval.png)

Missingness-indicator sensitivity (min-5 benchmarks). We augment the feature vector with a binary “reported” flag per benchmark, which lets the model use both the *reported scores* and the *reporting pattern*. This substantially improves predictive fit (see metrics in the sensitivity section), but it likely mixes two signals: (i) capability information from scores, and (ii) reporting-style information from which benchmarks are chosen. We therefore treat the missingness-augmented results as an upper bound and keep the baseline as the more conservative estimate of capability signal.

![](../data/processed/analysis_results/figures/eci_predictions_vs_true_collapsed_by_provider_median_eval_missingness_min5.png)

![](../data/processed/analysis_results/figures_temporal_epoch_only_missingness_docmincmp/eci_residuals_by_doc.png)

## Qualitative conclusions
### Limitations

The results here are **descriptive rather than causal**: we quantify how the evidence reported in a document maps (under our modeling choices) into an external capability scalar, and how that “doc‑implied” scalar differs from the externally reported scalar. We do *not* estimate a counterfactual of what a document would have reported under an alternative (unbiased) reporting process. Several comparisons are also **small‑N** (e.g., ECI release-doc-focused self rows n=33–38 across settings), and both ECI and METR horizons are **particular external targets** (with their own measurement error and definitional choices; the updated METR runs are larger at n=64 but still sensitive to feature-selection and modeling choices). Conclusions should be read as “bias relative to this scalar,” not a universal notion of bias.

#### Why “train a predictor, then compare residuals” may not be the best bias measure

The core strategy here is: learn a predictor from external data, apply it to document-reported benchmark subsets, and treat the residual as “bias.” This is a useful **compressed diagnostic**, but it is not a cleanly identified bias measure because:

- **Not causal:** there’s no counterfactual for what a document “should have” reported, so residuals describe optimism vs the external scalar, not a selective-reporting effect size.
- **Index dependence (and ECI circularity):** conclusions are always “biased relative to *this* scalar,” and ECI partly incorporates developer-reported scores, making the comparison potentially circular.
- **Sparsity + modeling knobs:** docs often include only a handful of benchmark features (median 2 overall), so ridge shrinkage and choices like normalization/feature selection/aggregation can dominate residuals.
- **Uncertainty and calibration depend on training source:** in the refreshed temporal runs, all settings under-cover before conformal widening (base coverage ≈0.62–0.66), requiring substantial conformal adjustment (`q≈7–8` ECI points) to reach nominal 90%.

Implication: use residuals as an “optimism vs external” signal, and triangulate with overlap/coverage and robustness checks before provider-level conclusions.



1) **ECI:** under temporal training, document-implied ECI is lower on average

- Baseline (`epoch_only_missingness`) gives mean residual -3.21 with 37.5% positive residuals (152 matched rows).
- Doc-augmented settings remain negative: `docmin5` mean -4.78 and `docmin3` mean -4.15.
- The same direction holds in release-doc-focused selection (one closest self doc per model): means are -6.37 (`epoch_only`), -7.28 (`docmin5`), and -6.55 (`docmin3`).

2) **Release docs do not improve Epoch LOO fit in this setup**

- Epoch-side LOOCV \(R^2\) is highest without release-doc training values: 0.900 (`epoch_only`) vs 0.894 (`docmin5`) vs 0.823 (`docmin3`).
- So adding release-doc features/values increases feature space and matched rows, but does not improve out-of-sample fit on the Epoch training target itself.

3) **Residuals still increase with coverage**

- Self-doc Spearman \(\\rho\) between benchmark count and residual is positive in all three settings: 0.535 (`epoch_only`), 0.611 (`docmin5`), 0.687 (`docmin3`).
- More reported benchmark overlap is still associated with less-negative / more-positive residuals.

4) **Provider comparisons exist but are statistically thin**

Using one release-date-nearest self document per model, provider means remain mostly negative and somewhat setting-sensitive (for example, OpenAI is around -11.20 in `epoch_only`, -11.18 in `docmin5`, -8.90 in `docmin3`; Anthropic around -6.45, -6.47, -6.29). Treat these as descriptive, not stable ranking.

5) **Cross-provider overlap within 90 days is very low**

- Even after canonicalization, providers report largely different benchmark suites, so cross-provider joins are intrinsically sparse unless you focus on a small common benchmark subset or use models robust to missingness.

6) **For METR, external benchmark-panel features are strong; release-doc features add little incremental signal**

- In the corrected tuned self-only runs, `epoch+metadata` reaches \(R^2=0.669\) on 64 models.
- Adding release-doc benchmark-score features (`epoch+docs+metadata`) is still neutral/slightly worse (\(R^2=0.665\)).
- With the corrected feature selector, missingness-indicator variants now improve fit in the Epoch-feature settings (`epoch+metadata+missingness`: \(R^2=0.748\); `epoch+docs+metadata+missingness`: \(R^2=0.748\)).
- In docs-only settings (n=18 matched models), missingness also helps (`docs+metadata`: \(R^2=0.426\) vs `docs+metadata+missingness`: \(R^2=0.559\)).
- Performance hierarchy in this pass is clear: docs-only release-surface models (\(R^2=0.426\) to \(0.559\)) are below Epoch+metadata models (\(R^2=0.665\) to \(0.748\)), which are below the ECI-only METR baseline (\(R^2\approx0.90\)).

7) **For ECI, metadata matters, but mostly through release-date trend rather than provider identity**

- In all three ECI settings, removing all metadata reduces fit materially (\(\Delta R^2\) about -0.07 to -0.18).
- Most of that drop comes from removing release-date metadata; removing provider one-hots is small and not statistically robust in these ablations.
- So metadata is useful here primarily as a temporal calibration signal for the ECI mapping.

### Defensibility checks (requested order: 1 -> 2 -> 4 -> 5)

We ran an explicit defensibility pass with `analysis/run_defensibility_checks.py` (`n_boot=2000`, `n_perm=20000`, seed 7) and saved outputs to `data/processed/analysis_results/defensibility_checks/`.

1) **Paired incremental-value tests on the same rows**

For each ablation pair, we evaluate both models on the exact same held-out rows, compute \(\Delta\) metrics (`b - a`), form bootstrap CIs over paired rows, and run a paired permutation test (random sign-flips of per-row loss differences) for the null of zero mean improvement.

- METR, `epoch+metadata` vs `epoch+docs+metadata` (n=64): \(\Delta R^2=-0.0047\), 95% CI \([-0.0269, 0.0081]\), paired abs-error permutation \(p=0.618\).
- METR, `epoch+metadata+missingness` vs `epoch+docs+metadata+missingness` (n=64): \(\Delta R^2=-0.0005\), 95% CI \([-0.0061, 0.0066]\), \(p=0.575\).
- METR, `docs+metadata` vs `docs+metadata+missingness` (n=18): \(\Delta R^2=+0.1326\), 95% CI \([-0.1990, 0.4175]\), \(p=0.831\) (small-N, uncertain).
- ECI doc-row paired evaluand (common self doc rows, n=50): \(\Delta R^2=-0.2739\), 95% CI \([-1.1128, 0.1245]\), \(p=0.252\).
- ECI model-collapsed evaluand (one release-date-nearest self doc per model, n=33): \(\Delta R^2=+0.0918\), 95% CI \([-0.0965, 0.3668]\), \(p=0.339\).

Interpretation: across matched-row tests, we do not get statistically robust incremental gains from adding release-doc score features once external Epoch features + metadata are present. For ECI specifically, the sign can flip between doc-row and model-collapsed evaluands, but both are statistically inconclusive at current sample size.

2) **Overlap dose-response (does higher overlap reduce error?)**

Here, “dose-response” means we treat overlap/coverage as a continuous exposure and measure whether prediction error changes monotonically with that exposure (Spearman correlation), then summarize error by quantile bins of overlap.

- ECI: overlap/coverage is strongly associated with smaller errors.
  - `epoch_eci_coverage_rate_full` vs \(|error|\): Spearman \(\rho=-0.608\) (n=60).
  - `epoch_reported_eci_overlap_full` vs \(|error|\): \(\rho=-0.507\) (n=63).
  - In bins, moving from very low coverage (0 to 0.125) to higher coverage (0.25 to 0.875) drops mean \(|error|\) from 13.52 to 5.47 ECI points and shifts mean residual from -13.36 to -2.33.
- METR docs-only: same direction but much weaker with small N.
  - `n_doc_benchmarks_with_scores` vs \(|error|\): \(\rho=-0.206\) (n=18).
  - `mean_jaccard_all` vs \(|error|\): \(\rho=-0.196\) (n=15).
  - `mean_jaccard_cross_provider` vs \(|error|\): \(\rho=-0.032\) (n=15).

Interpretation: overlap clearly matters for ECI fit quality; for METR docs-only, overlap trends are directionally similar but too noisy to be conclusive in this sample.

4) **Provider residual effects with controls + bootstrap uncertainty**

We regress residuals on provider dummies while controlling for obvious confounders, then bootstrap coefficients to get uncertainty:
- ECI controls: true ECI (`eci`), benchmark count (`n_eci_benchmarks_with_scores_doc`), and release-date position (`release_date_days_since_origin`), with cluster bootstrap by `epoch_id_model_version_selected`.
- METR docs-only controls: true log horizon and doc benchmark count.
- Baseline provider in both models: OpenAI.

Results:
- ECI (vs OpenAI): Anthropic \(+4.73\) [\(-3.14, 11.90\)], \(P(\beta>0)=0.91\); Qwen \(+2.56\) [\(-6.98, 11.92\)]; DeepSeek \(+1.25\) [\(-4.84, 8.44\)]; DeepMind \(+1.15\) [\(-6.74, 10.27\)].
- METR docs-only (vs OpenAI): Alibaba \(+0.39\) [\(-1.33, 1.58\)], DeepSeek \(-0.27\) [\(-1.44, 0.81\)], Anthropic \(-0.53\) [\(-1.45, 0.39\)].

Interpretation: provider-direction signals are present, but CIs still span 0 in these controlled models; this supports a cautious, descriptive provider-bias discussion.

5) **Benchmark-importance stability + leave-one-benchmark-out (LOBO)**

Stability here means a benchmark family is repeatedly selected across LOO folds with consistent coefficient sign. LOBO then quantifies reliance by removing one benchmark family at a time and re-running LOO; \(\Delta R^2\) drop is the fit penalty.

- Baselines:
  - `metr_epoch_metadata_missingness`: \(R^2=0.748\) (n=64)
  - `metr_epoch_docs_metadata_missingness`: \(R^2=0.748\) (n=64)
  - `metr_docs_metadata_missingness`: \(R^2=0.559\) (n=18)
- Epoch-feature settings (with and without doc block) are very stable and nearly identical:
  - Top stable families: `METR Time Horizons`, `ARC AGI`, `GPQA Diamond`, `SimpleBench` (all selected in 100% of folds).
  - Largest LOBO drop is always `METR Time Horizons` (\(\Delta R^2\approx0.072\) without doc block; \(\approx0.070\) with doc block).
  - Next drops are much smaller (about 0.002 to 0.011).
- Docs-only setting is less stable and more distributed across families:
  - Large LOBO drops for `BIG Bench Hard` (0.076), `GSM8K` (0.060), `GPQA` (0.057), `GPQA Diamond` (0.043), `BBQ` (0.039).

Interpretation: the predictive core in METR is concentrated in the external Epoch benchmark panel; the release-doc-only panel has signal, but it is smaller-sample and less stable.

Artifacts:

- `data/processed/analysis_results/defensibility_checks/paired_incremental_tests.csv`
- `data/processed/analysis_results/defensibility_checks/paired_incremental_tests_eci_model_collapsed.csv`
- `data/processed/analysis_results/defensibility_checks/overlap_dose_response_correlations.csv`
- `data/processed/analysis_results/defensibility_checks/overlap_dose_response_bins.csv`
- `data/processed/analysis_results/defensibility_checks/provider_bias_controlled_effects.csv`
- `data/processed/analysis_results/defensibility_checks/benchmark_stability_baseline_metrics.csv`
- `data/processed/analysis_results/defensibility_checks/benchmark_stability_groups_*.csv`
- `data/processed/analysis_results/defensibility_checks/benchmark_stability_lobo_*.csv`

### Additional follow-ups requested here: experiments (1) and (3)

#### (1) Overlap-controlled docs-vs-epoch head-to-head

Goal: compare document-reported benchmark scores vs external Epoch benchmark scores under a strictly matched feature surface.

Construction (METR target):
- Build a panel with both `doc__*` and `epoch__*` benchmark features (`self_only` and `self_plus_other` variants).
- Restrict to the shared benchmark vocabulary (benchmark bases that appear in both blocks).
- For each model-row and benchmark base, keep a score only when both doc and epoch values are present; otherwise set both to missing. This forces identical per-row non-missing benchmark counts in the two competing models.
- Add the same metadata block in both models (provider one-hots + release-date features), then run identical LOO ridge settings (`alpha=10`, `max_features=20`).

Results:
- `self_only`, scores-only overlap-controlled set (n=9 models): Epoch-shared \(R^2=0.678\) vs doc-shared \(R^2=0.285\), \(\Delta R^2=-0.393\) (doc minus epoch).
- `self_only`, with shared missingness indicators (n=9): Epoch-shared \(R^2=0.757\) vs doc-shared \(R^2=0.437\), \(\Delta R^2=-0.320\) (95% CI \([-0.727,-0.104]\)).
- `self_plus_other`, scores-only overlap-controlled set (n=13): Epoch-shared \(R^2=0.729\) vs doc-shared \(R^2=0.448\), \(\Delta R^2=-0.280\), paired permutation \(p\approx0.026\).
- `self_plus_other`, with shared missingness indicators (n=13): Epoch-shared \(R^2=0.734\) vs doc-shared \(R^2=0.421\), \(\Delta R^2=-0.312\), 95% CI \([-0.777,-0.151]\), paired permutation \(p\approx0.030\).

Interpretation: even after matching vocabulary and sparsity row-by-row, Epoch benchmark values remain substantially more predictive than document-reported values on the overlapping subset. The overlap subset itself is small (9 to 13 models with >=1 shared benchmark), which is informative about low interoperability but still a sample-size limitation.

#### (3) Within-model self-vs-other fixed-effects bias test

Goal: isolate reporting-role effects by comparing self vs other documents within the same target model version.

Construction (ECI residual target):
- Use doc-level residuals \(r_{\text{ECI}}=\hat y_{\text{doc}}-y_{\text{ECI,true}}\).
- Keep only target models that have both self and other rows.
- Fit linear models with model fixed effects:
  - `model_fe_only`: residual ~ self-indicator + model FE
  - `model_fe_plus_overlap_controls`: add overlap controls (`n_eci_benchmarks_with_scores_doc`, `epoch_eci_coverage_rate_full`)
  - `model_fe_plus_overlap_and_time_controls`: additionally add `release_date_days_since_origin`
- Uncertainty: cluster bootstrap by target model ID (2000 draws).

Overall results (self minus other coefficient):
- `epoch_only_missingness`:
  - FE-only: \(-3.97\) [\(-7.17,-0.96\)].
  - FE + overlap controls: \(-4.33\) [\(-7.77,-1.95\)].
  - FE + overlap + time: \(-2.70\) [\(-6.80,-0.42\)].
- `docmin5_missingness`:
  - FE-only: \(-5.07\) [\(-8.42,-2.32\)].
  - FE + overlap controls: \(-5.24\) [\(-8.83,-2.63\)].
  - FE + overlap + time: \(+0.56\) [\(-3.68,5.60\)] (not robust).

Provider-stratified (FE + overlap controls):
- `epoch_only_missingness`: Anthropic, DeepMind, OpenAI all negative with CIs below 0; Qwen uncertain (n=3 models).
- `docmin5_missingness`: Anthropic, DeepMind, OpenAI remain negative with CIs below 0; Qwen uncertain (n=3 models).

Interpretation: within the same target model, self rows are generally more negative than other rows in these ECI residual runs (self-minus-other < 0), and this pattern is robust to overlap controls. Adding release-date trend controls can absorb this contrast in some settings (notably `docmin5`), so time-placement assumptions should be made explicit when interpreting provider-direction bias magnitudes.

Artifacts:

- `data/processed/analysis_results/defensibility_checks/followup_1_3/exp1_overlap_controlled_metrics.csv`
- `data/processed/analysis_results/defensibility_checks/followup_1_3/exp1_overlap_controlled_paired.csv`
- `data/processed/analysis_results/defensibility_checks/followup_1_3/exp1_overlap_controlled_predictions_*.csv`
- `data/processed/analysis_results/defensibility_checks/followup_1_3/exp3_self_vs_other_fixed_effects_overall.csv`
- `data/processed/analysis_results/defensibility_checks/followup_1_3/exp3_self_vs_other_fixed_effects_by_provider.csv`

## METR analysis (appendix)

### Epoch/doc features to METR time horizon (self-only)

We predict METR time horizons in log-minutes using leave-one-model-out (LOO) ridge regression with:

- external Epoch benchmark scores (`include_epoch_benchmark_features=True`);
- optional release-document benchmark scores (`include_doc_benchmark_features=True`);
- release-time metadata (`organization` one-hots + release-date features).

Target definition:
$$
y_{\text{METR}}=\log(\text{time\_horizon\_min})
$$
with horizons sourced from Epoch's `metr_time_horizons_external.csv` and optional augmentation from `data/raw/metr_benchmark_results.yaml` for newer models that are missing in Epoch's export.

This refreshed pass uses `feature_mode=raw`, `ridge_alpha=10`, `max_features=20`, `match_policy=timewindow_or_full`, and bootstrap uncertainty (`n_boot=200`) across all METR runs in this section.

#### Point accuracy (LOO, self-only)

Rows with `epoch+*` settings are evaluated on the same 64 self-only model versions. `docs+*` rows are docs-only and therefore evaluated on the 18-model overlap subset with matched provider-self document features.

| setting | n | RMSE | MAE | R² | base 90% coverage | conformal \(q_{\log}\) |
|---|---:|---:|---:|---:|---:|---:|
| `epoch+metadata` | 64 | 0.952 | 0.538 | 0.669 | 0.750 | 0.445 |
| `epoch+docs+metadata` | 64 | 0.959 | 0.546 | 0.665 | 0.734 | 0.463 |
| `epoch+metadata+missingness` | 64 | 0.831 | 0.519 | 0.748 | 0.781 | 0.361 |
| `epoch+docs+metadata+missingness` | 64 | 0.832 | 0.524 | 0.748 | 0.781 | 0.328 |
| `docs+metadata` | 18 | 0.979 | 0.722 | 0.426 | 0.778 | 0.465 |
| `docs+metadata+missingness` | 18 | 0.859 | 0.692 | 0.559 | 0.667 | 0.576 |

Sources:

- `data/processed/analysis_results/metr_horizon_uncertainty_epoch_metadata_tuned/self_only/loo_point_metrics.csv`
- `data/processed/analysis_results/metr_horizon_uncertainty_epoch_plus_docs_metadata_tuned/self_only/loo_point_metrics.csv`
- `data/processed/analysis_results/metr_horizon_uncertainty_epoch_metadata_tuned_missingness/self_only/loo_point_metrics.csv`
- `data/processed/analysis_results/metr_horizon_uncertainty_epoch_plus_docs_metadata_tuned_missingness/self_only/loo_point_metrics.csv`
- `data/processed/analysis_results/metr_horizon_uncertainty_docs_metadata_tuned/self_only/loo_point_metrics.csv`
- `data/processed/analysis_results/metr_horizon_uncertainty_docs_metadata_tuned_missingness/self_only/loo_point_metrics.csv`
- `data/processed/analysis_results/bias_qc_metr_epoch_metadata_tuned/metr_interval_calibration_self_only.csv`
- `data/processed/analysis_results/bias_qc_metr_epoch_plus_docs_metadata_tuned/metr_interval_calibration_self_only.csv`
- `data/processed/analysis_results/bias_qc_metr_epoch_metadata_tuned_missingness/metr_interval_calibration_self_only.csv`
- `data/processed/analysis_results/bias_qc_metr_epoch_plus_docs_metadata_tuned_missingness/metr_interval_calibration_self_only.csv`
- `data/processed/analysis_results/bias_qc_metr_docs_metadata_tuned/metr_interval_calibration_self_only.csv`
- `data/processed/analysis_results/bias_qc_metr_docs_metadata_tuned_missingness/metr_interval_calibration_self_only.csv`

Interpretation: in this tuned setup, missingness indicators now improve fit (both with and without Epoch-feature blocks). Release-doc score features still do not add meaningful incremental signal once Epoch benchmark features are present; docs-only runs remain lower-fit and lower-coverage because they are restricted to the smaller overlap subset.

#### Feature-selection diagnostics (why docs add little here)

Using each fold's `features_used_in_fold`:

- `epoch+metadata`: every fold selects 20 features = 3 metadata + 17 score features.
- `epoch+docs+metadata`: every fold selects 20 features, on average = 5 metadata/count features + ~14.9 `epoch__*` score features + ~0.08 `doc__*` score features.
- `epoch+metadata+missingness`: every fold selects 20 features = 3 metadata + 9 `__reported` indicators + 8 score features.
- `epoch+docs+metadata+missingness`: every fold selects 20 features, on average = ~4.2 metadata + ~8.2 `__reported` indicators + ~7.8 `epoch__*` score features (and ~0 `doc__*` score features).
- `docs+metadata+missingness`: every fold selects 20 features, on average = ~2.6 metadata + ~10.8 `__reported` indicators + ~6.6 score features.

So the doc/no-doc parity in the Epoch-feature runs is still unsurprising: under this feature cap, folds are dominated by Epoch-score and metadata signal, with little selection of doc score columns.

#### Uncertainty propagation and calibration

As in prior METR runs, we bootstrap LOO folds and sample targets from METR's published CI (lognormal assumption), then form p05/p95 intervals in minutes after exponentiating. Base 90% coverage under-covers in all settings; conformal widening restores adjusted coverage to ~0.889 (n=18 docs-only) or ~0.891 (n=64 Epoch-feature runs). Required widening is moderate in these corrected runs (largest \(q_{\log}=0.576\) for `docs+metadata+missingness`).

#### Plots (METR, self-only)

`epoch+metadata`:

![](../data/processed/analysis_results/figures_metr_epoch_metadata_tuned/metr_horizon_predictions_self_only_min5.png)

`epoch+docs+metadata`:

![](../data/processed/analysis_results/figures_metr_epoch_plus_docs_metadata_tuned/metr_horizon_predictions_self_only_min5.png)

`epoch+metadata+missingness`:

![](../data/processed/analysis_results/figures_metr_epoch_metadata_tuned_missingness/metr_horizon_predictions_self_only_min5.png)

`epoch+docs+metadata+missingness`:

![](../data/processed/analysis_results/figures_metr_epoch_plus_docs_metadata_tuned_missingness/metr_horizon_predictions_self_only_min5.png)

`docs+metadata`:

![](../data/processed/analysis_results/figures_metr_docs_metadata_tuned/metr_horizon_predictions_self_only_min5.png)

`docs+metadata+missingness`:

![](../data/processed/analysis_results/figures_metr_docs_metadata_tuned_missingness/metr_horizon_predictions_self_only_min5.png)

Provider-collapsed and residual diagnostics (non-missingness tuned runs):

![](../data/processed/analysis_results/figures_metr_epoch_metadata_tuned/metr_horizon_predictions_vs_true_collapsed_by_provider_min5.png)

![](../data/processed/analysis_results/figures_metr_epoch_plus_docs_metadata_tuned/metr_horizon_predictions_vs_true_collapsed_by_provider_min5.png)

![](../data/processed/analysis_results/figures_metr_epoch_metadata_tuned/metr_horizon_residuals_by_model_min5.png)

![](../data/processed/analysis_results/figures_metr_epoch_plus_docs_metadata_tuned/metr_horizon_residuals_by_model_min5.png)

### ECI to METR baseline vs release-surface models

As a reference baseline, an ECI-only LOOCV ridge model remains very strong for METR (\(R^2\approx0.90\), n=57):

![](../data/processed/analysis_results_eci_to_metr/figures_as_model_card/metr_horizon_predictions_vs_true_collapsed_by_provider_eci_as_model_card.png)

Compared with that baseline, the best release-surface runs in this pass are:

- `epoch+metadata+missingness` (self-only, n=64): RMSE 0.831, MAE 0.519, \(R^2=0.748\)
- `epoch+docs+metadata+missingness` (self-only, n=64): RMSE 0.832, MAE 0.524, \(R^2=0.748\)
- docs-only comparison: `docs+metadata` \(R^2=0.426\), `docs+metadata+missingness` \(R^2=0.559\) on n=18.

Why this remains below ECI→METR: ECI is itself a latent, denoised composite from Epoch's full benchmark panel, fit with a nonlinear IRT model (\(\sigma(\alpha_b[C_m-D_b])\)) and nonlinear least-squares with ridge over benchmark-specific difficulty/slope parameters (Epoch ECI methodology). Our release-surface runs are capped sparse-feature ridge models over document/epoch benchmark subsets and metadata. So ECI carries a richer, model-based summary of broad benchmark structure than the release-surface features here, making higher ECI→METR fit expected.

Methodology reference: Epoch, "Epoch Capabilities Index: Launch and Methodology" (`https://epoch.ai/gradient-updates/eci-launch`).

### METR robustness checks (other-only / self+other / self vs other)

For `epoch+docs+metadata` (non-missingness tuned), performance is nearly identical across source subsets:

| setting | n | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| self_only | 64 | 0.959 | 0.546 | 0.665 |
| other_only | 64 | 0.939 | 0.506 | 0.679 |
| self_plus_other | 64 | 0.954 | 0.541 | 0.668 |

Self-vs-other predicted differences are still small on overlapping models (mean \(\Delta_{\text{other-self}}\) log-minutes \(=-0.0258\), median \(=-0.00015\)).

Sources:

- `data/processed/analysis_results/metr_horizon_uncertainty_epoch_plus_docs_metadata_tuned/*/loo_point_metrics.csv`
- `data/processed/analysis_results/bias_qc_metr_epoch_plus_docs_metadata_tuned/metr_self_vs_other_by_model.csv`

### Model Card Capabilities Index (MCCI) appendix

#### What is MCCI (and how it differs from the main doc to ECI model)?

**MCCI** is a **doc‑derived latent capability score** computed from document‑reported benchmarks only. It fits a **1‑D logistic IRT model** where each model has a single latent capability parameter \(c_i\), and each benchmark has a difficulty \(d_j\) and discrimination \(a_j\):

\[
p_{ij}=\sigma\!\big(a_j(c_i-d_j)\big)
\]

We optimize a squared‑error objective on **normalized scores** \(y_{ij}\in[0,1]\) with ridge regularization:

\[
\min_{c,d,a}\ \frac{1}{N}\sum (p_{ij}-y_{ij})^2
\;+\;\lambda(\lVert c\rVert^2+\lVert d\rVert^2+\lVert s\rVert^2)
\]

with \(a_j=\text{softplus}(s_j)+\epsilon\) to keep slopes positive. Training uses Adam and re‑centers \(c_i\) and \(d_j\) each step to fix the location indeterminacy. The resulting \(c_i\) is the **Model Card Capabilities Index (MCCI)**.

**Key differences vs the main doc→ECI model:**

- **MCCI compresses** all benchmark scores into a **single latent scalar**, then (optionally) maps that scalar to ECI or METR.
- The main doc→ECI model is a **direct linear ridge regression** from standardized benchmark scores to ECI, with **no explicit difficulty/discrimination** parameters.
- Because MCCI is a **bottleneck**, it can discard useful multi‑benchmark patterns that the direct model can exploit.

**Intuition vs ECI:** MCCI and ECI are both **1‑D capability summaries**, so they should be **monotonically related**, but they use **different evidence bases**. MCCI uses **doc‑reported benchmarks only** (selective, sparse); ECI uses a **broad external suite**. This explains why the MCCI→ECI mapping is only moderately predictive.

#### MCCI computation details

From document‑reported benchmarks (provider‑only):

1. Normalize scores to \([0,1]\) using unit normalization and percent‑like scaling.
2. Apply benchmark‑specific divisors for special cases (e.g., pass@k‑style metrics).
3. Clip to \([0,1]\).
4. Baseline‑rescale scores by a guessed baseline \(b\) (unless `--no-baseline-rescale`):
   \[
   s^\*=\frac{s-b}{1-b}
   \]
5. Aggregate **max score per (model, benchmark)** across doc entries.
6. Filter benchmarks appearing in <3 models and models with <4 benchmarks.

Artifacts:

- `data/processed/analysis_results/model_card_irt/model_card_scores.csv`
- `data/processed/analysis_results/model_card_irt/mcci_benchmark_params.csv`
- `data/processed/analysis_results/model_card_irt/model_card_capabilities_index.csv`

Corpus size (current run): **49 models**, median **18.0** benchmarks per model (min 5, max 66).

#### MCCI to ECI (doc‑derived scalar vs external index)

We map MCCI to ECI using a **LOOCV ridge regression** (single feature), with bootstrap intervals (200 reps). This measures how well the doc‑derived latent scalar aligns with the external ECI index.

Metrics:

- n=35; RMSE=11.60; MAE=9.37; R²=0.21
  (`data/processed/analysis_results/mcci_to_eci/mcci_to_eci_metrics.csv`)

Residual summary (ECI points, p50):

- mean ≈ +0.17; median ≈ +0.84; 51% positive
  (`data/processed/analysis_results/mcci_to_eci/mcci_to_eci_predictions.csv`)

Plots:

![](../data/processed/analysis_results/mcci_to_eci/figures/mcci_to_eci_scatter.png)

![](../data/processed/analysis_results/mcci_to_eci/figures/mcci_to_eci_residuals_by_model.png)

Interpretation: MCCI captures some ECI signal but is materially weaker than the direct doc→ECI model, consistent with the **bottleneck** and the fact that MCCI is built from **selective doc evidence**.

#### MCCI to METR (MCCI as a model‑card bottleneck)

We reuse the ECI→METR baseline pipeline but substitute **MCCI** for ECI (single‑feature LOOCV ridge on log‑horizon). This is the closest “MCCI→ECI→METR” analogue in the current runs.

Metrics (log minutes):

- n=12; RMSE=1.67; MAE=1.41; R²=−0.35
  (`data/processed/analysis_results/metr_mcci_bottleneck_fit/mcci_to_metr_metrics.csv`)

Residual summary (log minutes, p50):

- mean ≈ −0.01; median ≈ −0.48; 42% positive
  (`data/processed/analysis_results/metr_mcci_bottleneck_fit/mcci_to_metr_predictions.csv`)

Plots:

![](../data/processed/analysis_results/metr_mcci_bottleneck_fit/figures/metr_horizon_predictions_vs_true_mcci_bottleneck.png)

![](../data/processed/analysis_results/metr_mcci_bottleneck_fit/figures/metr_horizon_predictions_vs_true_collapsed_by_provider_mcci_bottleneck.png)

![](../data/processed/analysis_results/metr_mcci_bottleneck_fit/figures/metr_horizon_residuals_mcci_bottleneck.png)

![](../data/processed/analysis_results/metr_mcci_bottleneck_fit/figures/mcci_to_metr_scatter.png)

Interpretation: performance is weak (negative R²) and reflects small‑N plus the information loss inherent in collapsing doc evidence to a single scalar.

#### Feature importance for the MCCI bottleneck

We compute a **leave‑one‑benchmark‑out** importance score by re‑computing MCCI with each benchmark removed, re‑predicting METR, and measuring the **change in predicted log‑horizon**. This measures which doc benchmarks are most useful *for predicting METR through the MCCI bottleneck* (not causal importance).

Top benchmarks (overall, mean |Δ log horizon|): **Short‑horizon computational biology tasks**, **TheoremQA**, **Hard challenges**, **Training distribution**, **Arena‑Hard**, **Medium challenges**, **Long‑form biorisk questions**, **Quadruped reinforcement learning** (see plots for full list).

Plots:

![](../data/processed/analysis_results/metr_mcci_bottleneck_importance/figures/metr_eci_bottleneck_importance_overall.png)

![](../data/processed/analysis_results/metr_mcci_bottleneck_importance/figures/metr_eci_bottleneck_importance_by_provider.png)

![](../data/processed/analysis_results/metr_mcci_bottleneck_importance/figures/metr_eci_bottleneck_importance_top10_by_provider_rank.png)

![](../data/processed/analysis_results/metr_mcci_bottleneck_importance/figures/metr_eci_bottleneck_importance_latest_model_top15.png)
