import unittest

import pandas as pd

from analysis.run_metr_horizon_uncertainty import (
    _add_metadata_features,
    _build_dataset,
    _build_epoch_benchmark_features,
    _dedup_doc_models,
    _is_plausible_benchmark_key,
    _normalize_provider_name,
    _rescale_percent_like_benchmarks,
    _select_feature_indices,
    _select_features,
    _snap_epoch_model_to_metr_horizon,
    _standardize_benchmark_values,
)


class TestAnalysisMetrHelpers(unittest.TestCase):
    def test_normalize_provider_name_applies_aliases(self) -> None:
        self.assertEqual(_normalize_provider_name("deepmind"), "Google")
        self.assertEqual(_normalize_provider_name(" Google DeepMind "), "Google")
        self.assertEqual(_normalize_provider_name("OpenAI"), "OpenAI")

    def test_snap_epoch_model_to_metr_horizon_handles_exact_and_approximate_matches(self) -> None:
        horizon_models = {"gpt-4-0314", "o1-2024-12-17_medium", "model-preview", "foo"}

        aligned, is_approx, note = _snap_epoch_model_to_metr_horizon("foo", horizon_models)
        self.assertEqual((aligned, is_approx, note), ("foo", False, None))

        aligned, is_approx, note = _snap_epoch_model_to_metr_horizon("gpt-4-32k-0314", horizon_models)
        self.assertEqual(aligned, "gpt-4-0314")
        self.assertTrue(is_approx)
        self.assertIsNotNone(note)

        aligned, is_approx, note = _snap_epoch_model_to_metr_horizon("foo-Base", horizon_models)
        self.assertEqual((aligned, is_approx), ("foo", False))
        self.assertIn("drop -Base", str(note))

        aligned, is_approx, note = _snap_epoch_model_to_metr_horizon("model-vision-preview", horizon_models)
        self.assertEqual((aligned, is_approx), ("model-preview", False))
        self.assertIn("vision-preview", str(note))

    def test_is_plausible_benchmark_key(self) -> None:
        self.assertTrue(_is_plausible_benchmark_key("MMLU"))
        self.assertTrue(_is_plausible_benchmark_key("ARC-AGI-2"))
        self.assertFalse(_is_plausible_benchmark_key("12345"))
        self.assertFalse(_is_plausible_benchmark_key(""))

    def test_dedup_doc_models_keeps_provider_model_rows(self) -> None:
        doc_models = pd.DataFrame(
            [
                {"source_id": "s1", "model_reported": "Model A", "provider_model": False},
                {"source_id": "s1", "model_reported": "Model A", "provider_model": True},
                {"source_id": "s2", "model_reported": "Model B", "provider_model": False},
            ]
        )
        deduped = _dedup_doc_models(doc_models)
        self.assertEqual(len(deduped), 2)
        row = deduped[(deduped["source_id"] == "s1") & (deduped["model_reported"] == "Model A")].iloc[0]
        self.assertTrue(bool(row["provider_model"]))

    def test_rescale_percent_like_benchmarks(self) -> None:
        df = pd.DataFrame(
            {
                "benchmark_join": ["A", "A", "B", "B"],
                "value_norm": [0.8, 80.0, 5.0, 7.0],
            }
        )
        out = _rescale_percent_like_benchmarks(df)
        a_vals = out[out["benchmark_join"] == "A"]["value_norm"].tolist()
        b_vals = out[out["benchmark_join"] == "B"]["value_norm"].tolist()
        self.assertEqual(a_vals, [0.8, 0.8])
        self.assertEqual(b_vals, [5.0, 7.0])

    def test_standardize_benchmark_values(self) -> None:
        df = pd.DataFrame(
            {
                "benchmark_join": ["A", "A", "B", "B"],
                "value_norm": [1.0, 3.0, 10.0, 10.0],
            }
        )
        out = _standardize_benchmark_values(df, bench_col="benchmark_join", value_col="value_norm")
        a_vals = out[out["benchmark_join"] == "A"]["value_norm"].tolist()
        b_vals = out[out["benchmark_join"] == "B"]["value_norm"].tolist()
        self.assertEqual(a_vals, [-1.0, 1.0])
        self.assertEqual(b_vals, [10.0, 10.0])

    def test_add_metadata_features_adds_provider_and_release_date_columns(self) -> None:
        panel = pd.DataFrame(
            {
                "organization": ["OpenAI", "Anthropic", ""],
                "release_date": ["2024-01-01", "2024-01-11", None],
            }
        )
        out, cols, meta = _add_metadata_features(
            panel,
            include_provider_features=True,
            include_release_date_features=True,
            provider_min_count=1,
        )

        self.assertIn("provider__openai", cols)
        self.assertIn("provider__anthropic", cols)
        self.assertIn("provider__other", cols)
        self.assertEqual(float(out.loc[0, "provider__openai"]), 1.0)
        self.assertEqual(float(out.loc[2, "provider__other"]), 1.0)

        self.assertIn("release_date_days_since_origin", cols)
        self.assertIn("release_date_known", cols)
        self.assertEqual(str(meta.get("release_date_origin")), "2024-01-01")
        self.assertAlmostEqual(float(out.loc[1, "release_date_days_since_origin"]), 10.0, places=8)
        self.assertEqual(float(out.loc[2, "release_date_known"]), 0.0)

    def test_add_metadata_features_provider_min_count_buckets_rare(self) -> None:
        panel = pd.DataFrame(
            {
                "organization": ["OpenAI", "OpenAI", "Anthropic"],
                "release_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            }
        )
        out, cols, _meta = _add_metadata_features(
            panel,
            include_provider_features=True,
            include_release_date_features=False,
            provider_min_count=2,
        )
        self.assertIn("provider__openai", cols)
        self.assertIn("provider__other", cols)
        self.assertNotIn("provider__anthropic", cols)
        self.assertEqual(float(out.loc[2, "provider__other"]), 1.0)

    def test_build_dataset_metadata_only_without_doc_features(self) -> None:
        metr_targets = pd.DataFrame(
            {
                "epoch_id_model_version": ["m1", "m2"],
                "organization": ["OpenAI", "Anthropic"],
                "release_date": ["2024-01-01", "2024-01-05"],
                "time_horizon_min": [10.0, 20.0],
                "time_horizon_min_ci_low": [8.0, 16.0],
                "time_horizon_min_ci_high": [12.0, 24.0],
                "log_time_horizon_min": [2.302585, 2.995732],
                "source": ["x", "y"],
            }
        )
        benchmark_records = pd.DataFrame()
        doc_models = pd.DataFrame()
        epoch_matches = pd.DataFrame()

        dataset, mapping_log, meta = _build_dataset(
            benchmark_records=benchmark_records,
            doc_models=doc_models,
            epoch_matches=epoch_matches,
            metr_targets=metr_targets,
            match_policy="timewindow_or_full",
            provider_model_filter=True,
            join_mode="llm_dataset",
            missingness_features=True,
            include_doc_benchmark_features=False,
            provider_features=True,
            release_date_features=True,
            provider_min_count=1,
        )

        self.assertEqual(len(dataset.data), 2)
        self.assertIn("provider__openai", dataset.feature_cols)
        self.assertIn("provider__anthropic", dataset.feature_cols)
        self.assertIn("release_date_days_since_origin", dataset.feature_cols)
        self.assertEqual(dataset.data["n_doc_benchmarks_with_scores"].tolist(), [0, 0])
        self.assertFalse(dataset.data["has_doc_scores"].any())
        self.assertEqual(int(meta.get("metadata_feature_count", -1)), 4)
        self.assertTrue(mapping_log.empty)

    def test_build_epoch_benchmark_features_builds_wide_matrix(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_benchmark_data",
                    "model_canonical": "m1",
                    "benchmark_canonical": "MMLU",
                    "benchmark_join_key": "MMLU",
                    "value": 80.0,
                    "unit": "%",
                },
                {
                    "source_id": "epoch_benchmark_data",
                    "model_canonical": "m2",
                    "benchmark_canonical": "MMLU",
                    "benchmark_join_key": "MMLU",
                    "value": 70.0,
                    "unit": "%",
                },
                {
                    "source_id": "epoch_benchmark_data",
                    "model_canonical": "m1",
                    "benchmark_canonical": "HellaSwag",
                    "benchmark_join_key": "HellaSwag",
                    "value": 90.0,
                    "unit": "%",
                },
            ]
        )

        wide = _build_epoch_benchmark_features(benchmark_records, join_mode="llm_dataset")
        by_model = wide.set_index("epoch_id_model_version")
        self.assertAlmostEqual(float(by_model.loc["m1", "MMLU"]), 0.8, places=8)
        self.assertAlmostEqual(float(by_model.loc["m2", "MMLU"]), 0.7, places=8)
        self.assertAlmostEqual(float(by_model.loc["m1", "HellaSwag"]), 0.9, places=8)
        self.assertEqual(int(by_model.loc["m1", "n_doc_benchmarks_with_scores"]), 2)
        self.assertEqual(int(by_model.loc["m2", "n_doc_benchmarks_with_scores"]), 1)

    def test_build_dataset_epoch_plus_docs_uses_prefixed_feature_blocks(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_benchmark_data",
                    "source_kind": "external",
                    "model_canonical": "m1",
                    "benchmark_canonical": "MMLU",
                    "benchmark_join_key": "MMLU",
                    "value": 80.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc1",
                    "source_kind": "announcement",
                    "model_reported": "Model 1",
                    "benchmark_canonical": "MMLU",
                    "benchmark_join_key": "MMLU",
                    "value": 85.0,
                    "unit": "%",
                },
            ]
        )
        doc_models = pd.DataFrame(
            [
                {
                    "source_id": "doc1",
                    "model_reported": "Model 1",
                    "model_global": "Model 1 Global",
                    "provider_model": True,
                }
            ]
        )
        epoch_matches = pd.DataFrame(
            [
                {
                    "source_id": "doc1",
                    "model_global": "Model 1 Global",
                    "provider_model": True,
                    "epoch_id_model_version_timewindow": "m1",
                    "epoch_id_model_version_full": "m1",
                }
            ]
        )
        metr_targets = pd.DataFrame(
            [
                {
                    "epoch_id_model_version": "m1",
                    "organization": "OpenAI",
                    "release_date": "2024-01-01",
                    "time_horizon_min": 10.0,
                    "time_horizon_min_ci_low": 8.0,
                    "time_horizon_min_ci_high": 12.0,
                    "log_time_horizon_min": 2.302585,
                    "source": "x",
                }
            ]
        )

        dataset, _mapping_log, _meta = _build_dataset(
            benchmark_records=benchmark_records,
            doc_models=doc_models,
            epoch_matches=epoch_matches,
            metr_targets=metr_targets,
            match_policy="timewindow_or_full",
            provider_model_filter=True,
            join_mode="llm_dataset",
            missingness_features=False,
            include_doc_benchmark_features=True,
            include_epoch_benchmark_features=True,
            provider_features=False,
            release_date_features=False,
        )

        self.assertEqual(len(dataset.data), 1)
        self.assertIn("doc__MMLU", dataset.feature_cols)
        self.assertIn("epoch__MMLU", dataset.feature_cols)
        self.assertAlmostEqual(float(dataset.data.loc[0, "doc__MMLU"]), 0.85, places=8)
        self.assertAlmostEqual(float(dataset.data.loc[0, "epoch__MMLU"]), 0.8, places=8)
        self.assertEqual(float(dataset.data.loc[0, "n_doc_benchmarks_with_scores"]), 2.0)

    def test_select_features_uses_informative_support_not_just_density(self) -> None:
        train_x = pd.DataFrame(
            {
                "score_dense": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "score_sparse": [0.9, None, 0.8, None, 0.7, 0.6],
                "doc__A__reported": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                "doc__B__reported": [1.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                "provider__openai": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                "release_date_known": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            }
        )
        selected = _select_features(train_x, min_feature_count=1, max_features=3)
        self.assertIn("score_dense", selected)
        self.assertNotIn("release_date_known", selected)
        self.assertTrue(any(name.startswith("score_") for name in selected))

    def test_select_feature_indices_drops_constant_and_imbalanced_binary_priority(self) -> None:
        x_train = pd.DataFrame(
            {
                "score_dense": [0.1, 0.2, 0.3, 0.4, 0.5],
                "score_sparse": [0.9, None, 0.8, None, 0.7],
                "reported": [1.0, 1.0, 1.0, 1.0, 0.0],
                "constant": [1.0, 1.0, 1.0, 1.0, 1.0],
            }
        ).to_numpy(float)
        selected = _select_feature_indices(x_train, min_feature_count=1, max_features=2)
        self.assertIn(0, selected)
        self.assertNotIn(3, selected)


if __name__ == "__main__":
    unittest.main()
