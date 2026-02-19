import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from analysis.lib.normalization import normalize_benchmark_key
from analysis.run_eci_prediction_uncertainty import (
    _add_epoch_provider_column,
    _add_metadata_features,
    _add_missingness_indicators,
    _build_eci_training_set,
    _build_doc_only_training_set,
    _build_epoch_training_set_eci_only,
    _filter_primary_metric_rows,
    _fraction_scale_benchmarks_from_epoch,
    _load_eci_targets,
    _metric_summary,
    _select_temporal_training_set,
)


class TestAnalysisEciHelpers(unittest.TestCase):
    def test_metric_summary_returns_expected_values(self) -> None:
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 4.0])
        summary = _metric_summary(y_true, y_pred)
        self.assertAlmostEqual(summary["rmse"], np.sqrt(1.0 / 3.0), places=8)
        self.assertAlmostEqual(summary["mae"], 1.0 / 3.0, places=8)
        self.assertAlmostEqual(summary["r2"], 0.5, places=8)

    def test_filter_primary_metric_rows_keeps_primary_and_drops_diagnostic(self) -> None:
        df = pd.DataFrame(
            {
                "row_label": ["accuracy", "sycophancy score", "", "details", "consistency check"],
                "llm_metric": ["", "", "", "f1", ""],
            }
        )
        out = _filter_primary_metric_rows(df)
        self.assertEqual(out["row_label"].tolist(), ["accuracy", "", "details"])

    def test_add_missingness_indicators_appends_indicator_columns(self) -> None:
        df = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
        out, feature_cols = _add_missingness_indicators(df, ["a", "b"])
        self.assertEqual(feature_cols, ["a", "b", "a__reported", "b__reported"])
        self.assertEqual(out["a__reported"].tolist(), [1.0, 0.0])
        self.assertEqual(out["b__reported"].tolist(), [0.0, 1.0])

    def test_add_missingness_indicators_avoids_dataframe_fragmentation_warning(self) -> None:
        rng = np.random.default_rng(0)
        n_rows = 6
        n_cols = 180
        data = {f"f{i}": rng.random(n_rows) for i in range(n_cols)}
        df = pd.DataFrame(data)
        df.iloc[0::2, :] = np.nan
        feature_cols = list(df.columns)

        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.PerformanceWarning)
            out, out_cols = _add_missingness_indicators(df, feature_cols)

        self.assertEqual(len(out_cols), n_cols * 2)
        self.assertTrue(all(col.endswith("__reported") for col in out_cols[n_cols:]))
        self.assertEqual(out.shape[1], n_cols * 2)

    def test_load_eci_targets_selects_and_deduplicates_targets(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m1",
                    "value": 1.2,
                    "row_label": "Org | 2024-01-01",
                },
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m1",
                    "value": 1.3,
                    "row_label": "Org | 2024-01-02",
                },
                {
                    "source_id": "other_source",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m2",
                    "value": 2.0,
                    "row_label": "Other | 2024-02-01",
                },
            ]
        )
        targets = _load_eci_targets(benchmark_records)
        self.assertEqual(targets["id_model_version"].tolist(), ["m1"])
        self.assertEqual(targets["eci"].tolist(), [1.2])
        self.assertEqual(targets["eci_release_date"].dt.strftime("%Y-%m-%d").tolist(), ["2024-01-01"])

    def test_load_eci_targets_falls_back_to_epoch_index_dates(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m_missing",
                    "value": 9.9,
                    "row_label": "Org without date",
                }
            ]
        )
        with TemporaryDirectory() as td:
            epoch_index_path = Path(td) / "epoch.csv"
            pd.DataFrame(
                [
                    {
                        "id_model_version": "m_missing",
                        "Version release date": "",
                        "Publication date": "2025-05-06",
                    }
                ]
            ).to_csv(epoch_index_path, index=False)
            targets = _load_eci_targets(benchmark_records, epoch_index_path=epoch_index_path)

        self.assertEqual(targets["eci_release_date"].dt.strftime("%Y-%m-%d").tolist(), ["2025-05-06"])

    def test_add_epoch_provider_column_uses_epoch_index_lookup(self) -> None:
        epoch_dataset = pd.DataFrame({"id_model_version": ["m1", "m2"], "eci": [1.0, 2.0]})
        with TemporaryDirectory() as td:
            epoch_index_path = Path(td) / "epoch.csv"
            pd.DataFrame(
                [
                    {"id_model_version": "m1", "Organization": "OpenAI"},
                    {"id_model_version": "m2", "Organization": "Anthropic"},
                ]
            ).to_csv(epoch_index_path, index=False)
            out = _add_epoch_provider_column(epoch_dataset, epoch_index_path=epoch_index_path)
        self.assertEqual(out["provider"].tolist(), ["OpenAI", "Anthropic"])

    def test_add_metadata_features_adds_provider_and_date_features(self) -> None:
        epoch_dataset = pd.DataFrame(
            {
                "id_model_version": ["m1", "m2", "m3"],
                "eci": [100.0, 110.0, 90.0],
                "provider": ["OpenAI", "Anthropic", ""],
                "eci_release_date": ["2024-01-01", "2024-01-11", None],
            }
        )
        doc_features = pd.DataFrame(
            {
                "provider": ["OpenAI", "DeepSeek"],
                "doc_date": ["2024-01-21", None],
            }
        )

        epoch_out, doc_out, cols, meta = _add_metadata_features(
            epoch_dataset,
            doc_features,
            include_provider_features=True,
            include_release_date_features=True,
            provider_min_count=1,
        )

        self.assertIn("provider__openai", cols)
        self.assertIn("provider__anthropic", cols)
        self.assertIn("provider__other", cols)
        self.assertEqual(float(epoch_out.loc[0, "provider__openai"]), 1.0)
        self.assertEqual(float(doc_out.loc[1, "provider__other"]), 1.0)

        self.assertIn("release_date_days_since_origin", cols)
        self.assertIn("release_date_known", cols)
        self.assertEqual(str(meta.get("release_date_origin")), "2024-01-01")
        self.assertAlmostEqual(float(epoch_out.loc[1, "release_date_days_since_origin"]), 10.0, places=8)
        self.assertEqual(float(epoch_out.loc[2, "release_date_known"]), 0.0)

    def test_add_metadata_features_provider_min_count_buckets_rare_providers(self) -> None:
        epoch_dataset = pd.DataFrame(
            {
                "id_model_version": ["m1", "m2", "m3"],
                "eci": [100.0, 110.0, 90.0],
                "provider": ["OpenAI", "OpenAI", "Anthropic"],
                "eci_release_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            }
        )
        doc_features = pd.DataFrame({"provider": ["Anthropic"], "doc_date": ["2024-01-04"]})

        epoch_out, doc_out, cols, _meta = _add_metadata_features(
            epoch_dataset,
            doc_features,
            include_provider_features=True,
            include_release_date_features=False,
            provider_min_count=2,
        )

        self.assertIn("provider__openai", cols)
        self.assertIn("provider__other", cols)
        self.assertNotIn("provider__anthropic", cols)
        self.assertEqual(float(epoch_out.loc[2, "provider__other"]), 1.0)
        self.assertEqual(float(doc_out.loc[0, "provider__other"]), 1.0)

    def test_build_epoch_training_set_eci_only_builds_expected_features(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m1",
                    "value": 1.5,
                    "unit": None,
                    "row_label": "Org | 2024-01-01",
                },
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m2",
                    "value": 2.5,
                    "unit": None,
                    "row_label": "Org | 2024-01-02",
                },
                {
                    "source_id": "epoch_benchmark_data",
                    "benchmark_canonical": "MMLU",
                    "model_canonical": "m1",
                    "value": 80.0,
                    "unit": "%",
                },
                {
                    "source_id": "epoch_benchmark_data",
                    "benchmark_canonical": "MMLU",
                    "model_canonical": "m2",
                    "value": 70.0,
                    "unit": "%",
                },
                {
                    "source_id": "epoch_benchmark_data",
                    "benchmark_canonical": "HellaSwag",
                    "model_canonical": "m1",
                    "value": 90.0,
                    "unit": "%",
                },
            ]
        )
        dataset, feature_cols = _build_epoch_training_set_eci_only(benchmark_records, join_mode="canonical")
        mmlu_key = normalize_benchmark_key("MMLU")
        hella_key = normalize_benchmark_key("HellaSwag")
        self.assertIn(mmlu_key, feature_cols)
        self.assertIn(hella_key, feature_cols)
        by_model = dataset.set_index("id_model_version")
        self.assertAlmostEqual(float(by_model.loc["m1", mmlu_key]), 0.8, places=8)
        self.assertAlmostEqual(float(by_model.loc["m2", mmlu_key]), 0.7, places=8)
        self.assertEqual(int(by_model.loc["m1", "n_benchmarks_with_scores"]), 2)
        self.assertEqual(int(by_model.loc["m2", "n_benchmarks_with_scores"]), 1)

    def test_build_doc_only_training_set_uses_release_docs_without_epoch_benchmarks(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m1",
                    "value": 100.0,
                    "unit": None,
                    "row_label": "Org | 2024-01-01",
                },
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m2",
                    "value": 110.0,
                    "unit": None,
                    "row_label": "Org | 2024-01-02",
                },
                {
                    "source_id": "doc_a",
                    "source_kind": "announcement",
                    "model_reported": "Model A",
                    "benchmark_canonical": "MMLU",
                    "value": 80.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_b",
                    "source_kind": "announcement",
                    "model_reported": "Model B",
                    "benchmark_canonical": "MMLU",
                    "value": 70.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_b",
                    "source_kind": "announcement",
                    "model_reported": "Model B",
                    "benchmark_canonical": "HellaSwag",
                    "value": 90.0,
                    "unit": "%",
                },
            ]
        )
        doc_models = pd.DataFrame(
            [
                {
                    "source_id": "doc_a",
                    "model_reported": "Model A",
                    "provider": "OpenAI",
                    "doc_date": "2024-02-01",
                    "model_global": "Model A Global",
                    "provider_model": True,
                },
                {
                    "source_id": "doc_b",
                    "model_reported": "Model B",
                    "provider": "Anthropic",
                    "doc_date": "2024-02-10",
                    "model_global": "Model B Global",
                    "provider_model": True,
                },
            ]
        )
        epoch_matches = pd.DataFrame(
            [
                {
                    "source_id": "doc_a",
                    "model_global": "Model A Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m1",
                    "epoch_id_model_version_timewindow": "m1",
                },
                {
                    "source_id": "doc_b",
                    "model_global": "Model B Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m2",
                    "epoch_id_model_version_timewindow": "m2",
                },
            ]
        )

        dataset, feature_cols = _build_doc_only_training_set(
            benchmark_records,
            doc_models,
            epoch_matches,
            join_mode="canonical",
            match_policy="full",
            min_feature_count=1,
        )
        mmlu_key = normalize_benchmark_key("MMLU")
        hella_key = normalize_benchmark_key("HellaSwag")
        self.assertIn(mmlu_key, feature_cols)
        self.assertIn(hella_key, feature_cols)
        by_model = dataset.set_index("id_model_version")
        self.assertAlmostEqual(float(by_model.loc["m1", mmlu_key]), 0.8, places=8)
        self.assertAlmostEqual(float(by_model.loc["m2", mmlu_key]), 0.7, places=8)
        self.assertAlmostEqual(float(by_model.loc["m2", hella_key]), 0.9, places=8)
        self.assertEqual(int(by_model.loc["m1", "n_benchmarks_with_scores"]), 1)
        self.assertEqual(int(by_model.loc["m2", "n_benchmarks_with_scores"]), 2)

    def test_build_eci_training_set_all_uses_union_of_external_and_doc_features(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m1",
                    "value": 100.0,
                    "unit": None,
                    "row_label": "Org | 2024-01-01",
                },
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m2",
                    "value": 110.0,
                    "unit": None,
                    "row_label": "Org | 2024-01-02",
                },
                {
                    "source_id": "doc_a",
                    "source_kind": "announcement",
                    "model_reported": "Model A",
                    "benchmark_canonical": "DocOnlyBench",
                    "value": 50.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_b",
                    "source_kind": "announcement",
                    "model_reported": "Model B",
                    "benchmark_canonical": "DocOnlyBench",
                    "value": 60.0,
                    "unit": "%",
                },
            ]
        )
        doc_models = pd.DataFrame(
            [
                {
                    "source_id": "doc_a",
                    "model_reported": "Model A",
                    "provider": "OpenAI",
                    "doc_date": "2024-02-01",
                    "model_global": "Model A Global",
                    "provider_model": True,
                },
                {
                    "source_id": "doc_b",
                    "model_reported": "Model B",
                    "provider": "Anthropic",
                    "doc_date": "2024-02-10",
                    "model_global": "Model B Global",
                    "provider_model": True,
                },
            ]
        )
        epoch_matches = pd.DataFrame(
            [
                {
                    "source_id": "doc_a",
                    "model_global": "Model A Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m1",
                    "epoch_id_model_version_timewindow": "m1",
                },
                {
                    "source_id": "doc_b",
                    "model_global": "Model B Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m2",
                    "epoch_id_model_version_timewindow": "m2",
                },
            ]
        )

        with TemporaryDirectory() as td:
            external_matrix_path = Path(td) / "external.csv"
            pd.DataFrame(
                [
                    {"model_canonical": "m1", "benchmark_join_key": "MMLU", "value_norm": 0.80},
                    {"model_canonical": "m2", "benchmark_join_key": "MMLU", "value_norm": 0.70},
                ]
            ).to_csv(external_matrix_path, index=False)

            dataset, feature_cols = _build_eci_training_set(
                benchmark_records,
                join_mode="canonical",
                train_sources="all",
                doc_models=doc_models,
                epoch_matches=epoch_matches,
                match_policy="full",
                feature_set="external_full",
                external_matrix_path=external_matrix_path,
                min_feature_count=1,
                all_feature_mode="union",
            )

        mmlu_key = normalize_benchmark_key("MMLU")
        doc_only_key = normalize_benchmark_key("DocOnlyBench")
        self.assertIn(mmlu_key, feature_cols)
        self.assertIn(doc_only_key, feature_cols)
        by_model = dataset.set_index("id_model_version")
        self.assertAlmostEqual(float(by_model.loc["m1", doc_only_key]), 0.5, places=8)
        self.assertAlmostEqual(float(by_model.loc["m2", doc_only_key]), 0.6, places=8)

    def test_build_eci_training_set_all_external_vocab_excludes_doc_only_features(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m1",
                    "value": 100.0,
                    "unit": None,
                    "row_label": "Org | 2024-01-01",
                },
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m2",
                    "value": 110.0,
                    "unit": None,
                    "row_label": "Org | 2024-01-02",
                },
                {
                    "source_id": "doc_a",
                    "source_kind": "announcement",
                    "model_reported": "Model A",
                    "benchmark_canonical": "DocOnlyBench",
                    "value": 50.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_b",
                    "source_kind": "announcement",
                    "model_reported": "Model B",
                    "benchmark_canonical": "DocOnlyBench",
                    "value": 60.0,
                    "unit": "%",
                },
            ]
        )
        doc_models = pd.DataFrame(
            [
                {
                    "source_id": "doc_a",
                    "model_reported": "Model A",
                    "provider": "OpenAI",
                    "doc_date": "2024-02-01",
                    "model_global": "Model A Global",
                    "provider_model": True,
                },
                {
                    "source_id": "doc_b",
                    "model_reported": "Model B",
                    "provider": "Anthropic",
                    "doc_date": "2024-02-10",
                    "model_global": "Model B Global",
                    "provider_model": True,
                },
            ]
        )
        epoch_matches = pd.DataFrame(
            [
                {
                    "source_id": "doc_a",
                    "model_global": "Model A Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m1",
                    "epoch_id_model_version_timewindow": "m1",
                },
                {
                    "source_id": "doc_b",
                    "model_global": "Model B Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m2",
                    "epoch_id_model_version_timewindow": "m2",
                },
            ]
        )

        with TemporaryDirectory() as td:
            external_matrix_path = Path(td) / "external.csv"
            pd.DataFrame(
                [
                    {"model_canonical": "m1", "benchmark_join_key": "MMLU", "value_norm": 0.80},
                    {"model_canonical": "m2", "benchmark_join_key": "MMLU", "value_norm": 0.70},
                ]
            ).to_csv(external_matrix_path, index=False)

            dataset, feature_cols = _build_eci_training_set(
                benchmark_records,
                join_mode="canonical",
                train_sources="all",
                doc_models=doc_models,
                epoch_matches=epoch_matches,
                match_policy="full",
                feature_set="external_full",
                external_matrix_path=external_matrix_path,
                min_feature_count=1,
                all_feature_mode="external_vocab",
            )

        mmlu_key = normalize_benchmark_key("MMLU")
        doc_only_key = normalize_benchmark_key("DocOnlyBench")
        self.assertIn(mmlu_key, feature_cols)
        self.assertNotIn(doc_only_key, feature_cols)
        by_model = dataset.set_index("id_model_version")
        self.assertTrue(pd.isna(by_model.loc["m1", mmlu_key]) is False)
        self.assertNotIn(doc_only_key, by_model.columns)

    def test_build_eci_training_set_external_vocab_plus_docmin_filters_doc_only_features(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m1",
                    "value": 100.0,
                    "unit": None,
                    "row_label": "Org | 2024-01-01",
                },
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m2",
                    "value": 110.0,
                    "unit": None,
                    "row_label": "Org | 2024-01-02",
                },
                {
                    "source_id": "doc_a",
                    "source_kind": "announcement",
                    "model_reported": "Model A",
                    "benchmark_canonical": "DocCommon",
                    "value": 50.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_b",
                    "source_kind": "announcement",
                    "model_reported": "Model B",
                    "benchmark_canonical": "DocCommon",
                    "value": 55.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_c",
                    "source_kind": "announcement",
                    "model_reported": "Model C",
                    "benchmark_canonical": "DocCommon",
                    "value": 60.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_d",
                    "source_kind": "announcement",
                    "model_reported": "Model D",
                    "benchmark_canonical": "DocCommon",
                    "value": 70.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_e",
                    "source_kind": "announcement",
                    "model_reported": "Model E",
                    "benchmark_canonical": "DocCommon",
                    "value": 80.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_a",
                    "source_kind": "announcement",
                    "model_reported": "Model A",
                    "benchmark_canonical": "DocRare",
                    "value": 65.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_b",
                    "source_kind": "announcement",
                    "model_reported": "Model B",
                    "benchmark_canonical": "DocRare",
                    "value": 66.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_c",
                    "source_kind": "announcement",
                    "model_reported": "Model C",
                    "benchmark_canonical": "DocRare",
                    "value": 67.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_d",
                    "source_kind": "announcement",
                    "model_reported": "Model D",
                    "benchmark_canonical": "DocRare",
                    "value": 68.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_a",
                    "source_kind": "announcement",
                    "model_reported": "Model A",
                    "benchmark_canonical": "MMLU",
                    "value": 99.0,
                    "unit": "%",
                },
            ]
        )
        doc_models = pd.DataFrame(
            [
                {
                    "source_id": "doc_a",
                    "model_reported": "Model A",
                    "provider": "OpenAI",
                    "doc_date": "2024-02-01",
                    "model_global": "Model A Global",
                    "provider_model": True,
                },
                {
                    "source_id": "doc_b",
                    "model_reported": "Model B",
                    "provider": "OpenAI",
                    "doc_date": "2024-02-02",
                    "model_global": "Model B Global",
                    "provider_model": True,
                },
                {
                    "source_id": "doc_c",
                    "model_reported": "Model C",
                    "provider": "Anthropic",
                    "doc_date": "2024-02-03",
                    "model_global": "Model C Global",
                    "provider_model": True,
                },
                {
                    "source_id": "doc_d",
                    "model_reported": "Model D",
                    "provider": "Anthropic",
                    "doc_date": "2024-02-04",
                    "model_global": "Model D Global",
                    "provider_model": True,
                },
                {
                    "source_id": "doc_e",
                    "model_reported": "Model E",
                    "provider": "DeepMind",
                    "doc_date": "2024-02-05",
                    "model_global": "Model E Global",
                    "provider_model": True,
                },
            ]
        )
        epoch_matches = pd.DataFrame(
            [
                {
                    "source_id": "doc_a",
                    "model_global": "Model A Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m1",
                    "epoch_id_model_version_timewindow": "m1",
                },
                {
                    "source_id": "doc_b",
                    "model_global": "Model B Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m1",
                    "epoch_id_model_version_timewindow": "m1",
                },
                {
                    "source_id": "doc_c",
                    "model_global": "Model C Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m1",
                    "epoch_id_model_version_timewindow": "m1",
                },
                {
                    "source_id": "doc_d",
                    "model_global": "Model D Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m2",
                    "epoch_id_model_version_timewindow": "m2",
                },
                {
                    "source_id": "doc_e",
                    "model_global": "Model E Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m2",
                    "epoch_id_model_version_timewindow": "m2",
                },
            ]
        )

        with TemporaryDirectory() as td:
            external_matrix_path = Path(td) / "external.csv"
            pd.DataFrame(
                [
                    {"model_canonical": "m1", "benchmark_join_key": "MMLU", "value_norm": 0.80},
                    {"model_canonical": "m2", "benchmark_join_key": "MMLU", "value_norm": 0.70},
                ]
            ).to_csv(external_matrix_path, index=False)

            dataset, feature_cols = _build_eci_training_set(
                benchmark_records,
                join_mode="canonical",
                train_sources="all",
                doc_models=doc_models,
                epoch_matches=epoch_matches,
                match_policy="full",
                feature_set="external_full",
                external_matrix_path=external_matrix_path,
                min_feature_count=1,
                all_feature_mode="external_vocab_plus_docmin",
                doc_only_min_doc_count=5,
            )

        mmlu_key = normalize_benchmark_key("MMLU")
        common_key = normalize_benchmark_key("DocCommon")
        rare_key = normalize_benchmark_key("DocRare")
        self.assertIn(mmlu_key, feature_cols)
        self.assertIn(common_key, feature_cols)
        self.assertNotIn(rare_key, feature_cols)
        by_model = dataset.set_index("id_model_version")
        self.assertAlmostEqual(float(by_model.loc["m1", mmlu_key]), 0.80, places=8)
        self.assertAlmostEqual(float(by_model.loc["m2", mmlu_key]), 0.70, places=8)
        self.assertAlmostEqual(float(by_model.loc["m1", common_key]), 0.60, places=8)
        self.assertAlmostEqual(float(by_model.loc["m2", common_key]), 0.80, places=8)

    def test_external_vocab_plus_docmin_counts_distinct_documents_not_rows(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m1",
                    "value": 100.0,
                    "unit": None,
                    "row_label": "Org | 2024-01-01",
                },
                {
                    "source_id": "epoch_capabilities_index",
                    "benchmark_canonical": "ECI",
                    "model_canonical": "m2",
                    "value": 110.0,
                    "unit": None,
                    "row_label": "Org | 2024-01-02",
                },
                {
                    "source_id": "doc_a",
                    "source_kind": "announcement",
                    "model_reported": "Model A1",
                    "benchmark_canonical": "DocTwoRows",
                    "value": 50.0,
                    "unit": "%",
                },
                {
                    "source_id": "doc_a",
                    "source_kind": "announcement",
                    "model_reported": "Model A2",
                    "benchmark_canonical": "DocTwoRows",
                    "value": 60.0,
                    "unit": "%",
                },
            ]
        )
        doc_models = pd.DataFrame(
            [
                {
                    "source_id": "doc_a",
                    "model_reported": "Model A1",
                    "provider": "OpenAI",
                    "doc_date": "2024-02-01",
                    "model_global": "Model A1 Global",
                    "provider_model": True,
                },
                {
                    "source_id": "doc_a",
                    "model_reported": "Model A2",
                    "provider": "OpenAI",
                    "doc_date": "2024-02-01",
                    "model_global": "Model A2 Global",
                    "provider_model": True,
                },
            ]
        )
        epoch_matches = pd.DataFrame(
            [
                {
                    "source_id": "doc_a",
                    "model_global": "Model A1 Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m1",
                    "epoch_id_model_version_timewindow": "m1",
                },
                {
                    "source_id": "doc_a",
                    "model_global": "Model A2 Global",
                    "provider_model": True,
                    "epoch_id_model_version_full": "m2",
                    "epoch_id_model_version_timewindow": "m2",
                },
            ]
        )

        with TemporaryDirectory() as td:
            external_matrix_path = Path(td) / "external.csv"
            pd.DataFrame(
                [
                    {"model_canonical": "m1", "benchmark_join_key": "MMLU", "value_norm": 0.80},
                    {"model_canonical": "m2", "benchmark_join_key": "MMLU", "value_norm": 0.70},
                ]
            ).to_csv(external_matrix_path, index=False)

            _dataset, feature_cols = _build_eci_training_set(
                benchmark_records,
                join_mode="canonical",
                train_sources="all",
                doc_models=doc_models,
                epoch_matches=epoch_matches,
                match_policy="full",
                feature_set="external_full",
                external_matrix_path=external_matrix_path,
                min_feature_count=1,
                all_feature_mode="external_vocab_plus_docmin",
                doc_only_min_doc_count=2,
            )

        doc_two_rows_key = normalize_benchmark_key("DocTwoRows")
        self.assertNotIn(doc_two_rows_key, feature_cols)

    def test_fraction_scale_benchmarks_from_epoch_identifies_fraction_like_benchmarks(self) -> None:
        benchmark_records = pd.DataFrame(
            [
                {
                    "source_id": "epoch_benchmark_data",
                    "benchmark_canonical": "GPQA Diamond",
                    "value": 0.62,
                    "unit": None,
                },
                {
                    "source_id": "epoch_benchmark_data",
                    "benchmark_canonical": "GPQA Diamond",
                    "value": 0.65,
                    "unit": None,
                },
                {
                    "source_id": "epoch_benchmark_data",
                    "benchmark_canonical": "MMLU",
                    "value": 74.0,
                    "unit": None,
                },
            ]
        )
        out = _fraction_scale_benchmarks_from_epoch(benchmark_records, join_mode="canonical")
        self.assertIn(normalize_benchmark_key("GPQA Diamond"), out)
        self.assertNotIn(normalize_benchmark_key("MMLU"), out)

    def test_select_temporal_training_set_strictly_filters_by_release_date(self) -> None:
        epoch_dataset = pd.DataFrame(
            [
                {"id_model_version": "m1", "eci": 1.0, "eci_release_date": "2024-01-01"},
                {"id_model_version": "m2", "eci": 2.0, "eci_release_date": "2025-01-01"},
                {"id_model_version": "m4", "eci": 2.5, "eci_release_date": "2025-06-01"},
                {"id_model_version": "m3", "eci": 3.0, "eci_release_date": "2026-01-01"},
            ]
        )
        train, meta = _select_temporal_training_set(
            epoch_dataset,
            doc_date="2025-06-01",
            target_model_id="m2",
            temporal_external_train=True,
            min_train_models=1,
            fallback_to_full=False,
        )
        # Strict inequality: m4 is on the same day as doc_date and is excluded.
        self.assertEqual(train["id_model_version"].tolist(), ["m1"])
        self.assertTrue(bool(meta["temporal_filter_applied"]))
        self.assertFalse(bool(meta["temporal_fallback_full"]))
        self.assertEqual(meta["temporal_reason"], "strict_before_doc_date")

    def test_select_temporal_training_set_can_fallback_to_full(self) -> None:
        epoch_dataset = pd.DataFrame(
            [
                {"id_model_version": "m1", "eci": 1.0, "eci_release_date": "2024-01-01"},
                {"id_model_version": "m2", "eci": 2.0, "eci_release_date": "2025-01-01"},
                {"id_model_version": "m3", "eci": 3.0, "eci_release_date": "2026-01-01"},
            ]
        )
        train, meta = _select_temporal_training_set(
            epoch_dataset,
            doc_date="2025-06-01",
            target_model_id="m2",
            temporal_external_train=True,
            min_train_models=2,
            fallback_to_full=True,
        )
        self.assertCountEqual(train["id_model_version"].tolist(), ["m1", "m3"])
        self.assertTrue(bool(meta["temporal_fallback_full"]))


if __name__ == "__main__":
    unittest.main()
