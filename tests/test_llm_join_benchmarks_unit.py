import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from scripts.llm_join_benchmarks import (
    JOIN_BENCH_COL,
    JOIN_KEY_COLS,
    JOIN_ROW_LABEL_COL,
    JOIN_UNIT_COL,
    _apply_join_map,
    _batch_items,
    _cache_path_for_items,
    _fallback_mapping,
    _merge_maps,
    _pick_join_cols,
    _prepare_join_inputs,
    _run_batch_with_retry,
)


class TestLlmJoinBenchmarksHelpers(unittest.TestCase):
    def test_pick_join_cols_prefers_llm_columns(self) -> None:
        df = pd.DataFrame({"benchmark_llm": ["MMLU"], "benchmark": ["fallback"], "row_label_llm": ["all"]})
        bench_col, row_label_col = _pick_join_cols(df)
        self.assertEqual(bench_col, "benchmark_llm")
        self.assertEqual(row_label_col, "row_label_llm")

    def test_pick_join_cols_raises_when_no_benchmark_column_exists(self) -> None:
        with self.assertRaises(ValueError):
            _pick_join_cols(pd.DataFrame({"row_label": ["x"]}))

    def test_prepare_join_inputs_creates_clean_join_columns(self) -> None:
        df = pd.DataFrame({"benchmark": ["  MMLU  "], "row_label": ["  all  "], "unit": ["  %  "]})
        out = _prepare_join_inputs(df)
        self.assertEqual(out[JOIN_BENCH_COL].tolist(), ["MMLU"])
        self.assertEqual(out[JOIN_ROW_LABEL_COL].tolist(), ["all"])
        self.assertEqual(out[JOIN_UNIT_COL].tolist(), ["%"])

    def test_batch_items_honors_batch_size(self) -> None:
        items = [{"id": str(i), "benchmark": f"Bench {i}", "row_label": "", "unit": "%"} for i in range(5)]
        batches = list(
            _batch_items(
                items,
                prompt="join prompt",
                max_output_tokens=512,
                batch_size=2,
                token_threshold=0,
            )
        )
        self.assertEqual([len(b) for b in batches], [2, 2, 1])

    def test_batch_items_validates_token_threshold_budget(self) -> None:
        items = [{"id": "0", "benchmark": "MMLU", "row_label": "", "unit": "%"}]
        with self.assertRaises(ValueError):
            list(
                _batch_items(
                    items,
                    prompt="join prompt",
                    max_output_tokens=900,
                    batch_size=10,
                    token_threshold=900,
                )
            )

    def test_run_batch_with_retry_falls_back_for_entire_batch_on_error(self) -> None:
        items = [
            {"id": "0", "benchmark": "MMLU", "row_label": "", "unit": "%"},
            {"id": "1", "benchmark": "GPQA", "row_label": "", "unit": "%"},
        ]
        with mock.patch("scripts.llm_join_benchmarks._run_batch", side_effect=RuntimeError("boom")):
            out = _run_batch_with_retry(
                client=mock.Mock(),
                prompt="prompt",
                items=items,
                max_output_tokens=256,
                max_retries=2,
                fallback_on_error=True,
            )
        self.assertEqual(out, [_fallback_mapping(items[0]), _fallback_mapping(items[1])])

    def test_merge_maps_deduplicates_by_join_key_using_last_row(self) -> None:
        existing = pd.DataFrame(
            [
                {
                    JOIN_BENCH_COL: "MMLU",
                    JOIN_ROW_LABEL_COL: "",
                    JOIN_UNIT_COL: "%",
                    "dataset_key": "MMLU-old",
                    "eval_key": "MMLU-old",
                }
            ]
        )
        new_rows = [
            {
                JOIN_BENCH_COL: "MMLU",
                JOIN_ROW_LABEL_COL: "",
                JOIN_UNIT_COL: "%",
                "dataset_key": "MMLU-new",
                "eval_key": "MMLU-new",
            }
        ]
        out = _merge_maps(existing, new_rows)
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["dataset_key"], "MMLU-new")

    def test_cache_path_for_items_changes_with_model_or_prompt(self) -> None:
        items = [{"id": "0", "benchmark": "MMLU", "row_label": "", "unit": "%"}]
        p1 = _cache_path_for_items(Path("/tmp"), items=items, prompt="prompt a", model="gemini-2.5-pro")
        p2 = _cache_path_for_items(Path("/tmp"), items=items, prompt="prompt b", model="gemini-2.5-pro")
        p3 = _cache_path_for_items(Path("/tmp"), items=items, prompt="prompt a", model="gpt-5.2")
        self.assertNotEqual(p1, p2)
        self.assertNotEqual(p1, p3)

    def test_apply_join_map_fills_missing_dataset_and_eval_with_benchmark_input(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "source_id": "s1",
                    JOIN_BENCH_COL: "MMLU",
                    JOIN_ROW_LABEL_COL: "",
                    JOIN_UNIT_COL: "%",
                }
            ]
        )
        out_map = pd.DataFrame(
            [
                {
                    JOIN_BENCH_COL: "MMLU",
                    JOIN_ROW_LABEL_COL: "",
                    JOIN_UNIT_COL: "%",
                    "dataset_key": None,
                    "eval_key": None,
                    "elicitation_type": None,
                    "elicitation_shots": None,
                    "metric": None,
                }
            ]
        )
        joined = _apply_join_map(df, out_map)
        self.assertEqual(joined.loc[0, "benchmark_join_llm_dataset"], "MMLU")
        self.assertEqual(joined.loc[0, "benchmark_join_llm_eval"], "MMLU")
        self.assertTrue(set(JOIN_KEY_COLS).issubset(joined.columns))


if __name__ == "__main__":
    unittest.main()
