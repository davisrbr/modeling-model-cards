import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from scripts.llm_normalize_records import _apply_map, _cache_path_for_batch, _dedupe_llm, _run_batch_with_retry


class TestLlmNormalizeRecordsHelpers(unittest.TestCase):
    def test_apply_map_uses_mapping_and_falls_back_to_source_text(self) -> None:
        df = pd.DataFrame({"text": ["A", "B"]})
        map_df = pd.DataFrame({"text": ["A"], "normalized": ["alpha beta"]})

        out = _apply_map(
            df.copy(),
            map_df=map_df,
            key_cols=["text"],
            out_col="text_norm",
            fallback_col="text",
        )

        self.assertEqual(out["text_norm"].tolist(), ["alpha beta", "B"])

    def test_dedupe_llm_prefers_labeled_rows_when_available(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "source_kind": "announcement",
                    "source_id": "s1",
                    "provider": "p1",
                    "source_released": "2026-01-01",
                    "model_reported_llm": "Model A",
                    "benchmark_llm": "MMLU",
                    "row_label_llm": None,
                    "value": 80.0,
                    "unit": "%",
                    "llm_metric": "accuracy",
                },
                {
                    "source_kind": "announcement",
                    "source_id": "s1",
                    "provider": "p1",
                    "source_released": "2026-01-01",
                    "model_reported_llm": "Model A",
                    "benchmark_llm": "MMLU",
                    "row_label_llm": "English",
                    "value": 80.0,
                    "unit": "%",
                    "llm_metric": "accuracy",
                },
            ]
        )

        deduped, removed = _dedupe_llm(df)
        self.assertEqual(removed, 0)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped.iloc[0]["row_label_llm"], "English")

    def test_run_batch_with_retry_splits_on_batch_failure(self) -> None:
        items = [{"id": "0", "text": "A"}, {"id": "1", "text": "B"}]
        with mock.patch(
            "scripts.llm_normalize_records._run_batch",
            side_effect=[
                RuntimeError("batch failed"),
                [{"id": "0", "normalized": "A_norm"}],
                [{"id": "1", "normalized": "B_norm"}],
            ],
        ) as run_batch:
            out = _run_batch_with_retry(
                client=mock.Mock(),
                prompt="prompt",
                items=items,
                max_output_tokens=128,
                max_retries=0,
                kind="benchmark",
            )

        self.assertEqual(run_batch.call_count, 3)
        self.assertEqual(out, [{"id": "0", "normalized": "A_norm"}, {"id": "1", "normalized": "B_norm"}])

    def test_run_batch_with_retry_single_item_falls_back_to_cleaned_text(self) -> None:
        items = [{"id": "0", "text": "MATH5"}]
        with mock.patch("scripts.llm_normalize_records._run_batch", side_effect=RuntimeError("boom")):
            out = _run_batch_with_retry(
                client=mock.Mock(),
                prompt="prompt",
                items=items,
                max_output_tokens=128,
                max_retries=0,
                kind="benchmark",
            )

        self.assertEqual(out, [{"id": "0", "normalized": "MATH", "_fallback": True}])

    def test_cache_path_for_batch_changes_with_model_or_prompt(self) -> None:
        items = [{"id": "0", "text": "MMLU"}]
        p1 = _cache_path_for_batch(
            cache_dir=Path("/tmp"),
            kind="benchmark",
            model="gemini-2.5-pro",
            prompt="prompt a",
            items=items,
        )
        p2 = _cache_path_for_batch(
            cache_dir=Path("/tmp"),
            kind="benchmark",
            model="gemini-2.5-pro",
            prompt="prompt b",
            items=items,
        )
        p3 = _cache_path_for_batch(
            cache_dir=Path("/tmp"),
            kind="benchmark",
            model="gpt-5.2",
            prompt="prompt a",
            items=items,
        )
        self.assertNotEqual(p1, p2)
        self.assertNotEqual(p1, p3)


if __name__ == "__main__":
    unittest.main()
