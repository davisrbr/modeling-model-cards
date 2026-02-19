import unittest
from pathlib import Path

import pandas as pd

from scripts.collect_benchmarks import (
    LlmParseResult,
    SourceSpec,
    _guess_header_row_count,
    _llm_cache_fingerprint,
    _llm_cache_path,
    _maybe_promote_numeric_header_row,
    _parse_numeric,
    _parse_rating_percentile_pairs,
    _records_from_llm,
    _salvage_llm_records,
    _split_concatenated_headers,
    _strip_footnote_markers,
)


class TestCollectBenchmarksHelpers(unittest.TestCase):
    def test_strip_footnote_markers_preserves_and_strips_expected_tokens(self) -> None:
        self.assertEqual(_strip_footnote_markers("MATH5"), "MATH")
        self.assertEqual(_strip_footnote_markers("GPT-43"), "GPT-4")
        self.assertEqual(_strip_footnote_markers("AI2"), "AI2")
        self.assertEqual(_strip_footnote_markers("Qwen2"), "Qwen2")
        self.assertEqual(_strip_footnote_markers("Amharic (n=77)"), "Amharic (n=77)")

    def test_parse_numeric_handles_units_and_filters_non_metrics(self) -> None:
        self.assertEqual(_parse_numeric("98.2%"), (98.2, "%"))
        self.assertEqual(_parse_numeric("120 min"), (120.0, "min"))
        self.assertEqual(_parse_numeric("2 hr"), (2.0, "hr"))
        self.assertEqual(_parse_numeric("3x"), (3.0, "x"))
        self.assertEqual(_parse_numeric("0.75"), (0.75, None))
        self.assertEqual(_parse_numeric("5-shot"), (None, None))
        self.assertEqual(_parse_numeric("pass@1"), (None, None))
        self.assertEqual(_parse_numeric("Top-5"), (None, None))

    def test_parse_rating_percentile_pairs_extracts_codeforces_pairs(self) -> None:
        pairs = _parse_rating_percentile_pairs(
            benchmark="CodeForces",
            row_label="CodeForces (rating / percentile)",
            value_raw="2056 / 98.2%",
        )
        self.assertIsNotNone(pairs)
        assert pairs is not None
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0], ("CodeForces rating", 2056.0, "rating", "2056"))
        self.assertEqual(pairs[1], ("CodeForces percentile", 98.2, "%", "98.2%"))
        self.assertIsNone(
            _parse_rating_percentile_pairs(
                benchmark="MMLU",
                row_label="accuracy",
                value_raw="90.1%",
            )
        )

    def test_salvage_llm_records_recovers_partial_records_payload(self) -> None:
        blob = '{"records":[{"id":1},{"id":2},'
        salvaged = _salvage_llm_records(blob)
        self.assertEqual(salvaged, [{"id": 1}, {"id": 2}])
        self.assertIsNone(_salvage_llm_records("not json"))

    def test_maybe_promote_numeric_header_row_promotes_seq_len_headers(self) -> None:
        df = pd.DataFrame(
            [
                ["", "512", "1,024", "2048"],
                ["MMLU", "74.0", "75.1", "76.2"],
            ],
            columns=["benchmark", "col_1", "col_2", "col_3"],
        )
        out = _maybe_promote_numeric_header_row(df)
        self.assertEqual(list(out.columns), ["benchmark", "seq_len=512", "seq_len=1024", "seq_len=2048"])
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["benchmark"], "MMLU")

    def test_guess_header_row_count_keeps_benchmark_label_rows_in_body(self) -> None:
        df = pd.DataFrame(
            [
                ["Benchmark", "Model A", "Model B"],
                ["MMMU (validation)", "", ""],
                ["", "61.2", "66.8"],
            ]
        )
        self.assertEqual(_guess_header_row_count(df), 1)

    def test_split_concatenated_headers_fills_blank_following_columns(self) -> None:
        headers = ["Model", "A B C", "col_2", "col_3"]
        self.assertEqual(_split_concatenated_headers(headers), ["Model", "A", "B", "C"])

    def test_llm_cache_fingerprint_changes_with_model_or_prompt(self) -> None:
        cache_path = Path("data/processed/llm_cache/test/pages_0001-0002.json")
        parts_a = [{"text": "prompt-a"}, {"text": "body-a"}]
        parts_b = [{"text": "prompt-b"}, {"text": "body-a"}]
        fp1 = _llm_cache_fingerprint(
            cache_path=cache_path,
            llm_provider="gemini",
            llm_model="gemini-2.5-pro",
            parts=parts_a,
        )
        fp2 = _llm_cache_fingerprint(
            cache_path=cache_path,
            llm_provider="gemini",
            llm_model="gemini-2.5-pro",
            parts=parts_b,
        )
        fp3 = _llm_cache_fingerprint(
            cache_path=cache_path,
            llm_provider="openai",
            llm_model="gpt-5.2",
            parts=parts_a,
        )
        self.assertNotEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)
        self.assertNotEqual(_llm_cache_path(cache_path, fingerprint=fp1), _llm_cache_path(cache_path, fingerprint=fp2))

    def test_records_from_llm_includes_parse_and_evidence_fields(self) -> None:
        source = SourceSpec(
            source_id="s1",
            provider="OpenAI",
            released="2026-01-01",
            url="https://example.com",
            format="pdf",
            fetch_via=None,
            models=(),
        )
        parse_result = LlmParseResult(
            records=[],
            cache_path=Path("cache.json"),
            cache_fingerprint="abc123",
            salvaged=True,
            parse_attempts=2,
            parse_errors=1,
            used_legacy_cache=False,
        )
        rows = _records_from_llm(
            llm_records=[
                {
                    "model_reported": "gpt-5.2",
                    "benchmark": "MMLU",
                    "row_label": "5-shot",
                    "value": 88.1,
                    "unit": "%",
                    "page": 7,
                    "table_ref": "Table 3",
                    "evidence_snippet": "MMLU 5-shot 88.1%",
                }
            ],
            source=source,
            extraction_method="llm_openai_gpt_5_2_pdf",
            llm_provider="openai",
            llm_model="gpt-5.2",
            parse_result=parse_result,
            chunk_id="pages_0001-0008",
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["llm_evidence_snippet"], "MMLU 5-shot 88.1%")
        self.assertTrue(row["llm_parse_salvaged"])
        self.assertEqual(row["llm_parse_cache_fingerprint"], "abc123")
        self.assertEqual(row["llm_provider"], "openai")
        self.assertEqual(row["llm_model"], "gpt-5.2")


if __name__ == "__main__":
    unittest.main()
