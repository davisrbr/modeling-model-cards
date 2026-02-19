import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.run_eci_metadata_importance import (
    _is_metadata_feature,
    _loo_predictions_with_coefficients,
    _meta_group,
    _parse_bool,
    _parse_run_config,
    _read_alpha,
)


class TestEciMetadataImportanceHelpers(unittest.TestCase):
    def test_parse_run_config_ignores_non_key_value_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run_config.txt"
            path.write_text(
                "\n".join(
                    [
                        "alpha=10",
                        "missingness_features=true",
                        "line without equals",
                        " ",
                        "provider_min_count=2",
                    ]
                )
            )
            cfg = _parse_run_config(path)

        self.assertEqual(cfg["alpha"], "10")
        self.assertEqual(cfg["missingness_features"], "true")
        self.assertEqual(cfg["provider_min_count"], "2")
        self.assertNotIn("line without equals", cfg)

    def test_parse_bool_handles_truthy_and_falsey_inputs(self) -> None:
        self.assertTrue(_parse_bool("true"))
        self.assertTrue(_parse_bool(" YES "))
        self.assertFalse(_parse_bool("0"))
        self.assertFalse(_parse_bool("no"))

    def test_read_alpha_supports_plain_and_key_value_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_plain = Path(td) / "plain.txt"
            p_plain.write_text("12.5")
            p_kv = Path(td) / "kv.txt"
            p_kv.write_text("alpha=19.95")

            self.assertAlmostEqual(_read_alpha(p_plain), 12.5, places=8)
            self.assertAlmostEqual(_read_alpha(p_kv), 19.95, places=8)

    def test_metadata_feature_grouping(self) -> None:
        self.assertTrue(_is_metadata_feature("provider__openai"))
        self.assertTrue(_is_metadata_feature("release_date_days_since_origin"))
        self.assertFalse(_is_metadata_feature("MMLU"))

        self.assertEqual(_meta_group("provider__openai"), "provider")
        self.assertEqual(_meta_group("release_date_known"), "release_date")
        self.assertEqual(_meta_group("MMLU"), "non_metadata")

    def test_loo_predictions_with_coefficients_keeps_dropped_features_with_zero_coef(self) -> None:
        dataset = pd.DataFrame(
            {
                "eci": [1.0, 2.0, 3.0],
                "a": [0.0, 1.0, 2.0],
                "b": [np.nan, np.nan, 5.0],
            }
        )
        pred, coef = _loo_predictions_with_coefficients(dataset, feature_cols=["a", "b"], alpha=1.0)

        self.assertEqual(pred.shape[0], 3)
        self.assertFalse(np.isnan(pred).any())
        self.assertEqual(len(coef), 3 * 2)

        dropped = coef[(coef["fold"] == 2) & (coef["feature"] == "b")]
        self.assertEqual(len(dropped), 1)
        self.assertAlmostEqual(float(dropped.iloc[0]["coef"]), 0.0, places=8)


if __name__ == "__main__":
    unittest.main()
