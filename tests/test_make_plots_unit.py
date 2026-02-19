import unittest

from analysis.make_plots import _provider_panel_specs


class TestMakePlotsHelpers(unittest.TestCase):
    def test_provider_panel_specs_combines_qwen_and_deepseek(self) -> None:
        specs = _provider_panel_specs(["Google", "Qwen", "DeepSeek", "OpenAI"])
        self.assertEqual(
            specs,
            [
                ("Google", ["Google"]),
                ("Qwen + DeepSeek", ["Qwen", "DeepSeek"]),
                ("OpenAI", ["OpenAI"]),
            ],
        )

    def test_provider_panel_specs_preserves_single_groups(self) -> None:
        specs = _provider_panel_specs(["Anthropic", "OpenAI"])
        self.assertEqual(specs, [("Anthropic", ["Anthropic"]), ("OpenAI", ["OpenAI"])])


if __name__ == "__main__":
    unittest.main()
