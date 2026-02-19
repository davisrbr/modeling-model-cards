import unittest
from unittest import mock

from scripts.llm_openai import (
    OpenAIClient,
    OpenAIConfig,
    OpenAIJsonError,
    _parts_to_responses_content,
)


class TestLlmOpenAiHelpers(unittest.TestCase):
    def test_parts_to_responses_content_supports_text_image_and_pdf(self) -> None:
        parts = [
            {"text": "extract rows"},
            {"inline_data": {"mime_type": "image/png", "data": "aW1n"}},
            {"inline_data": {"mime_type": "application/pdf", "data": "cGRm"}},
        ]

        content = _parts_to_responses_content(parts)

        self.assertEqual(content[0], {"type": "input_text", "text": "extract rows"})
        self.assertEqual(content[1]["type"], "input_image")
        self.assertTrue(content[1]["image_url"].startswith("data:image/png;base64,"))
        self.assertEqual(content[2]["type"], "input_file")
        self.assertEqual(content[2]["filename"], "attachment.pdf")
        self.assertTrue(content[2]["file_data"].startswith("data:application/pdf;base64,"))

    def test_generate_json_rejects_inline_binary_parts_for_chat_completions(self) -> None:
        client = OpenAIClient(OpenAIConfig(api_key="k", model="gpt-4o-mini"))

        with self.assertRaises(ValueError):
            client.generate_json(parts=[{"inline_data": {"mime_type": "application/pdf", "data": "abc"}}])

    def test_generate_json_raises_openai_json_error_with_payload_context(self) -> None:
        client = OpenAIClient(OpenAIConfig(api_key="k", model="gpt-5.2", use_responses=True))
        bad_payload = {
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "records: ??? not json"}],
                }
            ]
        }

        with mock.patch.object(client, "_request", return_value=bad_payload):
            with self.assertRaises(OpenAIJsonError) as ctx:
                client.generate_json(parts=[{"text": "return json"}])

        err = ctx.exception
        self.assertIn("not json", err.raw_text)
        self.assertEqual(err.blob, "records: ??? not json")


if __name__ == "__main__":
    unittest.main()
