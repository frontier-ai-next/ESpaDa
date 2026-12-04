"""Verify bounded retries for paired VQA and ordinary model responses."""

import unittest
from unittest.mock import Mock

from espada_pipeline.annotations.vlm_client import VlmClient, VlmClientConfig, VlmOutputTruncated


def reply(reason="stop", status=200):
    response = Mock(status_code=status, text="Unsupported output format")
    response.json.return_value = {"choices": [{"finish_reason": reason, "message": {"content": "{}"}}]}
    return response


class VlmRetryTest(unittest.TestCase):
    def setUp(self):
        self.session = Mock()
        self.client = VlmClient(
            VlmClientConfig("https://vlm.example/v1", "replace-me", ("test-model",), 0, 1, 3, 0, 6144),
            session_factory=lambda: self.session,
        )

    def complete(self, *replies, grouped):
        self.session.post.side_effect = replies
        return self.client.complete("system", "prompt", b"fixture", json_object_on_truncation=grouped)

    def payloads(self):
        return [call.kwargs["json"] for call in self.session.post.call_args_list]

    def test_group_retries_with_same_prompt_image_and_token_budget(self):
        self.assertEqual(self.complete(reply("length"), reply(), grouped=True), "{}")
        first, retry = self.payloads()
        self.assertNotIn("response_format", first)
        self.assertEqual(retry, {**first, "response_format": {"type": "json_object"}})

    def test_server_rejecting_json_mode_can_finish_with_ordinary_output(self):
        self.complete(reply("length"), reply(status=400), reply(), grouped=True)
        first, structured, last = self.payloads()
        self.assertEqual(first, last)
        self.assertIn("response_format", structured)

    def test_other_roles_keep_original_request_after_truncation(self):
        self.complete(reply("length"), reply(), grouped=False)
        first, retry = self.payloads()
        self.assertEqual(first, retry)
        self.assertNotIn("response_format", retry)

    def test_truncated_json_is_never_accepted_as_success(self):
        with self.assertRaises(VlmOutputTruncated):
            self.complete(reply("length"), reply("length"), reply("length"), grouped=True)
        self.assertEqual(len(self.payloads()), 3)
