"""Verify bounded retries for paired VQA and ordinary model responses."""

from dataclasses import replace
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

    def test_schema_is_opt_in(self):
        self.session.post.return_value = reply()
        self.client.complete(None, 'prompt', b'fixture', response_schema={'type': 'object'})
        self.assertNotIn('response_format', self.payloads()[0])

    def test_truncation_returns_to_annotation_without_replaying_schema_request(self):
        client = VlmClient(replace(self.client.config, structured_output=True),
                           session_factory=lambda: self.session)
        self.session.post.return_value = reply('length')
        schema = {'type': 'object'}
        with self.assertRaises(VlmOutputTruncated):
            client.complete(None, 'prompt', b'fixture', response_schema=schema,
                            json_object_on_truncation=True)
        request, = self.payloads()
        self.assertEqual(request['response_format']['json_schema']['schema'], schema)

    def test_schema_rejection_does_not_silently_change_opted_in_mode(self):
        client = VlmClient(replace(self.client.config, structured_output=True),
                           session_factory=lambda: self.session)
        self.session.post.return_value = reply(status=400)
        with self.assertRaisesRegex(RuntimeError, 'HTTP 400'):
            client.complete(None, 'prompt', b'fixture', response_schema={'type': 'object'})
        self.assertEqual(len(self.payloads()), 1)

    def test_endpoint_error_does_not_expose_the_api_key(self):
        response = reply(status=400)
        response.text = 'Unsupported schema for Bearer replace-me'
        self.session.post.return_value = response
        with self.assertRaises(RuntimeError) as fault:
            self.client.complete(None, 'prompt', b'fixture')
        self.assertIn('Unsupported schema for Bearer [redacted]', str(fault.exception))
        self.assertNotIn('replace-me', str(fault.exception))

    def test_truncated_json_is_never_accepted_as_success(self):
        with self.assertRaises(VlmOutputTruncated):
            self.complete(reply("length"), reply("length"), reply("length"), grouped=True)
        self.assertEqual(len(self.payloads()), 3)
