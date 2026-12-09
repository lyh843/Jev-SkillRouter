import io
import json
import os
import unittest
from dataclasses import replace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlsplit

from skill_router.llm import LLMClient, LLMError


class LLMProtocolTests(unittest.TestCase):
    def client(self, model="jev-1.13.0", base="https://example.test/v1"):
        with patch.dict(os.environ, {
            "TEST_LLM_API_KEY": "secret-placeholder",
            "TEST_LLM_BASE_URL": base,
            "TEST_LLM_MODEL": model,
        }):
            return LLMClient.from_env("TEST", timeout=1)

    def test_native_choice_request_and_metadata(self):
        state = {"ticket": "Exchange shoes in the wrong size"}
        criteria = {"returns": "Exchange an item", "billing": "Resolve a payment"}
        answer = {"type": "choice", "choice": "returns", "confidence": 0.8,
                  "probabilities": {"returns": 0.9, "billing": 0.1}}

        def server(request, timeout):
            self.assertEqual(request.get_header("Authorization"), "Bearer secret-placeholder")
            body = json.loads(request.data)
            # The former chat payload must fail against this native-only server.
            self.assertNotIn("messages", body)
            self.assertEqual(body["state"], state)
            question = body["questions"]["decision"]
            self.assertEqual(question, {"type": "choice", "instructions": "Which team?", "criteria": criteria})
            return io.BytesIO(json.dumps({
                "model": "jev-1.13.0", "answers": {"decision": answer},
                "usage": {"input_tokens": 100, "output_tokens": 20},
            }).encode())

        for base, path in (
            ("https://example.test", "/v1/systemone"),
            ("https://example.test/v1/", "/v1/systemone"),
            ("https://example.test/gateway/v1", "/gateway/v1/systemone"),
            ("https://example.test/gateway/v1/chat/completions", "/gateway/v1/systemone"),
            ("https://example.test/gateway/v1/systemone", "/gateway/v1/systemone"),
        ):
            with self.subTest(base=base), patch("skill_router.llm.urlopen", side_effect=server) as send:
                client = self.client(base=base)
                result = client.choose("Which team?", state, criteria)
                self.assertEqual(urlsplit(send.call_args.args[0].full_url).path, path)
                self.assertEqual(result.choice, "returns")
                self.assertEqual(result.confidence, 0.8)
                self.assertEqual(result.probabilities, answer["probabilities"])
                self.assertEqual(result.usage, {"input_tokens": 100, "output_tokens": 20})
                self.assertEqual(result.model, "jev-1.13.0")
                with self.assertRaisesRegex(LLMError, "does not generate"):
                    client.ask_json("Generate a policy")
                self.assertEqual(send.call_count, 1)

    def test_chat_generation_and_choice(self):
        client = self.client(model="chat-model")
        payloads = []

        def server(request, timeout):
            self.assertEqual(urlsplit(request.full_url).path, "/v1/chat/completions")
            payloads.append(json.loads(request.data))
            text = '{"above":"DOWN","below":"UP"}' if len(payloads) == 1 else '```json\n{"choice":"returns"}\n```'
            return io.BytesIO(json.dumps({
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 8},
            }).encode())

        with patch("skill_router.llm.urlopen", side_effect=server):
            self.assertEqual(client.ask_json("Generate"), {"above": "DOWN", "below": "UP"})
            result = client.choose("Which team?", "Wrong shoes", {"returns": "Exchange shoes"})
        self.assertEqual(result.choice, "returns")
        self.assertIsNone(result.confidence)
        self.assertEqual(result.usage, {"input_tokens": 50, "output_tokens": 8})
        self.assertTrue(all("messages" in payload and "questions" not in payload for payload in payloads))

    def test_invalid_decisions_are_rejected(self):
        valid = {"type": "choice", "choice": "a", "confidence": 0.8, "probabilities": {"a": 0.9, "b": 0.1}}
        mutations = [
            {"choice": "unknown"}, {"choice": ["a"]}, {"type": "noul"}, {"confidence": True},
            {"confidence": float("nan")}, {"probabilities": {"a": 0.9}},
            {"probabilities": {"a": 0.1, "b": 0.9}}, {"probabilities": {"a": 0.9, "b": 0.9}},
            {"probabilities": {"a": float("nan"), "b": 0.1}},
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                response = {"answers": {"decision": {**valid, **mutation}}}
                with patch("skill_router.llm.urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
                    with self.assertRaises(LLMError):
                        self.client().choose("Pick", "state", {"a": "A", "b": "B"})

    def test_deepseek_effort_and_usage(self):
        client = self.client(model="deepseek-flash")

        def server(request, timeout):
            body = json.loads(request.data)
            self.assertEqual(body["reasoning_effort"], effort)
            self.assertEqual(body["model"], "deepseek-flash")
            return io.BytesIO(json.dumps({
                "choices": [{"message": {"content": '{"choice":"a"}'}}],
                "usage": {
                    "prompt_tokens": 100, "completion_tokens": 20,
                    "prompt_cache_hit_tokens": 80, "prompt_cache_miss_tokens": 20,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                },
            }).encode())

        for effort in ("low", "high"):
            with self.subTest(effort=effort), patch("skill_router.llm.urlopen", side_effect=server):
                result = replace(client, reasoning_effort=effort).choose("Pick", "state", {"a": "A"})
                self.assertEqual(result.usage, {
                    "input_tokens": 100, "output_tokens": 20,
                    "prompt_cache_hit_tokens": 80, "prompt_cache_miss_tokens": 20, "reasoning_tokens": 12,
                })
        with patch("skill_router.llm.urlopen") as send:
            with self.assertRaises(LLMError):
                replace(client, reasoning_effort="invalid").choose("Pick", "state", {"a": "A"})
            send.assert_not_called()

    def test_server_errors_are_safe_and_do_not_fall_back(self):
        client = self.client()
        error = HTTPError(client.endpoint, 400, "Bad Request", {}, io.BytesIO(b"secret-placeholder"))
        responses = [error, io.BytesIO(b'{"error":{"message":"secret-placeholder"}}'), io.BytesIO(b"not JSON")]
        for response in responses:
            with self.subTest(response_type=type(response).__name__):
                mocked = {"side_effect": response} if isinstance(response, HTTPError) else {"return_value": response}
                with patch("skill_router.llm.urlopen", **mocked) as send:
                    with self.assertRaises(LLMError) as raised:
                        client.choose("Pick", "state", {"a": "A"})
                    self.assertNotIn("secret-placeholder", str(raised.exception))
                    self.assertNotIn("example.test", str(raised.exception))
                    self.assertEqual(send.call_count, 1)


if __name__ == "__main__":
    unittest.main()
