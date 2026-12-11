"""Robustness tests for OpenAICompatBackend's HTTP and response handling.

The offline demo never opens a socket, so the response path had zero
coverage and three defects were only found by reasoning about live runs:
a 200-with-error-body, content=null (refusal/content filter) or fenced
```json output crashed the whole pipeline (KeyError/TypeError escaping
complete_json before any end-of-run artifact was written); transient
429/5xx HTTP errors were the one class excluded from the single retry;
and an unset api_key_env silently sent unauthenticated calls to a paid
endpoint (401 per call -> all-unresolved garbage contract). These tests
pin the hardened behavior; urlopen is patched throughout, no network.
"""

import io
import json
import os
import sys
import unittest
import urllib.error
from unittest.mock import patch

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from refinefsm.llm_auditor import (AnthropicCompatBackend, BackendError,
                                   OpenAICompatBackend)

# a local endpoint: anonymous operation must stay allowed (vLLM/Ollama)
LOCAL_BASE_URL = "http://127.0.0.1:8000/v1"


class _FakeResponse:
    """Mirrors exactly what complete_json uses from urllib's response: a
    context manager exposing .status and .read() -> bytes."""

    def __init__(self, body, status=200):
        self.status = status
        self._raw = body if isinstance(body, (bytes, bytearray)) \
            else json.dumps(body).encode()

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _completion(content):
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 5},
    }


def _http_error(code):
    return urllib.error.HTTPError(
        LOCAL_BASE_URL + "/chat/completions", code, "error", None,
        io.BytesIO(json.dumps({"error": {"message": f"http {code}"}}).encode()))


def _backend(**overrides):
    kwargs = dict(base_url=LOCAL_BASE_URL, model="test-model")
    kwargs.update(overrides)
    return OpenAICompatBackend(**kwargs)


class TestResponseShapeGuard(unittest.TestCase):

    def _complete(self, body):
        backend = _backend()
        with patch("urllib.request.urlopen",
                   return_value=_FakeResponse(body)) as urlopen_mock:
            result = backend.complete_json(
                "explain_classification", {"classification": {"category": "x"}})
            return result, urlopen_mock

    def test_200_without_choices_is_backend_error(self):
        # 200-with-error-body must not leak KeyError through the pipeline
        with self.assertRaises(BackendError) as cm:
            self._complete({"id": "chatcmpl-1", "object": "chat.completion"})
        msg = str(cm.exception)
        self.assertIn("200", msg)       # HTTP status is included
        self.assertIn("choices", msg)   # names the missing shape
        self.assertIn("KeyError", msg)  # underlying class not swallowed

    def test_200_with_none_content_is_backend_error(self):
        # content=null (refusal/content filter) previously fed json.loads(None)
        with self.assertRaises(BackendError) as cm:
            self._complete(_completion(None))
        msg = str(cm.exception)
        self.assertIn("200", msg)
        self.assertIn("content", msg)
        self.assertIn("NoneType", msg)

    def test_200_with_empty_content_is_backend_error(self):
        with self.assertRaises(BackendError):
            self._complete(_completion(""))

    def test_200_with_non_json_body_is_backend_error(self):
        # a proxy/gateway 200 carrying an HTML error page
        with self.assertRaises(BackendError) as cm:
            self._complete(b"<html><body>502 Bad Gateway</body></html>")
        self.assertIn("200", str(cm.exception))
        self.assertIn("not", str(cm.exception))


class TestFenceTolerance(unittest.TestCase):

    def _complete(self, content):
        backend = _backend()
        with patch("urllib.request.urlopen",
                   return_value=_FakeResponse(_completion(content))):
            return backend.complete_json("explain_classification", {})

    def test_json_fenced_content_parses(self):
        result = self._complete(
            '```json\n{"explanation": "e", "extra_evidence": []}\n```')
        self.assertEqual(result["explanation"], "e")
        self.assertEqual(result["extra_evidence"], [])
        self.assertEqual(result["_usage"]["prompt_tokens"], 7)

    def test_bare_fenced_content_parses(self):
        result = self._complete('```\n{"explanation": "e2"}\n```')
        self.assertEqual(result["explanation"], "e2")

    def test_prose_around_json_is_trimmed_to_outermost_braces(self):
        result = self._complete(
            'Sure! Here is the JSON: {"explanation": "e3"} hope it helps')
        self.assertEqual(result["explanation"], "e3")

    def test_unparseable_text_still_degrades_to_parse_error(self):
        result = self._complete("the model refused to answer in JSON")
        self.assertIn("_parse_error", result)
        self.assertNotIn("explanation", result)


class TestRetryPolicy(unittest.TestCase):

    def test_429_then_success_retries_and_succeeds(self):
        backend = _backend()
        with patch("urllib.request.urlopen",
                   side_effect=[_http_error(429),
                                _FakeResponse(_completion('{"ok": 1}'))]) as urlopen_mock, \
                patch("refinefsm.llm_auditor.time.sleep") as sleep_mock:
            result = backend.complete_json("explain_classification", {})
        self.assertEqual(result["ok"], 1)
        self.assertEqual(urlopen_mock.call_count, 2)  # initial + one retry
        self.assertEqual(sleep_mock.call_count, 1)

    def test_three_503s_exhaust_retries(self):
        backend = _backend()
        calls = []

        def always_503(req, timeout=None):
            calls.append(req)
            raise _http_error(503)

        with patch("urllib.request.urlopen", side_effect=always_503), \
                patch("refinefsm.llm_auditor.time.sleep") as sleep_mock:
            with self.assertRaises(BackendError) as cm:
                backend.complete_json("explain_classification", {})
        msg = str(cm.exception)
        self.assertIn("503", msg)        # names the last error
        self.assertIn("3 attempt", msg)  # and the attempts made
        self.assertEqual(len(calls), 3)  # initial + 2 retries, then stop
        self.assertEqual(sleep_mock.call_count, 2)

    def test_non_transient_401_is_not_retried(self):
        backend = _backend()
        with patch("urllib.request.urlopen", side_effect=_http_error(401)) as urlopen_mock, \
                patch("refinefsm.llm_auditor.time.sleep") as sleep_mock:
            with self.assertRaises(BackendError):
                backend.complete_json("explain_classification", {})
        self.assertEqual(urlopen_mock.call_count, 1)
        self.assertEqual(sleep_mock.call_count, 0)

    def test_urlerror_exhausts_into_backend_error(self):
        backend = _backend()

        def always_down(req, timeout=None):
            raise urllib.error.URLError("connection refused")

        with patch("urllib.request.urlopen", side_effect=always_down), \
                patch("refinefsm.llm_auditor.time.sleep"):
            with self.assertRaises(BackendError) as cm:
                backend.complete_json("explain_classification", {})
        self.assertIn("3 attempt", str(cm.exception))
        self.assertIn("URLError", str(cm.exception))


class TestApiKeyFailFast(unittest.TestCase):
    """An unset api_key_env is a config error before any request for remote
    endpoints; local endpoints (vLLM/Ollama) stay anonymous."""

    ENV = "REFINEFSM_TEST_UNSET_API_KEY"

    def test_unset_key_remote_host_is_a_config_error(self):
        with patch.dict(os.environ):
            os.environ.pop(self.ENV, None)
            with self.assertRaises(ValueError) as cm:
                _backend(base_url="https://example.invalid/v1",
                         api_key_env=self.ENV)
        msg = str(cm.exception)
        self.assertIn(self.ENV, msg)
        self.assertIn("example.invalid", msg)
        self.assertIn("local endpoint", msg)

    def test_unset_key_local_host_is_allowed(self):
        with patch.dict(os.environ):
            os.environ.pop(self.ENV, None)
            self.assertEqual(_backend(api_key_env=self.ENV).name, "openai-compat")
            # ::1 is local too
            self.assertEqual(
                _backend(base_url="http://[::1]:8000/v1",
                         api_key_env=self.ENV).name, "openai-compat")

    def test_absent_api_key_env_is_allowed(self):
        self.assertEqual(
            _backend(base_url="https://example.invalid/v1").name, "openai-compat")

    def test_set_key_remote_host_is_allowed(self):
        with patch.dict(os.environ, {self.ENV: "sk-test"}):
            self.assertEqual(
                _backend(base_url="https://example.invalid/v1",
                         api_key_env=self.ENV).name, "openai-compat")


class TestAnthropicCompatBackend(unittest.TestCase):
    """The subscription endpoint speaks the Anthropic Messages protocol, not
    OpenAI chat/completions: the SAME token at the pay-per-use /api/paas/v4
    URL is billed per call and dies on balance (HTTP 429 code 1113 - the
    2026-10-10 live-blocked runs). This backend posts to {base}/v1/messages
    with a top-level system field, a required max_tokens, the
    anthropic-version header and Bearer auth (ANTHROPIC_AUTH_TOKEN form);
    everything else is inherited from the shared retry/parse pipeline.
    urlopen is patched throughout, no network."""

    KEY_ENV = "REFINEFSM_TEST_ANTHROPIC_TOKEN"
    SUB_BASE = "https://open.bigmodel.cn/api/anthropic"

    def _backend(self, **overrides):
        kwargs = dict(base_url=self.SUB_BASE, model="glm-5.1",
                      api_key_env=self.KEY_ENV)
        kwargs.update(overrides)
        return AnthropicCompatBackend(**kwargs)

    @staticmethod
    def _messages_body(text, input_tokens=11, output_tokens=7):
        return {"content": [{"type": "text", "text": text}],
                "usage": {"input_tokens": input_tokens,
                          "output_tokens": output_tokens},
                "stop_reason": "end_turn"}

    def _complete(self, body_or_text, backend=None):
        body = (self._messages_body(body_or_text)
                if isinstance(body_or_text, str) else body_or_text)
        # build the backend INSIDE the env patch: the fail-fast constructor
        # would reject the unset key before the request ever happens
        with patch.dict(os.environ, {self.KEY_ENV: "dummy-sub-token-123456"}):
            backend = backend or self._backend()
            with patch("urllib.request.urlopen",
                       return_value=_FakeResponse(body)) as urlopen_mock:
                result = backend.complete_json("explain_classification", {})
        return result, urlopen_mock

    def test_request_shape_is_messages_protocol(self):
        _, urlopen_mock = self._complete('{"explanation": "e"}')
        req = urlopen_mock.call_args[0][0]
        self.assertTrue(req.full_url.endswith("/v1/messages"),
                        f"unexpected url {req.full_url}")
        headers = {k.lower(): v for k, v in req.headers.items()}
        self.assertEqual(headers.get("authorization"), "Bearer dummy-sub-token-123456")
        self.assertEqual(headers.get("anthropic-version"), "2023-06-01")
        sent = json.loads(req.data)
        self.assertEqual(sent["model"], "glm-5.1")
        self.assertEqual(sent["max_tokens"], 16384)  # required by the protocol
        self.assertIn("system", sent)                # top-level, not a message
        self.assertEqual([m["role"] for m in sent["messages"]], ["user"])
        self.assertNotIn("response_format", sent)    # openai-only knob

    def test_content_blocks_parse_with_token_mapping(self):
        result, _ = self._complete('{"explanation": "e"}')
        self.assertEqual(result["explanation"], "e")
        # anthropic names them input/output; the log speaks prompt/completion
        self.assertEqual(result["_usage"]["prompt_tokens"], 11)
        self.assertEqual(result["_usage"]["completion_tokens"], 7)

    def test_thinking_block_before_text_is_tolerated(self):
        body = {"content": [
            {"type": "thinking", "thinking": "reasoning..."},
            {"type": "text", "text": '{"explanation": "after-thought"}'},
        ], "usage": {"input_tokens": 3, "output_tokens": 4}}
        result, _ = self._complete(body)
        self.assertEqual(result["explanation"], "after-thought")

    def test_fenced_and_prose_answers_still_parse(self):
        result, _ = self._complete('```json\n{"explanation": "f"}\n```')
        self.assertEqual(result["explanation"], "f")
        result, _ = self._complete('Sure: {"explanation": "p"} done')
        self.assertEqual(result["explanation"], "p")

    def test_200_with_error_body_is_backend_error(self):
        with self.assertRaises(BackendError) as cm:
            self._complete({"type": "error",
                            "error": {"type": "overloaded_error"}})
        self.assertIn("content[].text", str(cm.exception))

    def test_empty_content_list_is_backend_error(self):
        with self.assertRaises(BackendError) as cm:
            self._complete({"content": [], "usage": {}})
        self.assertIn("refusal", str(cm.exception))

    def test_529_overloaded_is_transient(self):
        # Anthropic's overloaded status, absent from the openai code set
        with patch.dict(os.environ, {self.KEY_ENV: "t"}):
            backend = self._backend()
            with patch("urllib.request.urlopen",
                       side_effect=[_http_error(529),
                                    _FakeResponse(self._messages_body('{"ok": 1}'))]) as m, \
                    patch("refinefsm.llm_auditor.time.sleep"):
                result = backend.complete_json("explain_classification", {})
        self.assertEqual(result["ok"], 1)
        self.assertEqual(m.call_count, 2)

    def test_unset_key_remote_host_is_config_error(self):
        # the fail-fast guard is inherited from the openai constructor
        with patch.dict(os.environ):
            os.environ.pop(self.KEY_ENV, None)
            with self.assertRaises(ValueError) as cm:
                self._backend()
        self.assertIn("bigmodel.cn", str(cm.exception))

    def test_make_auditor_builds_anthropic_from_config(self):
        import types
        from refinefsm.llm_auditor import make_auditor
        schemas_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "schemas")
        cfg = types.SimpleNamespace(llm={
            "backend": "anthropic-compat",
            "base_url": self.SUB_BASE, "model": "glm-5.1",
            "api_key_env": self.KEY_ENV, "temperature": 0.0,
            "timeout_s": 300.0, "max_tokens": 4096,
        })
        with patch.dict(os.environ, {self.KEY_ENV: "t"}):
            auditor = make_auditor(cfg, self.id(), schemas_dir)
        self.assertIsInstance(auditor.backend, AnthropicCompatBackend)
        self.assertEqual(auditor.backend.max_tokens, 4096)


if __name__ == "__main__":
    unittest.main()
