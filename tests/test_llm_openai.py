"""OpenAI 兼容 Provider 测试：用本地假服务器验证真实 HTTP 往返，不依赖外网。"""

from __future__ import annotations

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from app.config import Settings
from app.llm import (
    MockProvider,
    OpenAICompatibleProvider,
    build_online_provider,
    build_provider,
)


class FakeServer:
    """最小可用的 /chat/completions 假服务，记录收到的请求。"""

    def __init__(self, reply, status: int = 200) -> None:
        self.capture: dict = {}
        capture = self.capture

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8")
                capture["path"] = self.path
                capture["auth"] = self.headers.get("Authorization")
                capture["body"] = json.loads(raw or "{}")

                body = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
                data = body.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args) -> None:  # 静音
                pass

        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


class OpenAIProviderTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.server: FakeServer | None = None

    def tearDown(self) -> None:
        if self.server is not None:
            self.server.close()

    def provider(self, reply, status: int = 200, **kwargs) -> OpenAICompatibleProvider:
        self.server = FakeServer(reply, status)
        options = {"api_key": "sk-test", "temperature": 0.2, "max_tokens": 120}
        options.update(kwargs)
        return OpenAICompatibleProvider(self.server.base_url, "test-model", **options)  # type: ignore[arg-type]

    async def test_text_reply_and_request_shape(self) -> None:
        provider = self.provider({"choices": [{"message": {"content": " 你好，我是小八。 "}}]})
        reply = await provider.chat([{"role": "user", "content": "你好"}])

        self.assertEqual(reply.text, "你好，我是小八。")
        self.assertFalse(reply.wants_tools)

        assert self.server is not None
        capture = self.server.capture
        self.assertEqual(capture["path"], "/v1/chat/completions")
        self.assertEqual(capture["auth"], "Bearer sk-test")
        self.assertEqual(capture["body"]["model"], "test-model")
        self.assertEqual(capture["body"]["temperature"], 0.2)
        self.assertEqual(capture["body"]["max_tokens"], 120)
        self.assertEqual(capture["body"]["messages"][0]["content"], "你好")
        # 没传工具时不应该出现 tools 字段
        self.assertNotIn("tools", capture["body"])

    async def test_tools_are_forwarded(self) -> None:
        provider = self.provider({"choices": [{"message": {"content": "好的"}}]})
        tools = [{"type": "function", "function": {"name": "get_forecast"}}]
        await provider.chat([{"role": "user", "content": "明天天气"}], tools=tools)

        assert self.server is not None
        body = self.server.capture["body"]
        self.assertEqual(body["tools"], tools)
        self.assertEqual(body["tool_choice"], "auto")

    async def test_tool_call_arguments_are_parsed(self) -> None:
        provider = self.provider(
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {
                                        "name": "get_forecast",
                                        "arguments": '{"day": "tomorrow"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        )
        reply = await provider.chat([{"role": "user", "content": "明天要带伞吗"}])

        self.assertTrue(reply.wants_tools)
        call = reply.tool_calls[0]
        self.assertEqual(call.id, "call_abc")
        self.assertEqual(call.name, "get_forecast")
        self.assertEqual(call.arguments, {"day": "tomorrow"})
        self.assertEqual(reply.text, "")

    async def test_tool_call_with_dict_arguments(self) -> None:
        provider = self.provider(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "count_visitors",
                                        "arguments": {"window": "7d"},
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
        )
        reply = await provider.chat([])
        self.assertEqual(reply.tool_calls[0].arguments, {"window": "7d"})
        self.assertTrue(reply.tool_calls[0].id.startswith("call_"))

    async def test_broken_arguments_do_not_crash(self) -> None:
        provider = self.provider(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": "get_forecast", "arguments": "{不是JSON"}}
                            ]
                        }
                    }
                ]
            }
        )
        reply = await provider.chat([])
        self.assertEqual(reply.tool_calls[0].arguments, {})

    async def test_missing_name_is_skipped(self) -> None:
        provider = self.provider(
            {"choices": [{"message": {"content": "好的", "tool_calls": [{"function": {}}]}}]}
        )
        reply = await provider.chat([])
        self.assertFalse(reply.wants_tools)
        self.assertEqual(reply.text, "好的")

    async def test_null_content_becomes_empty(self) -> None:
        provider = self.provider({"choices": [{"message": {"content": None}}]})
        self.assertEqual((await provider.chat([])).text, "")

    async def test_http_error_raises_with_detail(self) -> None:
        provider = self.provider({"error": "boom"}, status=500)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.chat([])
        self.assertIn("HTTP 500", str(ctx.exception))

    async def test_missing_choices_raises(self) -> None:
        provider = self.provider({"foo": "bar"})
        with self.assertRaises(RuntimeError):
            await provider.chat([])


class BuildProviderTest(unittest.TestCase):
    def test_none_provider(self) -> None:
        self.assertIsNone(build_provider(Settings(llm_provider="none")))

    def test_mock_provider(self) -> None:
        self.assertIsInstance(build_provider(Settings(llm_provider="mock")), MockProvider)

    def test_missing_api_key_degrades(self) -> None:
        settings = Settings(llm_provider="openai", llm_api_key_env="EIGHT_TEST_MISSING_KEY")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EIGHT_TEST_MISSING_KEY", None)
            self.assertIsNone(build_provider(settings))

    def test_api_key_from_env(self) -> None:
        settings = Settings(llm_provider="openai", llm_api_key_env="EIGHT_TEST_KEY")
        with mock.patch.dict(os.environ, {"EIGHT_TEST_KEY": "sk-local"}):
            provider = build_provider(settings)
        self.assertIsInstance(provider, OpenAICompatibleProvider)

    def test_ollama_needs_no_key(self) -> None:
        settings = Settings(llm_provider="ollama", llm_base_url="http://localhost:11434/v1")
        self.assertIsInstance(build_provider(settings), OpenAICompatibleProvider)

    def test_online_defaults_to_free_zhipu(self) -> None:
        # 默认联网服务是免费的智谱 GLM-4-Flash；没填 Key 时返回 None，退回本地模型
        settings = Settings()
        self.assertEqual(settings.llm_online_provider, "zhipu")
        self.assertEqual(settings.llm_online_model, "glm-4-flash")
        self.assertIn("bigmodel.cn", settings.llm_online_base_url)
        # 显式置空，避免开发机真配了 Key 时这条单测受环境影响
        with mock.patch.dict(os.environ, {"ZHIPUAI_API_KEY": ""}):
            self.assertIsNone(build_online_provider(settings))

    def test_online_zhipu_with_key(self) -> None:
        settings = Settings()
        with mock.patch.dict(os.environ, {"ZHIPUAI_API_KEY": "sk-zhipu"}):
            provider = build_online_provider(settings)
        self.assertIsInstance(provider, OpenAICompatibleProvider)

    def test_online_without_key_degrades(self) -> None:
        settings = Settings(
            llm_online_provider="openai",
            llm_online_api_key_env="EIGHT_TEST_ONLINE_KEY",
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EIGHT_TEST_ONLINE_KEY", None)
            self.assertIsNone(build_online_provider(settings))

    def test_online_with_key(self) -> None:
        settings = Settings(
            llm_online_provider="openai",
            llm_online_base_url="https://example.com/v1",
            llm_online_model="cloud-model",
            llm_online_api_key_env="EIGHT_TEST_ONLINE_KEY",
        )
        with mock.patch.dict(os.environ, {"EIGHT_TEST_ONLINE_KEY": "sk-online"}):
            provider = build_online_provider(settings)
        self.assertIsInstance(provider, OpenAICompatibleProvider)

    def test_default_is_free_local_model(self) -> None:
        # 默认配置零费用：本机 Ollama，不读 Key、不发外网请求
        settings = Settings()
        self.assertEqual(settings.llm_provider, "ollama")
        self.assertIn("127.0.0.1", settings.llm_base_url)
        self.assertIsInstance(build_provider(settings), OpenAICompatibleProvider)


if __name__ == "__main__":
    unittest.main()
