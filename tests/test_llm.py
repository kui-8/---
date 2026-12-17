"""MockProvider 的单元测试：脚本顺序、工具调用消息格式、消息记录。"""

from __future__ import annotations

import json
import unittest

from app.llm import MockProvider, Reply, ToolCall


class MockProviderTest(unittest.IsolatedAsyncioTestCase):
    async def test_default_reply(self) -> None:
        provider = MockProvider()
        reply = await provider.chat([{"role": "user", "content": "你好"}])
        self.assertEqual(reply.text, "这是模拟回答。")
        self.assertFalse(reply.wants_tools)

    async def test_script_is_consumed_in_order(self) -> None:
        provider = MockProvider(
            script=[Reply(text="第一句"), Reply(text="第二句")]
        )
        self.assertEqual((await provider.chat([])).text, "第一句")
        self.assertEqual((await provider.chat([])).text, "第二句")
        self.assertEqual(provider.remaining, 0)
        # 脚本用完后回落到默认回答，而不是报错
        self.assertEqual((await provider.chat([])).text, "这是模拟回答。")

    async def test_tool_then_answer(self) -> None:
        provider = MockProvider.tool_then_answer(
            "get_forecast", {"day": "tomorrow"}, "明天晴，记得保暖。"
        )
        first = await provider.chat([])
        self.assertTrue(first.wants_tools)
        self.assertEqual(first.tool_calls[0].name, "get_forecast")
        self.assertEqual(first.tool_calls[0].arguments, {"day": "tomorrow"})

        second = await provider.chat([])
        self.assertFalse(second.wants_tools)
        self.assertEqual(second.text, "明天晴，记得保暖。")

    async def test_responder_receives_messages_and_tools(self) -> None:
        seen: dict = {}

        def responder(messages, tools):
            seen["messages"] = messages
            seen["tools"] = tools
            return Reply(text="动态回答")

        provider = MockProvider(responder=responder)
        tools = [{"type": "function", "function": {"name": "get_datetime"}}]
        reply = await provider.chat([{"role": "user", "content": "现在几点"}], tools=tools)

        self.assertEqual(reply.text, "动态回答")
        self.assertEqual(seen["messages"][0]["content"], "现在几点")
        self.assertEqual(seen["tools"], tools)

    async def test_async_responder_supported(self) -> None:
        async def responder(messages, tools):
            return Reply(text="异步回答")

        provider = MockProvider(responder=responder)
        self.assertEqual((await provider.chat([])).text, "异步回答")

    async def test_records_every_call(self) -> None:
        provider = MockProvider()
        original = [{"role": "user", "content": "一"}]
        await provider.chat(original)
        await provider.chat([{"role": "user", "content": "二"}, {"role": "tool", "content": "x"}])

        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(provider.calls[1][0]["content"], "二")

        # 记录的是副本，改动记录不会污染调用方传进来的原始消息
        provider.calls[0][0]["content"] = "被改"
        self.assertEqual(original[0]["content"], "一")

    async def test_assistant_message_serializes_tool_calls(self) -> None:
        call = ToolCall(name="count_visitors", arguments={"window": "7d"}, id="call_fixed")
        message = Reply(tool_calls=[call]).assistant_message()

        self.assertEqual(message["role"], "assistant")
        self.assertEqual(message["tool_calls"][0]["id"], "call_fixed")
        self.assertEqual(message["tool_calls"][0]["type"], "function")
        function = message["tool_calls"][0]["function"]
        self.assertEqual(function["name"], "count_visitors")
        # 参数必须以 JSON 字符串形式发出，且中文不被转义
        self.assertEqual(json.loads(function["arguments"]), {"window": "7d"})

    async def test_plain_reply_message_has_no_tool_calls(self) -> None:
        message = Reply(text="好的").assistant_message()
        self.assertEqual(message, {"role": "assistant", "content": "好的"})


class ReplyTest(unittest.TestCase):
    def test_tool_call_defaults(self) -> None:
        reply = Reply.tool_call("get_datetime")
        self.assertTrue(reply.wants_tools)
        self.assertEqual(reply.text, "")
        self.assertEqual(reply.tool_calls[0].arguments, {})
        self.assertTrue(reply.tool_calls[0].id.startswith("call_"))

    def test_tool_call_ids_are_unique(self) -> None:
        first = Reply.tool_call("get_datetime").tool_calls[0].id
        second = Reply.tool_call("get_datetime").tool_calls[0].id
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
