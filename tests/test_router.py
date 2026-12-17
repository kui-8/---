"""路由层测试：L1 优先、L2 工具往返、L3 直答、超时与失败降级、播报化。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.config import Settings
from app.llm import MockProvider, Reply
from app.router import (
    OFFLINE_TEXT,
    SYSTEM_PROMPT,
    TIMEOUT_TEXT,
    Router,
    broadcast,
)
from app.store import EventStore
from app.tools import ToolContext, ToolRegistry
from app.weather import Forecast


class StubWeather:
    async def forecast(self, day_offset: int = 0) -> Forecast:
        return Forecast(
            condition="晴", high_c=20, low_c=10, advice="适合出门", source="stub"
        )


class LocalStub:
    def __init__(self, answer: str | None = None, error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls: list[str] = []

    async def try_answer(self, text: str) -> str | None:
        self.calls.append(text)
        if self.error is not None:
            raise self.error
        return self.answer


class RouterTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.store = EventStore(":memory:")
        self.registry = ToolRegistry(
            ToolContext(
                store=self.store,
                weather=StubWeather(),  # type: ignore[arg-type]
                settings=Settings(),
                reading_provider=lambda: None,
            )
        )

    def tearDown(self) -> None:
        self.store.close()

    def router(self, local: LocalStub, provider=None, online=None, **overrides) -> Router:
        return Router(  # type: ignore[arg-type]
            local, provider, self.registry, Settings(**overrides), online=online
        )

    # ---- L1 ----

    async def test_local_hit_skips_model(self) -> None:
        provider = MockProvider()
        router = self.router(LocalStub("今天还没有人来过。"), provider)
        answer = await router.ask("今天谁来了")

        self.assertEqual(answer.source, "local")
        self.assertEqual(answer.text, "今天还没有人来过。")
        self.assertEqual(provider.calls, [])
        self.assertGreaterEqual(answer.latency_ms, 0)

    async def test_local_failure_falls_through_to_model(self) -> None:
        provider = MockProvider(default_text="模型补位")
        router = self.router(LocalStub(error=RuntimeError("规则炸了")), provider)
        answer = await router.ask("现在几点了")
        self.assertEqual(answer.source, "llm")
        self.assertEqual(answer.text, "模型补位")

    # ---- 离线 ----

    # ---- 本地 / 联网分流 ----

    async def test_open_question_goes_online(self) -> None:
        local = MockProvider(default_text="本地回答")
        online = MockProvider(default_text="联网回答")
        router = self.router(LocalStub(None), local, online=online)

        answer = await router.ask("为什么天空是蓝色的")

        self.assertEqual(answer.source, "online")
        self.assertEqual(answer.text, "联网回答")
        self.assertEqual(local.calls, [])
        self.assertEqual(len(online.calls), 1)

    async def test_fixed_fact_stays_local(self) -> None:
        local = MockProvider(default_text="本地回答")
        online = MockProvider(default_text="联网回答")
        router = self.router(LocalStub(None), local, online=online)

        answer = await router.ask("门外今天有几次活动")

        self.assertEqual(answer.source, "llm")
        self.assertEqual(answer.text, "本地回答")
        self.assertEqual(online.calls, [])

    async def test_online_failure_falls_back_to_local(self) -> None:
        def offline(messages, tools):
            raise RuntimeError("断网")

        local = MockProvider(default_text="本地兜底")
        online = MockProvider(responder=offline)
        router = self.router(LocalStub(None), local, online=online)

        answer = await router.ask("讲个笑话")

        self.assertEqual(answer.source, "llm")
        self.assertEqual(answer.text, "本地兜底")

    async def test_local_failure_falls_back_to_online(self) -> None:
        def not_started(messages, tools):
            raise RuntimeError("没启动")

        local = MockProvider(responder=not_started)
        online = MockProvider(default_text="联网兜底")
        router = self.router(LocalStub(None), local, online=online)

        answer = await router.ask("现在几点了")

        self.assertEqual(answer.source, "online")
        self.assertEqual(answer.text, "联网兜底")

    async def test_no_provider_returns_fallback(self) -> None:
        router = self.router(LocalStub(None), provider=None)
        answer = await router.ask("地球到月亮有多远")
        self.assertEqual(answer.source, "fallback")
        self.assertEqual(answer.text, OFFLINE_TEXT)

    # ---- L3 直答 ----

    async def test_l3_answer_is_broadcast_safe(self) -> None:
        provider = MockProvider(default_text="**月球**距离地球约 38 万公里。")
        router = self.router(LocalStub(None), provider)
        answer = await router.ask("地球到月亮有多远")

        self.assertEqual(answer.source, "llm")
        self.assertNotIn("*", answer.text)
        self.assertIn("38 万公里", answer.text)

    async def test_history_is_sent_before_question(self) -> None:
        provider = MockProvider(default_text="好的")
        router = self.router(LocalStub(None), provider)
        history = [
            {"role": "user", "content": "刚才问的是天气"},
            {"role": "assistant", "content": "今天是晴天"},
        ]
        await router.ask("那明天呢", history=history)

        messages = provider.calls[0]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["content"], "刚才问的是天气")
        self.assertEqual(messages[2]["content"], "今天是晴天")
        self.assertEqual(messages[-1]["content"], "那明天呢")

    # ---- L2 工具往返 ----

    async def test_tool_round_trip(self) -> None:
        provider = MockProvider.tool_then_answer("get_datetime", {}, "现在下午三点二十。")
        router = self.router(LocalStub(None), provider)
        answer = await router.ask("现在几点了")

        self.assertEqual(answer.source, "tool:get_datetime")
        self.assertEqual(answer.text, "现在下午三点二十。")
        self.assertEqual(len(provider.calls), 2)

        # 第二轮请求里必须带上 assistant(tool_calls) 和 tool 结果
        second = provider.calls[1]
        assistant_message = second[-2]
        tool_message = second[-1]
        self.assertEqual(assistant_message["role"], "assistant")
        self.assertEqual(tool_message["role"], "tool")
        self.assertEqual(
            tool_message["tool_call_id"], assistant_message["tool_calls"][0]["id"]
        )
        self.assertEqual(
            json.loads(assistant_message["tool_calls"][0]["function"]["arguments"]), {}
        )
        self.assertIn("星期", tool_message["content"])

    async def test_tools_schema_is_passed(self) -> None:
        provider = MockProvider(default_text="好的")
        router = self.router(LocalStub(None), provider)
        await router.ask("随便问问")

        tools = provider.tools_seen[0]
        assert tools is not None
        names = {item["function"]["name"] for item in tools}
        self.assertIn("get_forecast", names)
        self.assertIn("count_visitors", names)

    async def test_model_stuck_on_tools_falls_back(self) -> None:
        provider = MockProvider(
            script=[Reply.tool_call("get_datetime"), Reply.tool_call("get_datetime")]
        )
        router = self.router(LocalStub(None), provider)
        answer = await router.ask("现在几点了")
        self.assertEqual(answer.source, "fallback")

    # ---- 降级 ----

    async def test_timeout_degrades(self) -> None:
        provider = MockProvider(default_text="太慢了", delay_s=0.4)
        router = self.router(LocalStub(None), provider, llm_timeout_s=0.05)
        answer = await router.ask("现在几点了")
        self.assertEqual(answer.source, "timeout")
        self.assertEqual(answer.text, TIMEOUT_TEXT)

    async def test_provider_error_degrades(self) -> None:
        def responder(messages, tools):
            raise RuntimeError("接口挂了")

        provider = MockProvider(responder=responder)
        router = self.router(LocalStub(None), provider)
        answer = await router.ask("现在几点了")
        self.assertEqual(answer.source, "fallback")
        self.assertNotEqual(answer.text, "")


class BroadcastTest(unittest.TestCase):
    def test_strips_markdown_and_emoji(self) -> None:
        self.assertEqual(broadcast("**今天晴**，18 度。🌤"), "今天晴，18 度。")

    def test_keeps_only_two_sentences(self) -> None:
        text = "第一句。第二句！第三句？"
        self.assertEqual(broadcast(text), "第一句。第二句！")

    def test_truncates_on_punctuation_boundary(self) -> None:
        text = "这是一段很长的解释，" * 10
        result = broadcast(text, max_chars=20)
        self.assertLessEqual(len(result), 20)
        self.assertTrue(result.endswith("，"))

    def test_strips_links(self) -> None:
        self.assertEqual(broadcast("详情见[官网](https://x.com)"), "详情见官网")

    def test_empty_input(self) -> None:
        self.assertEqual(broadcast(""), "")


class WarmupTest(unittest.IsolatedAsyncioTestCase):
    """预热要传长超时，否则本机模型首次加载会被单轮超时打断。"""

    async def test_warmup_passes_long_timeout(self) -> None:
        seen: list[float | None] = []

        class Provider:
            async def chat(self, messages, tools=None, timeout_s=None):
                seen.append(timeout_s)
                return Reply(text="你好")

        router = Router(LocalStub(), Provider(), None, Settings())  # type: ignore[arg-type]
        self.assertTrue(await router.warmup())
        self.assertEqual(seen, [180.0])

    async def test_warmup_failure_is_reported(self) -> None:
        class Broken:
            async def chat(self, *args, **kwargs):
                raise RuntimeError("模型没起来")

        router = Router(LocalStub(), Broken(), None, Settings())  # type: ignore[arg-type]
        self.assertFalse(await router.warmup())


class SystemPromptTest(unittest.IsolatedAsyncioTestCase):
    """系统提示词可以来自文件，方便不改代码就换人设做测试。"""

    class NoTools:
        def schema(self):
            return None

    async def test_prompt_file_overrides_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt.txt"
            path.write_text("自定义提示词：只回答一个字。", encoding="utf-8")
            provider = MockProvider(default_text="好")
            router = Router(
                LocalStub(), provider, self.NoTools(), Settings(system_prompt_file=str(path))
            )  # type: ignore[arg-type]
            await router.ask("随便问")
        self.assertEqual(provider.calls[-1][0]["content"], "自定义提示词：只回答一个字。")

    async def test_missing_prompt_file_falls_back(self) -> None:
        provider = MockProvider(default_text="好")
        router = Router(
            LocalStub(),
            provider,
            self.NoTools(),
            Settings(system_prompt_file="不存在的提示词.txt"),
        )  # type: ignore[arg-type]
        await router.ask("随便问")
        self.assertEqual(provider.calls[-1][0]["content"], SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
