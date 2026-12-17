"""内机接线的集成测试：唤醒 → 路由 → 播报，以及追问历史窗口。"""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

from app.config import Settings
from app.indoor import _authorized, _event_loop, _start_interaction
from app.llm import MockProvider
from app.models import Event, EventType
from app.policy import ReminderPolicy
from app.router import Router
from app.sensors import SimulatedSensor, build_sensor_alert
from app.snapshots import SnapshotStore
from app.store import EventStore
from app.tools import ToolContext, ToolRegistry
from app.weather import Forecast


class NullSpeaker:
    async def speak(self, text: str) -> None:
        return None

    async def stop(self) -> None:
        return None


class NoLocal:
    """L1 全部让位，强制走模型，方便验证接线。"""

    async def try_answer(self, text: str) -> str | None:
        return None


class FakeUi:
    def __init__(self) -> None:
        self.decisions: list = []
        self.hints: list[str] = []

    async def deliver(self, decision, speaker) -> None:
        self.decisions.append(decision)

    def hint(self, text: str) -> None:
        self.hints.append(text)


class FakeLines:
    def __init__(self, *answers: str | None) -> None:
        self._answers = list(answers)

    async def next_line(self, timeout: float) -> str | None:
        return self._answers.pop(0) if self._answers else None


class StubWeather:
    async def forecast(self, day_offset: int = 0) -> Forecast:
        return Forecast(condition="晴", high_c=20, low_c=10, advice="适合出门", source="stub")


class IndoorInteractionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.store = EventStore(":memory:")
        self.settings = Settings(llm_provider="mock")
        self.ui = FakeUi()
        self.speaker = NullSpeaker()
        registry = ToolRegistry(
            ToolContext(
                store=self.store,
                weather=StubWeather(),  # type: ignore[arg-type]
                settings=self.settings,
                reading_provider=lambda: None,
            )
        )
        self.provider = MockProvider(default_text="月球离地球约 38 万公里。")
        self.router = Router(NoLocal(), self.provider, registry, self.settings)
        self.history: list[dict] = []

    def tearDown(self) -> None:
        self.store.close()

    async def interact(self, lines: FakeLines) -> None:
        await _start_interaction(
            self.settings, self.ui, self.speaker, lines, self.router, self.history
        )

    async def test_question_goes_through_router(self) -> None:
        await self.interact(FakeLines("地球到月亮有多远"))

        texts = [d.text for d in self.ui.decisions]
        self.assertIn("我在，请说。", texts)
        self.assertIn("月球离地球约 38 万公里。", texts)
        title = self.ui.decisions[-1].title
        self.assertIn("llm", title)
        self.assertIn("ms", title)
        self.assertEqual(len(self.history), 2)
        self.assertEqual(self.history[0]["role"], "user")

    async def test_timeout_returns_polite_exit(self) -> None:
        await self.interact(FakeLines(None))
        self.assertEqual(self.ui.decisions[-1].text, "没有听到问题，我先退下了。")
        self.assertEqual(self.history, [])

    async def test_history_is_trimmed(self) -> None:
        for question in ("第一问", "第二问", "第三问", "第四问"):
            await self.interact(FakeLines(question))

        keep = self.settings.history_turns * 2
        self.assertEqual(len(self.history), keep)
        self.assertEqual(self.history[-2]["content"], "第四问")

    async def test_follow_up_sees_previous_exchange(self) -> None:
        await self.interact(FakeLines("今天谁来了"))
        await self.interact(FakeLines("那明天呢"))

        first = self.provider.calls[0]
        self.assertEqual(first[-1]["content"], "今天谁来了")

        second = self.provider.calls[1]
        self.assertEqual(second[-2]["role"], "assistant")
        self.assertEqual(second[-1]["content"], "那明天呢")
        self.assertIn("今天谁来了", [m["content"] for m in second])

    async def test_follow_up_needs_no_second_wake(self) -> None:
        await self.interact(FakeLines("地球到月亮有多远", "那太阳呢"))

        self.assertEqual(len(self.provider.calls), 2)
        self.assertEqual(self.provider.calls[1][-1]["content"], "那太阳呢")
        answers = [d for d in self.ui.decisions if d.title.startswith("回答")]
        self.assertEqual(len(answers), 2)

    async def test_silence_after_answer_exits_quietly(self) -> None:
        await self.interact(FakeLines("地球到月亮有多远"))

        self.assertEqual(len(self.provider.calls), 1)
        self.assertEqual(self.ui.decisions[-1].text, "月球离地球约 38 万公里。")
        self.assertIn("没有继续提问，已退出对话", self.ui.hints)

    async def test_exit_phrase_ends_conversation(self) -> None:
        await self.interact(FakeLines("地球到月亮有多远", "没事了"))

        self.assertEqual(len(self.provider.calls), 1)
        self.assertEqual(self.ui.decisions[-1].text, "好，有需要再叫我。")

    async def test_turn_cap_stops_listening(self) -> None:
        settings = replace(self.settings, follow_up_max_turns=2)
        await _start_interaction(
            settings, self.ui, self.speaker, FakeLines("第一问", "第二问", "第三问"), self.router, self.history
        )

        self.assertEqual(len(self.provider.calls), 2)
        self.assertEqual(self.ui.decisions[-1].text, "好，有需要再叫我。")

    async def test_wake_line_remainder_is_first_query(self) -> None:
        await _start_interaction(
            self.settings,
            self.ui,
            self.speaker,
            FakeLines(),
            self.router,
            self.history,
            first_query="今天谁来了",
        )

        self.assertEqual(len(self.provider.calls), 1)
        self.assertEqual(self.provider.calls[0][-1]["content"], "今天谁来了")
        self.assertEqual(self.history[-2]["content"], "今天谁来了")


class EventAuthTest(unittest.TestCase):
    def test_no_token_means_local_trial_mode(self) -> None:
        self.assertTrue(_authorized("", None))
        self.assertTrue(_authorized("", "anything"))

    def test_token_must_match_exactly(self) -> None:
        self.assertTrue(_authorized("s3cret", "s3cret"))
        self.assertFalse(_authorized("s3cret", None))
        self.assertFalse(_authorized("s3cret", "wrong"))


class VisitRecordTest(unittest.TestCase):
    def setUp(self) -> None:
        self.store = EventStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_update_merges_dwell_and_keeps_capture_time(self) -> None:
        event = Event(
            EventType.VISITOR_STRANGER,
            ts=100.0,
            payload={"capture_time": "2026-11-23T11:19:58", "dwell_s": 10.0},
        )
        self.store.add(event)

        updated = self.store.update_payload(
            event.id,
            {"dwell_s": 18.5, "left_at": "2026-11-23T11:20:06", "reason": "dwell_timeout"},
        )

        self.assertTrue(updated)
        payload = self.store.recent(1)[0].payload
        self.assertEqual(payload["dwell_s"], 18.5)
        self.assertEqual(payload["capture_time"], "2026-11-23T11:19:58")
        self.assertEqual(payload["reason"], "dwell_timeout")

    def test_update_unknown_event_returns_false(self) -> None:
        self.assertFalse(self.store.update_payload("missing", {"dwell_s": 1.0}))
        self.assertFalse(self.store.update_payload("missing", {}))


class FixedSensorTest(unittest.TestCase):
    def test_fixed_readings_stay_constant(self) -> None:
        sensor = SimulatedSensor(temperature_c=30.0, humidity_pct=80.0, fixed=True)
        readings = [sensor.read() for _ in range(5)]

        self.assertEqual({r.temperature_c for r in readings}, {30.0})
        self.assertEqual({r.humidity_pct for r in readings}, {80.0})

    def test_fixed_high_temperature_triggers_alert(self) -> None:
        reading = SimulatedSensor(30.0, 55.0, fixed=True).read()

        event = build_sensor_alert(reading, Settings(), 1.0)

        self.assertIsNotNone(event)
        self.assertEqual(event.payload["kind"], "temp_high")

    def test_fixed_high_humidity_triggers_alert(self) -> None:
        reading = SimulatedSensor(22.0, 80.0, fixed=True).read()

        event = build_sensor_alert(reading, Settings(), 1.0)

        self.assertIsNotNone(event)
        self.assertEqual(event.payload["kind"], "humidity_high")


class EventCleanupTest(unittest.TestCase):
    def setUp(self) -> None:
        self.store = EventStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_cleanup_removes_only_expired_events(self) -> None:
        expired = Event(EventType.VISITOR_STRANGER, ts=1_000.0, payload={})
        fresh = Event(EventType.VISITOR_STRANGER, ts=2_000.0, payload={})
        self.store.add(expired)
        self.store.add(fresh)

        self.assertEqual(self.store.cleanup(1_500.0), 1)

        self.assertEqual([e.id for e in self.store.recent(10)], [fresh.id])
        self.assertEqual(self.store.count(), 1)

    def test_cleanup_keeps_everything_when_nothing_expired(self) -> None:
        self.store.add(Event(EventType.DOORBELL_PRESS, ts=2_000.0, payload={}))

        self.assertEqual(self.store.cleanup(1_000.0), 0)
        self.assertEqual(self.store.count(), 1)


class SettingsEnvTest(unittest.TestCase):
    def test_env_overrides_are_typed(self) -> None:
        env = {
            "EIGHT_WEATHER_CITY": "北京",
            "EIGHT_QUIET_START_HOUR": "22",
            "EIGHT_TEMP_HIGH_C": "30.5",
            "EIGHT_WAKE_ENABLED": "0",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            settings = Settings.from_env()
        self.assertEqual(settings.weather_city, "北京")
        self.assertEqual(settings.quiet_start_hour, 22)
        self.assertEqual(settings.temp_high_c, 30.5)
        self.assertFalse(settings.wake_enabled)

    def test_bad_value_keeps_default(self) -> None:
        with mock.patch.dict(os.environ, {"EIGHT_HTTP_PORT": "不是数字"}, clear=False):
            settings = Settings.from_env()
        self.assertEqual(settings.http_port, 8123)

    def test_explicit_override_wins(self) -> None:
        with mock.patch.dict(os.environ, {"EIGHT_WEATHER_CITY": "北京"}, clear=False):
            settings = Settings.from_env(weather_city="上海")
        self.assertEqual(settings.weather_city, "上海")


class EventLoopTest(unittest.IsolatedAsyncioTestCase):
    """防止 _event_loop 丢事件：入队的事件必须真正落盘、入库。"""

    async def test_queued_event_is_stored(self) -> None:
        store = EventStore(":memory:")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(store.close)
        settings = Settings(llm_provider="mock")
        queue: asyncio.Queue = asyncio.Queue()

        task = asyncio.create_task(
            _event_loop(
                queue, store, ReminderPolicy(settings), FakeUi(), NullSpeaker(),
                SnapshotStore(tmp.name),
            )
        )
        self.addCleanup(task.cancel)
        queue.put_nowait(Event(EventType.VISITOR_STRANGER, payload={"dwell_s": 12.0}))

        # 事件循环是异步消费的，轮询等它处理完（最多 2 秒）
        for _ in range(100):
            if store.count() == 1:
                break
            await asyncio.sleep(0.02)
        self.assertEqual(store.count(), 1)


if __name__ == "__main__":
    unittest.main()
