"""工具层单元测试：schema 契约、参数校验、事实返回格式。"""

from __future__ import annotations

import time
import unittest
from datetime import datetime

from app.config import Settings
from app.models import Event, EventType
from app.sensors import Reading
from app.store import EventStore
from app.tools import ToolContext, ToolRegistry
from app.weather import Forecast


class StubWeather:
    """替身天气服务：不联网，记录被调用的天数偏移。"""

    def __init__(self, today: Forecast, tomorrow: Forecast, day_after: Forecast | None = None) -> None:
        self._items = {0: today, 1: tomorrow, 2: day_after or today}
        self.calls: list[int] = []

    async def forecast(self, day_offset: int = 0) -> Forecast:
        self.calls.append(day_offset)
        return self._items[day_offset]


def forecast(condition: str, low: int, high: int) -> Forecast:
    return Forecast(condition=condition, high_c=high, low_c=low, advice="注意保暖", source="stub")


class ToolRegistryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.store = EventStore(":memory:")
        self.weather = StubWeather(forecast("晴", 5, 15), forecast("小雨", 8, 12))
        self.reading: Reading | None = Reading(
            temperature_c=23.4, humidity_pct=46, ts=time.time()
        )
        self.registry = ToolRegistry(
            ToolContext(
                store=self.store,
                weather=self.weather,  # type: ignore[arg-type]
                settings=Settings(),
                reading_provider=lambda: self.reading,
            )
        )

    def tearDown(self) -> None:
        self.store.close()

    # ---- schema ----

    def test_schema_exposes_four_tools(self) -> None:
        schema = self.registry.schema()
        names = {item["function"]["name"] for item in schema}
        self.assertEqual(
            names, {"get_datetime", "get_forecast", "count_visitors", "read_indoor_climate"}
        )
        for item in schema:
            self.assertEqual(item["type"], "function")
            self.assertTrue(item["function"]["description"])
            self.assertEqual(item["function"]["parameters"]["type"], "object")

    # ---- 天气 ----

    async def test_forecast_today_and_tomorrow(self) -> None:
        today = await self.registry.execute("get_forecast", {})
        self.assertIn("晴", today)
        self.assertIn("5 到 15 度", today)

        tomorrow = await self.registry.execute("get_forecast", {"day": "tomorrow"})
        self.assertIn("明天", tomorrow)
        self.assertIn("小雨", tomorrow)
        self.assertEqual(self.weather.calls, [0, 1])

    async def test_forecast_day_after_tomorrow(self) -> None:
        text = await self.registry.execute("get_forecast", {"day": "day_after"})
        self.assertIn("后天", text)
        self.assertEqual(self.weather.calls, [2])

    async def test_forecast_rejects_bad_day(self) -> None:
        self.assertTrue(
            (await self.registry.execute("get_forecast", {"day": "yesterday"})).startswith("错误")
        )

    # ---- 访客统计 ----

    async def test_visitors_empty_today(self) -> None:
        self.assertEqual(
            await self.registry.execute("count_visitors", {}),
            "今天没有门前活动记录。",
        )

    async def test_visitors_counts_by_type(self) -> None:
        now = time.time()
        self.store.add(Event(EventType.VISITOR_STRANGER, ts=now))
        self.store.add(Event(EventType.VISITOR_STRANGER, ts=now - 60))
        self.store.add(Event(EventType.DOORBELL_PRESS, ts=now - 30))

        text = await self.registry.execute("count_visitors", {"window": "today"})
        self.assertIn("共 3 次", text)
        self.assertIn("陌生访客 2 次", text)
        self.assertIn("门铃按压 1 次", text)
        # 追加了最近几次的时间点，回答"几点来的"才有料
        self.assertIn("最近记录", text)

    async def test_recent_since_is_newest_first(self) -> None:
        now = time.time()
        self.store.add(Event(EventType.VISITOR_STRANGER, ts=now - 120, id="old"))
        self.store.add(Event(EventType.VISITOR_STRANGER, ts=now - 10, id="new"))

        events = self.store.recent_since(now - 3600, ["visitor_stranger"], limit=2)
        self.assertEqual([event.id for event in events], ["new", "old"])
        self.assertEqual(len(self.store.recent(1)), 1)

    async def test_visitors_rejects_bad_window(self) -> None:
        result = await self.registry.execute("count_visitors", {"window": "30d"})
        self.assertTrue(result.startswith("错误"))

    # ---- 室内环境 ----

    async def test_indoor_climate(self) -> None:
        text = await self.registry.execute("read_indoor_climate", None)
        self.assertIn("23.4 度", text)
        self.assertIn("46%", text)

    async def test_indoor_climate_without_reading(self) -> None:
        self.reading = None
        self.assertEqual(
            await self.registry.execute("read_indoor_climate", {}),
            "室内传感器还没有读数。",
        )

    # ---- 防御性 ----

    async def test_unknown_tool(self) -> None:
        self.assertTrue((await self.registry.execute("open_door", {})).startswith("错误"))

    async def test_datetime_shape(self) -> None:
        text = await self.registry.execute("get_datetime", {})
        self.assertIn(datetime.now().strftime("%Y-%m-%d"), text)
        self.assertIn("星期", text)


if __name__ == "__main__":
    unittest.main()
