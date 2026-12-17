"""L1 本地规则的单元测试：事实查库、按日期取天气、未命中交棒给模型。"""

from __future__ import annotations

import time
import unittest

from app.assistant import Assistant
from app.config import Settings
from app.models import Event, EventType
from app.sensors import Reading
from app.store import EventStore
from app.weather import Forecast


class StubWeather:
    def __init__(self) -> None:
        self.requested: list[int] = []

    async def forecast(self, day_offset: int = 0) -> Forecast:
        self.requested.append(day_offset)
        return Forecast(
            condition="晴", high_c=20 + day_offset, low_c=10, advice="适合出门", source="stub"
        )

    async def today(self) -> Forecast:
        return await self.forecast(0)


class AssistantTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.store = EventStore(":memory:")
        self.weather = StubWeather()
        self.assistant = Assistant(self.store, Settings(), self.weather)  # type: ignore[arg-type]

    def tearDown(self) -> None:
        self.store.close()

    async def test_visitors_today(self) -> None:
        self.assertEqual(await self.assistant.try_answer("今天谁来了"), "今天还没有人来过。")

        self.store.add(Event(EventType.VISITOR_STRANGER, ts=time.time()))
        text = await self.assistant.try_answer("有人来过吗")
        self.assertIn("1 次", text)
        self.assertIn("最近", text)

    async def test_weather_today(self) -> None:
        text = await self.assistant.try_answer("今天天气怎么样")
        self.assertIn("今天晴", text)
        self.assertEqual(self.weather.requested, [0])

    async def test_weather_tomorrow_uses_correct_day(self) -> None:
        text = await self.assistant.try_answer("明天天气怎么样")
        self.assertIn("明天晴", text)
        self.assertIn("10 到 21 度", text)
        self.assertEqual(self.weather.requested, [1])

    async def test_weather_day_after_tomorrow(self) -> None:
        text = await self.assistant.try_answer("后天天气")
        self.assertIn("后天晴", text)
        self.assertEqual(self.weather.requested, [2])

    async def test_today_degrees_means_outdoor(self) -> None:
        text = await self.assistant.try_answer("今天多少度")
        self.assertIn("今天晴", text)
        self.assertEqual(self.weather.requested, [0])

    async def test_indoor_climate(self) -> None:
        self.assertEqual(
            await self.assistant.try_answer("现在多少度"), "传感器还没读到数据，稍等一下再问我。"
        )

        self.assistant.update_reading(
            Reading(temperature_c=23.4, humidity_pct=46, ts=time.time())
        )
        self.assertIn("23.4 度", await self.assistant.try_answer("室内温度"))

    async def test_date_plus_temperature_means_weather(self) -> None:
        # "今天热不热"问的是天气，不该被"热"字误导成室内温度
        text = await self.assistant.try_answer("今天热不热")
        self.assertIn("今天晴", text)
        self.assertEqual(self.weather.requested, [0])

    async def test_indoor_marker_overrides_date(self) -> None:
        # "今天屋里多少度"带室内标记，即使有日期也要答室内
        self.assistant.update_reading(
            Reading(temperature_c=23.4, humidity_pct=46, ts=time.time())
        )
        text = await self.assistant.try_answer("今天屋里多少度")
        self.assertIn("23.4 度", text)

    async def test_unknown_question_returns_none(self) -> None:
        self.assertIsNone(await self.assistant.try_answer("地球到月亮有多远"))

    async def test_empty_question_is_answered_locally(self) -> None:
        self.assertEqual(await self.assistant.try_answer("  "), "我没有听清，请再说一遍。")


if __name__ == "__main__":
    unittest.main()
