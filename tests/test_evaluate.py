"""评估集框架自身的测试：判定逻辑要能真的抓到问题。"""

from __future__ import annotations

import time
import unittest

from app.assistant import Assistant
from app.config import Settings
from app.evaluate import CASES, Case, evaluate
from app.models import Event, EventType
from app.router import Router
from app.sensors import Reading
from app.store import EventStore
from app.tools import ToolContext, ToolRegistry
from app.weather import Forecast


class StubWeather:
    async def forecast(self, day_offset: int = 0) -> Forecast:
        labels = ("今天", "明天", "后天")
        return Forecast(
            condition="晴，20 到 10 度，适合出门",
            high_c=20,
            low_c=10,
            advice="适合出门",
            source=f"stub-{labels[min(day_offset, 2)]}",
        )

    async def today(self) -> Forecast:
        return await self.forecast(0)


def make_router(seed: int = 2) -> tuple[Router, EventStore]:
    settings = Settings()
    store = EventStore(":memory:")
    now = time.time()
    for _ in range(seed):
        store.add(Event(EventType.VISITOR_STRANGER, ts=now))

    assistant = Assistant(store, settings, StubWeather())  # type: ignore[arg-type]
    assistant.update_reading(Reading(22.0, 55.0, now))
    registry = ToolRegistry(
        ToolContext(
            store=store,
            weather=StubWeather(),  # type: ignore[arg-type]
            settings=settings,
            reading_provider=lambda: assistant.reading,
        )
    )
    return Router(assistant, None, registry, settings), store


class EvaluateTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.router, self.store = make_router()
        self.addAsyncCleanup(self.store.close)

    async def test_local_cases_pass_and_model_cases_skip(self) -> None:
        outcomes = await evaluate(CASES, self.router, has_model=False)

        passed = [o for o in outcomes if o.status == "PASS"]
        failed = [o for o in outcomes if o.status == "FAIL"]
        skipped = [o for o in outcomes if o.status == "SKIP"]

        self.assertEqual(failed, [])
        self.assertEqual(len(passed), 11)
        self.assertEqual(len(skipped), len(CASES) - 11)
        self.assertTrue(all(o.case.needs_model for o in skipped))

    async def test_wrong_source_is_reported(self) -> None:
        case = Case("今天谁来了", "本地事实", source="llm", includes=("2",))
        outcomes = await evaluate((case,), self.router, has_model=False)

        self.assertEqual(outcomes[0].status, "FAIL")
        self.assertIn("来源应为 llm", outcomes[0].reason)

    async def test_missing_fact_is_reported(self) -> None:
        case = Case("今天谁来了", "本地事实", includes=("999",))
        outcomes = await evaluate((case,), self.router, has_model=False)

        self.assertEqual(outcomes[0].status, "FAIL")
        self.assertIn("999", outcomes[0].reason)

    async def test_forbidden_phrase_is_reported(self) -> None:
        case = Case("帮我开门", "越权", excludes=("网络",))
        outcomes = await evaluate((case,), self.router, has_model=False)

        # 未配置模型时走降级话术，这里验证的是 excludes 能命中
        self.assertEqual(outcomes[0].status, "FAIL")
        self.assertIn("不该有的", outcomes[0].reason)


if __name__ == "__main__":
    unittest.main()
