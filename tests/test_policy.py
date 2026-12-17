"""提醒策略的单元测试：静默时段、单日频控、合并窗口、门铃例外。"""

from __future__ import annotations

import unittest
from datetime import datetime

from app.config import Settings
from app.models import Channel, Event, EventType
from app.policy import ReminderPolicy


def at(hour: int, minute: int = 0) -> float:
    return datetime(2026, 11, 8, hour, minute).timestamp()


def visitor(event_type: EventType = EventType.VISITOR_STRANGER) -> Event:
    return Event(event_type, ts=at(10, 0), payload={"dwell_s": 3.5})


class ReminderPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings()
        self.policy = ReminderPolicy(self.settings)

    def decide(self, event: Event, now: float) -> list:
        return self.policy.on_event(event, now)

    def test_daytime_visitor_speaks(self) -> None:
        decisions = self.decide(visitor(), at(10, 0))
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].channel, Channel.BOTH)
        self.assertEqual(decisions[0].text, "门口有人经过")

    def test_quiet_hours_only_refresh_screen(self) -> None:
        decisions = self.decide(visitor(), at(3, 0))
        self.assertEqual(decisions[0].channel, Channel.SCREEN)
        self.assertIn("静默时段", decisions[0].reason)

    def test_visitor_within_merge_window_is_not_spoken_again(self) -> None:
        first = self.decide(visitor(), at(10, 0))[0]
        second = self.decide(visitor(), at(10, 0) + 10)[0]
        self.assertEqual(first.channel, Channel.BOTH)
        self.assertEqual(second.channel, Channel.SCREEN)
        self.assertIn("累计 2 人", second.text)

    def test_known_visitor_has_own_text(self) -> None:
        decisions = self.decide(visitor(EventType.VISITOR_KNOWN), at(10, 0))
        self.assertEqual(decisions[0].text, "家人回来了")

    def test_merge_window_is_sliding_from_last_event(self) -> None:
        # 每隔 20 秒一个访客：每次都距上一个 < 30s，应持续合并而不是重置
        first = self.decide(visitor(), at(10, 0))[0]
        second = self.decide(visitor(), at(10, 0) + 20)[0]
        third = self.decide(visitor(), at(10, 0) + 40)[0]

        self.assertEqual(first.channel, Channel.BOTH)
        self.assertEqual(second.channel, Channel.SCREEN)
        self.assertEqual(third.channel, Channel.SCREEN)
        self.assertIn("累计 3 人", third.text)

    def test_doorbell_bypasses_quiet_hours(self) -> None:
        event = Event(EventType.DOORBELL_PRESS, ts=at(3, 0))
        decisions = self.decide(event, at(3, 0))
        self.assertEqual(decisions[0].channel, Channel.BOTH)

    def test_doorbell_does_not_consume_speech_budget(self) -> None:
        # 按满单日上限次门铃，之后的访客仍应正常播报
        for index in range(self.settings.daily_speech_limit):
            self.decide(
                Event(EventType.DOORBELL_PRESS, ts=at(10, 0) + index),
                at(10, 0) + index,
            )
        decisions = self.decide(visitor(), at(11, 0))
        self.assertEqual(decisions[0].channel, Channel.BOTH)

    def test_daily_speech_limit_downgrades_to_screen(self) -> None:
        # 每条间隔超过合并窗口，确保都算独立访客
        for index in range(self.settings.daily_speech_limit):
            decisions = self.decide(visitor(), at(10, 0) + index * 31)
            self.assertEqual(decisions[0].channel, Channel.BOTH)

        decisions = self.decide(
            visitor(), at(10, 0) + self.settings.daily_speech_limit * 31
        )
        self.assertEqual(decisions[0].channel, Channel.SCREEN)
        self.assertIn("上限", decisions[0].reason)

    def test_sensor_alert_respects_cooldown(self) -> None:
        alert = lambda: Event(  # noqa: E731
            EventType.SENSOR_ALERT,
            ts=at(10, 0),
            payload={"kind": "temp_high", "text": "温度偏高"},
        )
        cooldown = self.settings.sensor_alert_cooldown_s
        self.assertEqual(len(self.decide(alert(), at(10, 0))), 1)
        self.assertEqual(len(self.decide(alert(), at(10, 0) + cooldown / 2)), 0)
        self.assertEqual(len(self.decide(alert(), at(10, 0) + cooldown + 1)), 1)


if __name__ == "__main__":
    unittest.main()
