"""提醒策略引擎 —— 产品的灵魂。

"有人来过"的价值不在于认出是谁，而在于何时、以什么方式告诉主人。
这里集中实现四条规则：分级、静默时段、单日频控、合并窗口。
"""

from __future__ import annotations

import datetime as dt

from app.config import Settings
from app.models import Channel, Decision, Event, EventType


class ReminderPolicy:
    """提醒策略：把事件翻成播报决策，集中管分级、静默、频控与合并窗口。"""

    def __init__(self, settings: Settings) -> None:
        """只保存配置；跨事件的记忆（上次时间、计数）都放在实例字段上。"""
        self.s = settings
        self._last_visitor_ts: dict[EventType, float] = {}
        self._visitor_count: dict[EventType, int] = {}
        self._speech_day: dt.date | None = None
        self._speech_count = 0
        self._alert_ts: dict[str, float] = {}

    # ---------------- 对外入口 ----------------

    def on_event(self, event: Event, now: float) -> list[Decision]:
        """事件入口：按类型分发，返回本次要执行的决策（可能为空）。"""
        now_dt = dt.datetime.fromtimestamp(now)
        self._roll_day(now_dt)

        if event.type is EventType.DOORBELL_PRESS:
            # 门铃是用户主动触发，必须响：绕过静默时段与单日频控，
            # 也不占用单日播报额度（否则多次门铃会连累后面的访客播报）。
            return [
                Decision(
                    [event.id],
                    Channel.BOTH,
                    "门口有人按门铃，请查看",
                    title="门铃",
                    reason="主动触发，绕过静默与频控",
                )
            ]

        if event.type in (EventType.VISITOR_STRANGER, EventType.VISITOR_KNOWN):
            return [self._visitor(event, now, now_dt)]

        if event.type is EventType.SENSOR_ALERT:
            return self._sensor(event, now, now_dt)

        return []

    # ---------------- 规则实现 ----------------

    def _visitor(self, event: Event, now: float, now_dt: dt.datetime) -> Decision:
        """访客事件：合并窗口内只上屏，窗口外再按静默时段与单日额度决定出声。"""
        last = self._last_visitor_ts.get(event.type)
        if last is not None and now - last < self.s.merge_window_s:
            n = self._visitor_count.get(event.type, 1) + 1
            self._visitor_count[event.type] = n
            # 锚定到上一次事件，合并窗口才是"滑动"的，而不是从第一次起算
            self._last_visitor_ts[event.type] = now
            return Decision(
                [event.id],
                Channel.SCREEN,
                f"又检测到 {n - 1} 人（{int(self.s.merge_window_s)} 秒内累计 {n} 人）",
                title="访客",
                reason="合并窗口内，不重复播报",
            )

        self._last_visitor_ts[event.type] = now
        self._visitor_count[event.type] = 1

        allowed, why = self._speech_allowed(now_dt)
        if allowed:
            self._speech_count += 1
        text = (
            "家人回来了" if event.type is EventType.VISITOR_KNOWN else "门口有人经过"
        )
        return Decision(
            [event.id],
            Channel.BOTH if allowed else Channel.SCREEN,
            text,
            title="访客",
            reason=why,
        )

    def _sensor(self, event: Event, now: float, now_dt: dt.datetime) -> list[Decision]:
        """环境告警：同一种告警有冷却，冷却期内直接吞掉，避免连刷。"""
        kind = str(event.payload.get("kind", "unknown"))
        last = self._alert_ts.get(kind)
        if last is not None and now - last < self.s.sensor_alert_cooldown_s:
            return []
        self._alert_ts[kind] = now

        allowed, why = self._speech_allowed(now_dt)
        if allowed:
            self._speech_count += 1
        text = str(event.payload.get("text") or "室内环境异常")
        return [
            Decision(
                [event.id],
                Channel.BOTH if allowed else Channel.SCREEN,
                text,
                title="环境提醒",
                reason=why,
            )
        ]

    # ---------------- 辅助 ----------------

    def _speech_allowed(self, now_dt: dt.datetime) -> tuple[bool, str]:
        """判断此刻能否出声；第二个返回值是不出声的原因，会写进决策日志。"""
        if self._in_quiet_hours(now_dt):
            return False, "静默时段"
        if self._speech_count >= self.s.daily_speech_limit:
            return False, f"已达单日播报上限 {self.s.daily_speech_limit} 条"
        return True, ""

    def _in_quiet_hours(self, now_dt: dt.datetime) -> bool:
        """是否处于静默时段；起止小时相同表示不启用静默。"""
        start, end = self.s.quiet_start_hour, self.s.quiet_end_hour
        if start == end:
            return False
        hour = now_dt.hour
        if start > end:
            return hour >= start or hour < end
        return start <= hour < end

    def _roll_day(self, now_dt: dt.datetime) -> None:
        """跨天时清零当日播报计数，单日频控才按自然日算。"""
        if self._speech_day != now_dt.date():
            self._speech_day = now_dt.date()
            self._speech_count = 0
