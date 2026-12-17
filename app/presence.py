"""外机抓拍判定：PIR 触发 → 停留计时 → 主人是否开门 → 超时抓拍。

判定规则（顺序固定）：
1. 停留不足 ``min_presence_s``：路人，直接忽略
2. 主人开了门：有人应门，不抓拍
3. 停留超过 ``capture_after_s`` 且没人开门：抓拍，并记录抓拍时刻与已停留时长
4. 没到门槛人就走了：不抓拍

真实硬件上，PIR 中断调 ``pir()``，门磁/门锁状态变化调 ``door_opened()``，
主循环每 100~200ms 调一次 ``tick()``；离开由上层调用 ``leave()`` 收尾。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VisitReport:
    """一次停留的完整结论：时长、是否开门、是否抓拍及原因。"""

    started_at: float
    dwell_s: float                 # 人物停留总时长
    door_opened: bool
    door_opened_after_s: float | None   # 进门后多久开的门
    captured: bool
    capture_after_s: float | None       # PIR 后多久抓拍
    reason: str                    # dwell_timeout / door_opened / left_early / passed_by


class PresenceMonitor:
    """停留状态机：PIR 开始计时，门磁标记开门，tick 决定何时该抓拍。"""

    def __init__(
        self,
        capture_after_s: float = 6.0,
        min_presence_s: float = 2.0,
        cooldown_s: float = 0.0,
    ) -> None:
        """配置三个门槛（抓拍、最短停留、冷却）并清空本次停留状态。"""
        self.capture_after_s = capture_after_s
        self.min_presence_s = min_presence_s
        self.cooldown_s = cooldown_s
        self._started_at: float | None = None
        self._door_opened_at: float | None = None
        self._captured_at: float | None = None
        self._cooldown_until = 0.0

    @property
    def active(self) -> bool:
        """是否有一段停留正在计时。"""
        return self._started_at is not None

    @property
    def started_at(self) -> float | None:
        """本次停留的开始时刻，没有停留时为 None。"""
        return self._started_at

    def pir(self, now: float) -> bool:
        """开始一段停留；冷却期内或已在计时中返回 False。"""
        if self._started_at is not None:
            return False
        if now < self._cooldown_until:
            return False
        self._started_at = now
        self._door_opened_at = None
        self._captured_at = None
        return True

    def door_opened(self, now: float) -> None:
        """主人开门（门磁/门锁触发），本次停留不再抓拍。"""
        if self._started_at is None or self._door_opened_at is not None:
            return
        self._door_opened_at = now

    def tick(self, now: float) -> bool:
        """返回 True 表示此刻应当抓拍（同一次停留只返回一次）。"""
        if self._started_at is None:
            return False
        elapsed = now - self._started_at
        if elapsed < self.min_presence_s:
            return False
        if self._door_opened_at is not None:
            return False
        if elapsed >= self.capture_after_s and self._captured_at is None:
            self._captured_at = now
            return True
        return False

    def leave(self, now: float) -> VisitReport:
        """结束本次停留，给出完整记录；之后进入冷却期。"""
        if self._started_at is None:
            raise RuntimeError("没有进行中的停留")

        started = self._started_at
        dwell = max(0.0, now - started)
        door_after = (
            None if self._door_opened_at is None else self._door_opened_at - started
        )
        capture_after = (
            None if self._captured_at is None else self._captured_at - started
        )

        if self._captured_at is not None:
            reason = "dwell_timeout"
        elif self._door_opened_at is not None:
            reason = "door_opened"
        elif dwell < self.min_presence_s:
            reason = "passed_by"
        else:
            reason = "left_early"

        self._started_at = None
        self._cooldown_until = now + self.cooldown_s
        return VisitReport(
            started_at=started,
            dwell_s=dwell,
            door_opened=self._door_opened_at is not None,
            door_opened_after_s=door_after,
            captured=self._captured_at is not None,
            capture_after_s=capture_after,
            reason=reason,
        )
