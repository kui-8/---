"""传感器层：P1 用模拟实现，接入真实 SHT4x 时只替换这一层。

注意：真实硬件上温湿度探头要远离屏幕背光和主控热源，
否则常显温度会偏高 1~2 度，出厂需要做单点校准。
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from app.config import Settings
from app.models import Event, EventType


@dataclass
class Reading:
    """一次温湿度读数：摄氏度、相对湿度百分比、采样时刻。"""

    temperature_c: float
    humidity_pct: float
    ts: float


class SimulatedSensor:
    """模拟传感器：默认围绕基线做小幅漂移；``fixed`` 时读数恒定。"""

    def __init__(
        self,
        temperature_c: float = 22.0,
        humidity_pct: float = 55.0,
        fixed: bool = False,
    ) -> None:
        """设定漂移基线与是否固定读数；接入真实 SHT4x 时替换本类即可。"""
        self._t = temperature_c
        self._h = humidity_pct
        self._baseline_t = temperature_c
        self._baseline_h = humidity_pct
        self._fixed = fixed

    def read(self) -> Reading:
        """返回一次读数；非固定模式下围绕基线随机漂移并缓慢回归。"""
        if not self._fixed:
            self._t += random.uniform(-0.2, 0.2) + (self._baseline_t - self._t) * 0.05
            self._h += random.uniform(-0.8, 0.8) + (self._baseline_h - self._h) * 0.05
        return Reading(round(self._t, 1), round(self._h, 1), time.time())


def build_sensor_alert(
    reading: Reading, settings: Settings, now: float
) -> Event | None:
    """把读数转成事件，越界才产生 Event，其余情况不打扰。"""
    if reading.temperature_c >= settings.temp_high_c:
        return Event(
            EventType.SENSOR_ALERT,
            ts=now,
            payload={
                "kind": "temp_high",
                "text": f"室内温度 {reading.temperature_c:.1f} 度，偏高，注意通风",
            },
        )
    if reading.temperature_c <= settings.temp_low_c:
        return Event(
            EventType.SENSOR_ALERT,
            ts=now,
            payload={
                "kind": "temp_low",
                "text": f"室内温度 {reading.temperature_c:.1f} 度，偏低，注意保暖",
            },
        )
    if reading.humidity_pct >= settings.humidity_high_pct:
        return Event(
            EventType.SENSOR_ALERT,
            ts=now,
            payload={
                "kind": "humidity_high",
                "text": f"室内湿度 {reading.humidity_pct:.0f}%，偏高，建议除湿",
            },
        )
    return None
