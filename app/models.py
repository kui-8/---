"""事件与决策的数据模型。

整个软件的抽象只有两个：Event（发生了什么）和 Decision（该怎么提醒）。
外机只产生 Event，内机策略只消费 Event 并产出 Decision。

Event 靠 ``to_dict()/from_dict()`` 在三个地方往返：HTTP 上报的 JSON、
外机断网缓存文件（每行一条 JSON）和 SQLite 的 payload 列。
两机之间只依赖这套字段，所以新增字段必须保持向后兼容（老事件缺字段也能读）。
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum


class EventType(str, Enum):
    """事件类型枚举；值即线上 JSON 与数据库里存的字符串，改名会破坏兼容。"""

    VISITOR_STRANGER = "visitor_stranger"   # 陌生访客
    VISITOR_KNOWN = "visitor_known"         # 已识别的家人（人脸识别接入后启用）
    DOORBELL_PRESS = "doorbell_press"       # 门铃按键（主动触发）
    SENSOR_ALERT = "sensor_alert"           # 温湿度越界


class Channel(str, Enum):
    """提醒通道：决定这条提醒只刷屏幕、只出声，还是两者都做。"""

    SCREEN = "screen"   # 只刷新屏幕，不发声
    SPEECH = "speech"   # 只播报
    BOTH = "both"       # 屏幕 + 播报


@dataclass
class Event:
    """一次"发生了什么"。

    type: 事件类型；ts: Unix 秒级浮点时间戳（本地时间基准）；
    payload: 自由字典，照片放在 ``snapshot_b64``，落盘后改写为 ``snapshot_path``；
    id: 12 位十六进制串，用作去重主键与照片文件名，所以只含安全字符。
    """

    type: EventType
    ts: float = field(default_factory=time.time)
    payload: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> dict:
        """转成可直接 json.dumps 的普通字典（枚举取 value，不保留 Python 对象）。"""
        return {
            "id": self.id,
            "type": self.type.value,
            "ts": self.ts,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Event":
        """从上报体/缓存行还原事件；缺字段时一律给默认值，避免旧缓存读不出来。"""
        return cls(
            type=EventType(data["type"]),
            ts=float(data.get("ts") or time.time()),
            payload=dict(data.get("payload") or {}),
            id=str(data.get("id") or uuid.uuid4().hex[:12]),
        )


@dataclass
class Decision:
    """策略引擎的输出：一次提醒该怎么发。

    event_ids: 本决策覆盖的事件（窗口内的同类事件会合并成一次提醒）；
    channel: 屏幕/语音的组合方式；text: 要显示或播报的正文。
    """

    event_ids: list[str]
    channel: Channel
    text: str
    title: str = "提醒"
    reason: str = ""    # 命中哪条规则，便于日志排查
