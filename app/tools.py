"""L2 工具层：只读事实查询。

三条约定（都是刻意的边界，不是功能缺失）：
1. 工具只返回「事实」，不返回成段自然语言 —— 文案由上层组织，改文案只改一处
2. 全部只读，没有任何写操作；开门、改设置这类能力不存在于工具层
3. 参数校验失败不抛异常，返回模型看得懂的中文错误说明，避免一次错误拖垮整轮对话
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial

from app.config import Settings
from app.sensors import Reading
from app.store import EventStore
from app.weather import WeatherService

VISITOR_TYPES = ["visitor_stranger", "visitor_known", "doorbell_press"]
TYPE_LABELS = {
    "visitor_stranger": "陌生访客",
    "visitor_known": "已识别家人",
    "doorbell_press": "门铃按压",
}


@dataclass(frozen=True)
class Tool:
    """一个工具：名字、给模型看的说明、JSON Schema 参数与异步处理函数。"""

    name: str
    description: str
    parameters: dict
    handler: Callable[[dict], Awaitable[str]]

    def schema(self) -> dict:
        """转成 OpenAI 兼容的 function calling 结构。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolContext:
    """工具运行期依赖：事件库、天气服务、配置和当前传感器读数提供者。"""

    store: EventStore
    weather: WeatherService
    settings: Settings
    reading_provider: Callable[[], Reading | None]


class ToolRegistry:
    """工具注册表：按名字查找执行，同时给模型提供全部工具的 schema。"""

    def __init__(self, context: ToolContext) -> None:
        """构建一次工具表并缓存，每个 handler 已绑定好 context。"""
        self._context = context
        self._tools: dict[str, Tool] = {tool.name: tool for tool in _build(context)}

    def schema(self) -> list[dict]:
        """喂给模型的 tools 定义。"""
        return [tool.schema() for tool in self._tools.values()]

    @property
    def names(self) -> list[str]:
        """已注册的工具名，日志和评估里用来核对模型实际调了什么。"""
        return list(self._tools)

    async def execute(self, name: str, arguments: dict | None = None) -> str:
        """执行工具；名字不存在或工具抛错都转成中文错误文本还给模型。"""
        tool = self._tools.get(name)
        if tool is None:
            return f"错误：没有名为 {name} 的工具。"
        try:
            return await tool.handler(arguments or {})
        except Exception as exc:  # 单个工具失败不能影响整轮回答
            return f"错误：工具 {name} 执行失败（{exc}）"


# ---------------- 工具实现 ----------------


async def _get_datetime(context: ToolContext, arguments: dict) -> str:
    """取内机本机的当前日期、时间与星期，换算成一句中文事实。"""
    now = datetime.now()
    weekday = "一二三四五六日"[now.weekday()]
    return f"当前时间：{now:%Y-%m-%d %H:%M}，星期{weekday}。"


async def _get_forecast(context: ToolContext, arguments: dict) -> str:
    """今天/明天/后天的天气事实；day 取值不合法时返回错误说明而不是抛异常。"""
    day = str(arguments.get("day") or "today").lower()
    offsets = {"today": 0, "tomorrow": 1, "day_after": 2}
    if day not in offsets:
        return "错误：day 只能是 today、tomorrow 或 day_after。"
    offset = offsets[day]
    forecast = await context.weather.forecast(offset)
    label = ("今天", "明天", "后天")[offset]
    return (
        f"{label}：{forecast.condition}，"
        f"{forecast.low_c} 到 {forecast.high_c} 度，{forecast.advice}。"
    )


async def _count_visitors(context: ToolContext, arguments: dict) -> str:
    """今天或最近 7 天的门前活动汇总：各类型次数、最近一次与最近几条时间。"""
    window = str(arguments.get("window") or "today").lower()
    if window not in ("today", "7d"):
        return "错误：window 只能是 today 或 7d。"

    now = datetime.now()
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if window == "today":
        start, label, time_format = start_of_day, "今天", "%H:%M"
    else:
        start, label = start_of_day - timedelta(days=6), "最近 7 天"
        time_format = "%m-%d %H:%M"

    summary = context.store.summary_since(start.timestamp(), VISITOR_TYPES)
    total = sum(item["count"] for item in summary.values())
    if total == 0:
        return f"{label}没有门前活动记录。"

    parts = [
        f"{TYPE_LABELS.get(kind, kind)} {item['count']} 次"
        for kind, item in sorted(summary.items())
    ]
    last_ts = max(item["last_ts"] for item in summary.values())
    recent = context.store.recent_since(start.timestamp(), VISITOR_TYPES, limit=3)
    times = "、".join(
        dict.fromkeys(
            datetime.fromtimestamp(event.ts).strftime(time_format)
            for event in reversed(recent)
        )
    )
    return (
        f"{label}门前活动共 {total} 次（" + "，".join(parts) + "）"
        f"；最近一次 {datetime.fromtimestamp(last_ts).strftime(time_format)}，"
        f"最近记录：{times}。"
    )


async def _read_indoor_climate(context: ToolContext, arguments: dict) -> str:
    """室内温湿度，取自 SHT4x（真机）或模拟传感器最近一次读数。"""
    reading = context.reading_provider()
    if reading is None:
        return "室内传感器还没有读数。"
    return (
        f"室内温度 {reading.temperature_c:.1f} 度，"
        f"湿度 {reading.humidity_pct:.0f}%。"
    )


def _build(context: ToolContext) -> list[Tool]:
    """登记全部只读工具；新增工具只需在列表里追加一项。"""
    return [
        Tool(
            name="get_datetime",
            description="查询当前日期、星期和时间。涉及日期、星期、几点的问题必须调用。",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=partial(_get_datetime, context),
        ),
        Tool(
            name="get_forecast",
            description=(
                "查询今天、明天或后天的天气与穿衣建议。"
                "任何涉及天气、温度、下雨、要不要带伞的问题都必须先调用本工具，不得凭记忆回答。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "day": {
                        "type": "string",
                        "enum": ["today", "tomorrow", "day_after"],
                        "description": "today 今天，tomorrow 明天，day_after 后天，默认 today。",
                    }
                },
                "required": [],
            },
            handler=partial(_get_forecast, context),
        ),
        Tool(
            name="count_visitors",
            description="查询门前访客与门铃按压的次数、类型和最近时间。",
            parameters={
                "type": "object",
                "properties": {
                    "window": {
                        "type": "string",
                        "enum": ["today", "7d"],
                        "description": "today 为今天，7d 为最近 7 天，默认 today。",
                    }
                },
                "required": [],
            },
            handler=partial(_count_visitors, context),
        ),
        Tool(
            name="read_indoor_climate",
            description="读取室内当前温度和湿度。问室内、屋里、房间的温湿度时调用。",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=partial(_read_indoor_climate, context),
        ),
    ]
