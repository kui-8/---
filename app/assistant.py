"""L1 本地规则：确定的事实就地回答，不联网、不经过模型。

核心原则：问事实就查库，不让模型有编造的机会。
未命中的问题返回 None，交给 Router 去问模型。
"""

from __future__ import annotations

from datetime import datetime

from app.config import Settings
from app.sensors import Reading
from app.store import EventStore
from app.weather import WeatherService, forecast_text

VISITOR_TYPES = ["visitor_stranger", "visitor_known", "doorbell_press"]

# 天气 vs 室内，按信号强弱区分：
# - 天气/外面/室外/出门 是强信号，出现即判室外
# - 「日期 + 温度词」问的是天气（"今天几度""今天热不热"），判室外
# - 带「室内/屋里/房间」则判室内，即使前面有日期（"今天屋里多少度"）
# - 剩下的温度词（"现在多少度""冷不冷"）默认室内
OUTDOOR_KEYS = ("天气", "外面", "室外", "出门")
INDOOR_KEYS = ("室内", "屋里", "房间", "屋内")
DATE_KEYS = ("今天", "明天", "后天", "明日", "今日")
TEMP_KEYS = ("几度", "多少度", "热", "冷", "温度", "气温")
ENVIRONMENT_KEYS = ("温度", "几度", "多少度", "热", "冷", "湿度", "潮")


class Assistant:
    """L1 本地规则回答器：只答确定的事实，答不了的返回 None 交给模型。"""

    def __init__(
        self, store: EventStore, settings: Settings, weather: WeatherService
    ) -> None:
        """保存事件库、配置与天气服务；环境读数稍后由 ``update_reading`` 注入。"""
        self._store = store
        self._settings = settings
        self._weather = weather
        self._reading: Reading | None = None

    def update_reading(self, reading: Reading) -> None:
        """更新环境读数缓存，供温度/湿度类问题使用。"""
        self._reading = reading

    @property
    def reading(self) -> Reading | None:
        """当前环境读数，供工具层（read_indoor_climate）读取。"""
        return self._reading

    async def try_answer(self, text: str) -> str | None:
        """命中本地规则就返回答案，未命中返回 None 交给模型。"""
        query = text.strip()
        if not query:
            return "我没有听清，请再说一遍。"

        # 「这周有人来过吗」不能拿今天的数作答：带时间窗口的交给工具查
        asks_visitor = any(
            key in query for key in ("谁来过", "谁来了", "有人来过", "几个人", "来了几个人")
        )
        has_window = any(
            key in query for key in ("这周", "本周", "上周", "这个月", "本月", "最近", "昨天", "前天")
        )
        if asks_visitor and not has_window:
            return self._visitor_answer()

        asks_weather = any(key in query for key in OUTDOOR_KEYS) or (
            any(day in query for day in DATE_KEYS)
            and any(word in query for word in TEMP_KEYS)
            and not any(key in query for key in INDOOR_KEYS)
        )
        if asks_weather:
            # 带日期的天气必须按日期取，否则"明天天气"会被今天的数据答掉
            if "后天" in query:
                return forecast_text(await self._weather.forecast(2), "后天")
            if any(day in query for day in ("明天", "明日")):
                return forecast_text(await self._weather.forecast(1), "明天")
            return forecast_text(await self._weather.today())

        if any(key in query for key in ENVIRONMENT_KEYS):
            return self._environment_answer(query)

        return None

    async def answer(self, text: str) -> str:
        """仍然只走 L1 的旧入口，保留给未接入 Router 的调用方。"""
        result = await self.try_answer(text)
        if result is None:
            return "这个我还答不上来。我能查今天谁来过、室内温湿度和天气。"
        return result

    def _visitor_answer(self) -> str:
        """按今天的门前活动生成播报，只报最近三次的时间点。"""
        start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        count = self._store.count_since(start.timestamp(), VISITOR_TYPES)
        if count == 0:
            return "今天还没有人来过。"

        # 播报要短，只报最近三次的时间点；要完整列表用 --history 看
        recent = self._store.recent_since(start.timestamp(), VISITOR_TYPES, limit=3)
        times = "、".join(
            dict.fromkeys(
                datetime.fromtimestamp(event.ts).strftime("%H:%M")
                for event in reversed(recent)
            )
        )
        return f"今天有 {count} 次门前活动，最近 {times}。"

    def _environment_answer(self, query: str) -> str:
        """按问题里的关键词回答室内湿度或温度。"""
        if self._reading is None:
            return "传感器还没读到数据，稍等一下再问我。"
        if "湿度" in query or "潮" in query:
            return f"室内湿度 {self._reading.humidity_pct:.0f}%。"
        return f"室内温度 {self._reading.temperature_c:.1f} 度。"
