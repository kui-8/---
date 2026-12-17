"""天气服务：真实数据来自 Open-Meteo（免费、无需 API Key），失败自动降级。

设计要点：
- 网络请求放在线程里（asyncio.to_thread），不阻塞事件循环
- 按天缓存，避免每次播报都打一次接口
- 失败一律回落到兜底文案 —— 天气预报挂了，门铃该说的话还得说
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from datetime import date

logger = logging.getLogger(__name__)

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# WMO 天气代码 → 中文描述（只保留常见项）
WEATHER_CODES = {
    0: "晴",
    1: "晴间多云",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "霜雾",
    51: "毛毛雨",
    53: "小雨",
    55: "中雨",
    56: "冻毛毛雨",
    57: "冻雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "阵雨",
    81: "强阵雨",
    82: "暴雨",
    85: "阵雪",
    86: "强阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴冰雹",
    99: "强雷阵雨伴冰雹",
}


@dataclass
class Forecast:
    """某一天的天气：描述、最高/最低温、穿衣建议与数据来源。"""

    condition: str
    high_c: int
    low_c: int
    advice: str
    source: str = ""


FALLBACK = Forecast(
    condition="多云",
    high_c=18,
    low_c=9,
    advice="早晚偏凉，出门带件外套",
    source="fallback",
)


class WeatherService:
    """天气服务：Open-Meteo 数据源，按天缓存，失败一律回落兜底预报。"""

    def __init__(self, city: str, timeout_s: float = 4.0) -> None:
        """记录城市与请求超时；坐标和预报都留到首次使用时懒加载。"""
        self._city = city
        self._timeout_s = timeout_s
        self._coords: tuple[float, float] | None = None
        self._cache: dict[tuple[date, int], Forecast] = {}

    async def today(self) -> Forecast:
        """今天的预报，等价于 forecast(0)。"""
        return await self.forecast(0)

    async def forecast(self, day_offset: int = 0) -> Forecast:
        """取第 offset 天的预报（0 为今天），按天缓存；失败回落兜底文案。"""
        cache_key = (date.today(), day_offset)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            result = await asyncio.to_thread(self._fetch, day_offset)
        except Exception as exc:
            logger.warning("[天气] 获取失败，使用兜底数据：%s", exc)
            result = replace(FALLBACK, source="fallback")

        self._cache[cache_key] = result
        return result

    # ---------------- 内部实现 ----------------

    def _fetch(self, day_offset: int) -> Forecast:
        """同步拉取并解析预报（跑在线程里）；网络或字段异常交给上层兜底。"""
        latitude, longitude = self._resolve_coords()
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "daily": "weather_code,temperature_2m_max,temperature_2m_min",
            "timezone": "Asia/Shanghai",
            "forecast_days": day_offset + 1,
        }
        data = self._get_json(FORECAST_URL + "?" + urllib.parse.urlencode(params))
        daily = data["daily"]
        index = day_offset
        code = int(daily["weather_code"][index])
        high = round(float(daily["temperature_2m_max"][index]))
        low = round(float(daily["temperature_2m_min"][index]))
        condition = WEATHER_CODES.get(code, "未知")
        return Forecast(
            condition=condition,
            high_c=high,
            low_c=low,
            advice=self._advice(condition, high, low),
            source="open-meteo",
        )

    def _resolve_coords(self) -> tuple[float, float]:
        """用城市名查经纬度并缓存；查不到抛错，由 forecast() 退到兜底文案。"""
        if self._coords is not None:
            return self._coords
        params = {
            "name": self._city,
            "count": 1,
            "language": "zh",
            "format": "json",
        }
        data = self._get_json(GEOCODE_URL + "?" + urllib.parse.urlencode(params))
        results = data.get("results") or []
        if not results:
            raise RuntimeError(f"找不到城市「{self._city}」")
        self._coords = (results[0]["latitude"], results[0]["longitude"])
        return self._coords

    def _get_json(self, url: str) -> dict:
        """发一个带 UA 的 GET 并解析 JSON，超时取自构造参数。"""
        request = urllib.request.Request(url, headers={"User-Agent": "Eight-Doorbell/0.1"})
        with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _advice(condition: str, high: int, low: int) -> str:
        """按温度与降水挑一句穿衣提示，拼成一段中文建议。"""
        tips: list[str] = []
        if high >= 30:
            tips.append("白天偏热，注意防晒")
        if low <= 5:
            tips.append("早晚很冷，注意保暖")
        elif low <= 12:
            tips.append("早晚偏凉，出门带件外套")
        if "雨" in condition:
            tips.append("有雨，记得带伞")
        if "雪" in condition:
            tips.append("有雪，路面注意防滑")
        return "，".join(tips) if tips else "天气平稳，适合出门"


def forecast_text(forecast: Forecast, label: str = "今天") -> str:
    """中性播报，用于"今天天气怎么样"这类问答。"""
    return (
        f"{label}{forecast.condition}，"
        f"{forecast.low_c} 到 {forecast.high_c} 度，{forecast.advice}。"
    )


def care_text(forecast: Forecast) -> str:
    """早晨定时关怀，带问候语。"""
    return "早上好。" + forecast_text(forecast)
