"""网页测试台：把内机的收事件、查历史、问问题、模拟访客搬到浏览器。

只依赖标准库，直接复用内机已有的 8123 端口：

    GET  /                 测试页面
    GET  /api/state        事件、环境读数、播报日志、模型信息
    GET  /media/<event_id> 访客照片
    POST /api/ask          {"text": "..."}              文字提问
    POST /api/simulate     {"known": false, "dwell_s": 12, "photo": true}
    POST /api/say          {"text": "..."}              让内机读出来，测 TTS

分层和终端版保持一致：HTTP 只负责取参数、回 JSON，真正的业务流程
（落盘、策略、播报、问答）都复用内机现有的对象，不另写一套。

安全边界：默认只监听 127.0.0.1，且这些接口不校验 Token（页面自己用）。
把 http_host 改成 0.0.0.0 暴露到局域网时，请自己加反向代理鉴权。
"""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from app.config import Settings
from app.models import Decision, Event, EventType
from app.notifier import ConsoleUi, Speaker
from app.outdoor import demo_snapshot_png
from app.snapshots import SnapshotStore
from app.store import EventStore

# 页面文件放在项目根目录的 web/ 下，方便直接改 HTML 不用碰 Python
WEB_ROOT = Path(__file__).resolve().parent.parent / "web"

# 比路由内部的两个模型超时之和更宽，给慢速本机推理留余量
MAX_ASK_TIMEOUT_S = 90.0


def _iso(ts: float) -> str:
    """时间戳转成秒级 ISO 字符串，与外机上报的字段格式保持一致。"""
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def build_simulated_visit(known: bool, dwell_s: float, photo: bool) -> Event:
    """构造一条和真机字段一致的访客事件，走完整的内机处理链路。

    字段名和 outdoor.watch_camera 抓拍时写入的保持一致，这样网页模拟出来
    的记录，和真人站在摄像头前产生的记录，在历史里长得一模一样。
    """
    now = time.time()
    # 停留时长做个上限保护：页面输入框可以被手工改成极端值
    dwell = max(0.0, min(float(dwell_s), 600.0))
    payload = {
        "visit_started_at": _iso(now - dwell),   # 开始停留时刻 = 抓拍时刻 - 停留时长
        "capture_time": _iso(now),
        "dwell_s": round(dwell, 1),
        "door_opened": False,                    # 无门磁，恒为 False
        "trigger": "web_simulate",               # 和历史里的 face_dwell_timeout 区分
        "snapshot_source": "demo" if photo else "none",
    }
    if photo:
        # 复用外机的占位图生成器：纯标准库，不需要摄像头也能测照片链路
        png = demo_snapshot_png(now, known=known)
        payload["snapshot_ext"] = "png"
        payload["snapshot_b64"] = base64.b64encode(png).decode("ascii")
    return Event(
        EventType.VISITOR_KNOWN if known else EventType.VISITOR_STRANGER,
        ts=now,
        payload=payload,
    )


class WebState:
    """页面和后台事件循环之间的桥。

    HTTP 请求跑在独立的线程里，不能直接 await Router，所以统一用
    ``run_coroutine_threadsafe`` 把协程丢回内机的事件循环执行，再在当前
    线程等结果。这样网页和语音走的是同一套路由，不会出现两套行为。
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        router,
        store: EventStore,
        snapshots: SnapshotStore,
        speaker: Speaker,
        settings: Settings,
        emit,
    ) -> None:
        """拿到内机的事件循环与各业务对象，并准备播报日志和网页专用对话历史。"""
        self.loop = loop
        self.router = router
        self.store = store
        self.snapshots = snapshots
        self.speaker = speaker
        self.settings = settings
        self.emit = emit          # 把模拟事件丢进内机队列（即 EventInbox.put）
        self.reading = None       # 由 _sensor_loop 每次采样后更新
        # 播报记录是新到在前，页面直接按顺序渲染
        self._logs: deque[dict] = deque(maxlen=40)
        # 网页问答单独维护一份历史，避免和语音对话的上下文互相污染
        self._history: list[dict] = []
        self._lock = threading.Lock()

    # ---------------- 读 ----------------

    def page(self) -> str:
        """返回测试页面 HTML；每次现读文件，改完刷新即可生效。"""
        # 每次请求都读文件：改完 HTML 刷新页面即可生效，不用重启内机
        return (WEB_ROOT / "index.html").read_text(encoding="utf-8")

    def state_json(self, limit: int = 20) -> dict:
        """组装页面所需状态：最近事件、环境读数、播报日志、模型与关键配置。"""
        events = [self._event_json(event) for event in self.store.recent(limit)]
        reading = self.reading
        return {
            "events": events,
            "reading": (
                None
                if reading is None
                else {
                    "temperature_c": round(reading.temperature_c, 1),
                    "humidity_pct": round(reading.humidity_pct, 1),
                    "time": datetime.fromtimestamp(reading.ts).strftime("%H:%M:%S"),
                }
            ),
            "logs": list(self._logs),
            "model": self._model_info(),
            "config": {
                "capture_after_s": self.settings.capture_after_s,
                "quiet": (
                    f"{self.settings.quiet_start_hour}:00-"
                    f"{self.settings.quiet_end_hour}:00"
                ),
                "daily_speech_limit": self.settings.daily_speech_limit,
                "http_host": self.settings.http_host,
                "http_port": self.settings.http_port,
            },
            "count": self.store.count(),
        }

    def media_path(self, event_id: str) -> Path | None:
        """把事件 ID 换成磁盘上的照片路径；任何可疑路径一律不返回。"""
        event = self.store.get(event_id)
        if event is None:
            return None
        raw = str(event.payload.get("snapshot_path") or "")
        if not raw:
            return None
        try:
            resolved = Path(raw).resolve()
            root = self.snapshots.root.resolve()
        except OSError:
            return None
        # 只允许读照片根目录里的文件：payload 来自网络，可能被改成任意路径
        if root != resolved and root not in resolved.parents:
            return None
        return resolved if resolved.is_file() else None

    # ---------------- 写 ----------------

    def log_decision(self, decision: Decision) -> None:
        """内机每播报一次，网页这边抄一份，供"最近播报"展示。"""
        self._logs.appendleft(
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "title": decision.title,
                "text": decision.text,
                "channel": decision.channel.value,
            }
        )

    def ask(self, text: str) -> dict:
        """文字提问：跨线程调用内机路由，返回回答、来源与耗时。"""
        text = (text or "").strip()
        if not text:
            return {"ok": False, "error": "问题不能为空"}
        try:
            future = asyncio.run_coroutine_threadsafe(
                self.router.ask(text, history=self._history), self.loop
            )
            answer = future.result(timeout=MAX_ASK_TIMEOUT_S)
        except TimeoutError:
            # 路由内部已有两次超时降级；走到这里说明整体卡死，取消掉
            future.cancel()
            return {"ok": False, "error": "模型响应超时"}
        except Exception as exc:
            return {"ok": False, "error": f"问答失败：{exc}"}

        # 和语音侧一样只保留最近 N 轮，追问才有上下文、又不会越带越长
        with self._lock:
            self._history.extend(
                [
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": answer.text},
                ]
            )
            keep = max(1, self.settings.history_turns) * 2
            del self._history[: max(0, len(self._history) - keep)]
        return {
            "ok": True,
            "answer": answer.text,
            "source": getattr(answer, "source", ""),
            "latency_ms": int(getattr(answer, "latency_ms", 0) or 0),
        }

    def simulate(self, known: bool, dwell_s: float, photo: bool) -> dict:
        """模拟访客：事件进内机队列，后续照片、策略、播报全部走真实链路。"""
        event = build_simulated_visit(known, dwell_s, photo)
        self.emit(event)
        return {"ok": True, "event_id": event.id}

    def say(self, text: str) -> dict:
        """让内机把一段文字读出来，专门用来验证 TTS 有没有声音。"""
        text = (text or "").strip()
        if not text:
            return {"ok": False, "error": "内容不能为空"}
        try:
            future = asyncio.run_coroutine_threadsafe(self.speaker.speak(text), self.loop)
            future.result(timeout=40)
        except Exception as exc:
            return {"ok": False, "error": f"播报失败：{exc}"}
        return {"ok": True}

    # ---------------- 内部 ----------------

    def _event_json(self, event: Event) -> dict:
        """把数据库里的事件转成页面要的精简结构。"""
        # snapshot_b64 在落盘后已被移除；这里再挡一次，避免大字段进 JSON
        payload = {
            key: value
            for key, value in event.payload.items()
            if key != "snapshot_b64"
        }
        # 兼容旧事件：字段名曾经是 captured_at / presence_s
        capture_time = payload.get("capture_time") or payload.get("captured_at")
        dwell_s = payload.get("dwell_s", payload.get("presence_s"))
        return {
            "id": event.id,
            "type": event.type.value,
            "label": LABELS.get(event.type.value, event.type.value),
            "ts": event.ts,
            "time": datetime.fromtimestamp(event.ts).strftime("%m-%d %H:%M:%S"),
            "capture_time": capture_time,
            "dwell_s": dwell_s,
            "left_at": payload.get("left_at"),
            "door_opened": bool(payload.get("door_opened")),
            "trigger": payload.get("trigger", ""),
            # 只有落盘成功的照片才给可访问地址，页面据此决定显示缩略图还是占位块
            "photo_url": f"/media/{event.id}" if payload.get("snapshot_path") else None,
        }

    def _model_info(self) -> dict:
        """页面顶部状态条用的模型信息；联网模型要看 Key 在不在。"""
        online_key = os.environ.get(self.settings.llm_online_api_key_env, "").strip()
        return {
            "local": f"{self.settings.llm_provider} / {self.settings.llm_model}",
            "online": (
                f"{self.settings.llm_online_provider} / {self.settings.llm_online_model}"
                if online_key
                else "未启用"
            ),
        }


# 事件类型 → 中文标签；sensor_alert 这类事件在网页上只展示时间
LABELS = {
    "visitor_stranger": "陌生访客",
    "visitor_known": "家人",
    "doorbell_press": "门铃",
    "sensor_alert": "环境",
    "unknown": "未知",
}


class RecordingUi(ConsoleUi):
    """终端照常输出，同时把每次播报抄一份给网页。

    继承而不是替换：调试时终端日志仍然完整，网页只是多一个观察窗口。
    """

    def __init__(self, state: WebState) -> None:
        """包一层 WebState，用来把每次播报抄进网页日志。"""
        super().__init__()
        self._state = state

    async def deliver(self, decision: Decision, speaker: Speaker) -> None:
        """照常走终端播报，额外往网页的“最近播报”记一条。"""
        await super().deliver(decision, speaker)
        self._state.log_decision(decision)


def guess_content_type(path: Path) -> str:
    """按扩展名猜 Content-Type；猜不到退回二进制流，浏览器仍能下载查看。"""
    # 照片目前只有 jpg/png，识别不出来时按二进制流返回，浏览器仍能下载查看
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def dumps(payload: dict) -> bytes:
    """统一用 UTF-8 + 不转义中文，curl 看接口时也是可读的中文。"""
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")
