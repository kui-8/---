"""网页测试台：页面路由、状态接口、模拟访客、问答桥接与照片读取。

测试用真实的 ThreadingHTTPServer + 后台事件循环，覆盖从 HTTP 到
WebState 的整条链路，而不是只测静态方法。
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app.config import Settings
from app.indoor import start_http_server
from app.models import Event, EventType
from app.snapshots import SnapshotStore
from app.store import EventStore
from app.web import WebState, build_simulated_visit


class _Answer:
    """模仿 router.Answer 的最小对象，WebState 只读这三个属性。"""

    def __init__(self, text: str, source: str, latency_ms: int) -> None:
        self.text = text
        self.source = source
        self.latency_ms = latency_ms


class _FakeRouter:
    """不加载真模型：记录问题并返回固定回答，验证桥接是否走通。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def ask(self, text: str, history=None) -> _Answer:
        self.calls.append(text)
        return _Answer("今天来过 2 位访客。", "local", 7)


class _FakeSpeaker:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    async def speak(self, text: str) -> None:
        self.spoken.append(text)

    async def stop(self) -> None:
        return None


class _NullInbox:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def put(self, event: Event) -> None:
        self.events.append(event)


class SimulatedVisitTest(unittest.TestCase):
    def test_fields_match_realtime_capture(self) -> None:
        # 模拟事件必须和摄像头抓拍的事件字段一致，历史里才分不出来
        event = build_simulated_visit(known=False, dwell_s=12, photo=True)
        payload = event.payload
        self.assertEqual(event.type, EventType.VISITOR_STRANGER)
        self.assertEqual(payload["dwell_s"], 12.0)
        self.assertIn("capture_time", payload)
        self.assertIn("visit_started_at", payload)
        self.assertEqual(payload["trigger"], "web_simulate")
        self.assertEqual(payload["snapshot_ext"], "png")
        self.assertTrue(payload["snapshot_b64"])

    def test_dwell_is_clamped(self) -> None:
        # 页面输入框可以手填极端值，构造时要收口
        event = build_simulated_visit(known=True, dwell_s=9999, photo=False)
        self.assertEqual(event.type, EventType.VISITOR_KNOWN)
        self.assertEqual(event.payload["dwell_s"], 600.0)
        self.assertNotIn("snapshot_b64", event.payload)


class WebApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.store = EventStore(":memory:")
        self.tmp = tempfile.TemporaryDirectory()
        self.snapshots = SnapshotStore(self.tmp.name)
        # 端口传 0 让系统分配，避免和本机正在跑的内机抢 8123
        self.settings = Settings(http_port=0)

        # 内机的协程要有一个真实运行中的事件循环，这里在后台线程里跑一个
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

        self.router = _FakeRouter()
        self.speaker = _FakeSpeaker()
        self.inbox = _NullInbox()
        self.state = WebState(
            self.loop,
            self.router,
            self.store,
            self.snapshots,
            self.speaker,
            self.settings,
            self.inbox.put,
        )
        self.httpd = start_http_server(self.settings, self.inbox, self.store, self.state)
        host, port = self.httpd.server_address[:2]
        self.base = f"http://{host}:{port}"

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=2)
        self.loop.close()
        self.store.close()
        self.tmp.cleanup()

    def _get(self, path: str) -> tuple[int, bytes]:
        with urlopen(self.base + path, timeout=5) as res:
            return res.status, res.read()

    def _json(self, path: str) -> dict:
        status, body = self._get(path)
        self.assertEqual(status, 200)
        return json.loads(body.decode("utf-8"))

    def _post(self, path: str, payload: dict) -> dict:
        request = Request(
            self.base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=10) as res:
            return json.loads(res.read().decode("utf-8"))

    def test_page_is_served(self) -> None:
        status, body = self._get("/")
        text = body.decode("utf-8")
        self.assertEqual(status, 200)
        self.assertIn("Eight", text)
        self.assertIn("/api/state", text)

    def test_state_lists_events(self) -> None:
        self.store.add(
            Event(
                EventType.VISITOR_STRANGER,
                payload={"dwell_s": 12.0, "capture_time": "2026-12-14T10:00:00"},
            )
        )
        data = self._json("/api/state?limit=5")
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["events"][0]["label"], "陌生访客")
        self.assertEqual(data["events"][0]["dwell_s"], 12.0)
        # 没有落盘照片时不能给出可访问地址
        self.assertIsNone(data["events"][0]["photo_url"])

    def test_ask_bridges_to_router(self) -> None:
        data = self._post("/api/ask", {"text": "今天谁来了"})
        self.assertTrue(data["ok"])
        self.assertEqual(data["answer"], "今天来过 2 位访客。")
        self.assertEqual(data["source"], "local")
        self.assertEqual(self.router.calls, ["今天谁来了"])

    def test_empty_question_is_rejected(self) -> None:
        data = self._post("/api/ask", {"text": "   "})
        self.assertFalse(data["ok"])

    def test_simulate_emits_event(self) -> None:
        data = self._post(
            "/api/simulate", {"known": False, "dwell_s": 12, "photo": True}
        )
        self.assertTrue(data["ok"])
        self.assertEqual(len(self.inbox.events), 1)
        payload = self.inbox.events[0].payload
        self.assertEqual(payload["dwell_s"], 12.0)
        self.assertIn("capture_time", payload)
        self.assertIn("snapshot_b64", payload)

    def test_say_calls_speaker(self) -> None:
        data = self._post("/api/say", {"text": "测试播报"})
        self.assertTrue(data["ok"])
        self.assertEqual(self.speaker.spoken, ["测试播报"])

    def test_media_serves_saved_photo(self) -> None:
        data = b"\x89PNG\r\n\x1a\nfake"
        path = self.snapshots.save("abc123", data, ext="png")
        self.assertIsNotNone(path)
        self.store.add(
            Event(
                EventType.VISITOR_STRANGER,
                payload={"snapshot_path": str(path)},
                id="abc123",
            )
        )
        status, body = self._get("/media/abc123")
        self.assertEqual(status, 200)
        self.assertEqual(body, data)

    def test_media_rejects_unknown_and_outside_paths(self) -> None:
        with self.assertRaises(HTTPError) as ctx:
            self._get("/media/missing")
        self.assertEqual(ctx.exception.code, 404)

        # payload 来自网络：即使被改成照片目录之外的路径也必须拒绝
        self.store.add(
            Event(
                EventType.VISITOR_STRANGER,
                payload={"snapshot_path": str(Path(__file__).resolve())},
                id="evil",
            )
        )
        with self.assertRaises(HTTPError) as ctx:
            self._get("/media/evil")
        self.assertEqual(ctx.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
