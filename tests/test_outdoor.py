"""外机断网缓存的单元测试：补传顺序、失败保留、成功清除、原子写回。"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import unittest
from unittest import mock

from app.config import Settings
from app.models import Event, EventType
from app.outdoor import _flush_spool, _snapshot_payload


def event_dict(ts: float) -> dict:
    return Event(EventType.VISITOR_STRANGER, ts=ts).to_dict()


class FlushSpoolTest(unittest.TestCase):
    def setUp(self) -> None:
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".jsonl", delete=False, encoding="utf-8"
        )
        self.spool = handle.name
        handle.close()
        self.settings = Settings(outdoor_spool_path=self.spool)

    def tearDown(self) -> None:
        for suffix in ("", ".tmp"):
            try:
                os.remove(self.spool + suffix)
            except FileNotFoundError:
                pass

    def _write(self, items: list[dict]) -> None:
        with open(self.spool, "w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    def _read(self) -> list[dict]:
        with open(self.spool, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def test_all_posted_clears_spool(self) -> None:
        self._write([event_dict(100), event_dict(200)])
        with mock.patch("app.outdoor._post", return_value=True):
            _flush_spool(self.settings)
        self.assertFalse(os.path.exists(self.spool))

    def test_failed_post_keeps_remaining(self) -> None:
        items = [event_dict(100), event_dict(200), event_dict(300)]
        self._write(items)
        with mock.patch("app.outdoor._post", return_value=False):
            _flush_spool(self.settings)
        self.assertEqual([i["id"] for i in self._read()], [i["id"] for i in items])

    def test_partial_success_drops_posted_items(self) -> None:
        items = [event_dict(100), event_dict(200), event_dict(300)]
        self._write(items)
        # 第一条成功、之后失败 → 只保留第 2、3 条
        with mock.patch("app.outdoor._post", side_effect=[True, False]):
            _flush_spool(self.settings)
        remaining = self._read()
        self.assertEqual([i["id"] for i in remaining], [items[1]["id"], items[2]["id"]])

    def test_missing_spool_is_noop(self) -> None:
        os.remove(self.spool)
        _flush_spool(self.settings)  # 不应抛异常


class SnapshotSourceTest(unittest.TestCase):
    def test_camera_is_preferred(self) -> None:
        settings = Settings(camera_enabled=True)
        with mock.patch("app.outdoor.camera_snapshot_jpeg", return_value=b"\xff\xd8fake"):
            payload = _snapshot_payload(100, False, settings)

        self.assertEqual(payload["snapshot_ext"], "jpg")
        self.assertEqual(payload["snapshot_source"], "camera")
        self.assertEqual(base64.b64decode(payload["snapshot_b64"]), b"\xff\xd8fake")

    def test_camera_failure_falls_back_to_demo(self) -> None:
        settings = Settings(camera_enabled=True)
        with mock.patch("app.outdoor.camera_snapshot_jpeg", return_value=None):
            payload = _snapshot_payload(100, False, settings)

        self.assertEqual(payload["snapshot_ext"], "png")
        self.assertEqual(payload["snapshot_source"], "demo")

    def test_camera_disabled_never_touches_device(self) -> None:
        settings = Settings(camera_enabled=False)
        with mock.patch("app.outdoor.camera_snapshot_jpeg") as camera:
            payload = _snapshot_payload(100, False, settings)

        camera.assert_not_called()
        self.assertEqual(payload["snapshot_source"], "demo")


if __name__ == "__main__":
    unittest.main()
