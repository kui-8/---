"""访客照片落盘测试：写入、payload 改写、非法输入、清理与占位图有效性。"""

from __future__ import annotations

import base64
import os
import struct
import tempfile
import time
import unittest
from pathlib import Path

from app.models import Event, EventType
from app.outdoor import demo_snapshot_png
from app.snapshots import SnapshotStore, file_age_days


def make_event(data: bytes = b"fake-jpeg", ts: float | None = None, **payload) -> Event:
    body = {
        "snapshot_ext": "jpg",
        "snapshot_b64": base64.b64encode(data).decode("ascii"),
        **payload,
    }
    return Event(EventType.VISITOR_STRANGER, ts=ts or time.time(), payload=body)


class SnapshotStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "snapshots"
        self.store = SnapshotStore(self.root, retention_days=7, max_bytes=1024)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_save_event_writes_file_and_rewrites_payload(self) -> None:
        event = make_event(b"\x89PNG-data")
        path = self.store.save_event(event)

        assert path is not None
        self.assertTrue(path.exists())
        self.assertEqual(path.read_bytes(), b"\x89PNG-data")
        self.assertEqual(event.payload["snapshot_path"], str(path))
        self.assertEqual(event.payload["snapshot_bytes"], 9)
        self.assertNotIn("snapshot_b64", event.payload)

    def test_missing_image_is_noop(self) -> None:
        event = Event(EventType.VISITOR_STRANGER, payload={})
        self.assertIsNone(self.store.save_event(event))

    def test_invalid_base64_is_dropped(self) -> None:
        event = Event(
            EventType.VISITOR_STRANGER,
            payload={"snapshot_ext": "jpg", "snapshot_b64": "不是base64!!"},
        )
        self.assertIsNone(self.store.save_event(event))
        self.assertNotIn("snapshot_b64", event.payload)

    def test_oversized_image_is_dropped(self) -> None:
        event = make_event(b"x" * 2000)  # max_bytes = 1024
        self.assertIsNone(self.store.save_event(event))
        self.assertNotIn("snapshot_b64", event.payload)

    def test_unsafe_event_id_stays_inside_root(self) -> None:
        event = make_event()
        event.id = "../../etc/passwd"
        path = self.store.save_event(event)

        assert path is not None
        self.assertEqual(path.parent.parent, self.root)
        self.assertEqual(path.name, "etcpasswd.jpg")

    def test_unknown_extension_falls_back_to_jpg(self) -> None:
        event = make_event(snapshot_ext="exe")
        path = self.store.save_event(event)

        assert path is not None
        self.assertEqual(path.suffix, ".jpg")

    def test_cleanup_removes_only_expired_files(self) -> None:
        old = self.store.save("old", b"old", ts=time.time())
        fresh = self.store.save("fresh", b"fresh", ts=time.time())
        assert old is not None and fresh is not None

        now = time.time()
        stale = now - 8 * 86400
        os.utime(old, (stale, stale))

        removed = self.store.cleanup(now=now)

        self.assertEqual(removed, 1)
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists())
        self.assertLess(file_age_days(fresh, now), 1)

    def test_cleanup_removes_empty_date_dirs(self) -> None:
        path = self.store.save("old", b"old", ts=time.time())
        assert path is not None
        folder = path.parent
        stale = time.time() - 30 * 86400
        os.utime(path, (stale, stale))

        self.store.cleanup()

        self.assertFalse(folder.exists())

    def test_cleanup_without_root_is_noop(self) -> None:
        self.assertEqual(SnapshotStore(self.root / "missing").cleanup(), 0)

    def test_retention_zero_disables_cleanup(self) -> None:
        path = self.store.save("keep", b"keep", ts=time.time())
        assert path is not None
        stale = time.time() - 30 * 86400
        os.utime(path, (stale, stale))

        store = SnapshotStore(self.root, retention_days=0)
        self.assertEqual(store.cleanup(), 0)
        self.assertTrue(path.exists())


class DemoSnapshotTest(unittest.TestCase):
    def test_generates_valid_png_header(self) -> None:
        png = demo_snapshot_png(time.time())

        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        width, height = struct.unpack(">II", png[16:24])
        self.assertEqual((width, height), (240, 180))
        # 压缩后的占位图应该很小，不能把事件接口撑爆
        self.assertLess(len(png), 100_000)

    def test_known_and_stranger_differ(self) -> None:
        self.assertNotEqual(
            demo_snapshot_png(time.time(), known=True),
            demo_snapshot_png(time.time(), known=False),
        )


if __name__ == "__main__":
    unittest.main()
