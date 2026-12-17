"""抓拍判定测试：停留门槛、开门分支、只抓一次、冷却。"""

from __future__ import annotations

import unittest

from app.presence import PresenceMonitor


class PresenceMonitorTest(unittest.TestCase):
    def monitor(self, **kwargs) -> PresenceMonitor:
        options = {"capture_after_s": 6.0, "min_presence_s": 2.0, "cooldown_s": 10.0}
        options.update(kwargs)
        return PresenceMonitor(**options)  # type: ignore[arg-type]

    def test_short_stay_is_passed_by(self) -> None:
        monitor = self.monitor()
        self.assertTrue(monitor.pir(0.0))
        self.assertFalse(monitor.tick(1.0))

        report = monitor.leave(1.5)

        self.assertEqual(report.reason, "passed_by")
        self.assertFalse(report.captured)
        self.assertAlmostEqual(report.dwell_s, 1.5)

    def test_capture_once_after_threshold(self) -> None:
        monitor = self.monitor()
        monitor.pir(0.0)

        self.assertFalse(monitor.tick(5.9))
        self.assertTrue(monitor.tick(6.0))
        self.assertFalse(monitor.tick(7.0))  # 同一次停留只抓一次

        report = monitor.leave(7.0)

        self.assertEqual(report.reason, "dwell_timeout")
        self.assertTrue(report.captured)
        self.assertAlmostEqual(report.capture_after_s or 0, 6.0)
        self.assertAlmostEqual(report.dwell_s, 7.0)
        self.assertFalse(report.door_opened)

    def test_ten_second_threshold_for_camera_watch(self) -> None:
        monitor = self.monitor(capture_after_s=10.0, min_presence_s=0.0)
        monitor.pir(0.0)

        self.assertFalse(monitor.tick(9.9))
        self.assertTrue(monitor.tick(10.0))

        report = monitor.leave(10.2)
        self.assertEqual(report.reason, "dwell_timeout")
        self.assertAlmostEqual(report.capture_after_s or 0, 10.0)

    def test_min_presence_wins_over_small_capture_threshold(self) -> None:
        monitor = self.monitor(capture_after_s=1.0, min_presence_s=2.0)
        monitor.pir(0.0)

        self.assertFalse(monitor.tick(1.5))
        self.assertTrue(monitor.tick(2.0))

    def test_door_opened_prevents_capture(self) -> None:
        monitor = self.monitor()
        monitor.pir(0.0)
        monitor.door_opened(2.0)

        self.assertFalse(monitor.tick(6.5))

        report = monitor.leave(8.0)

        self.assertEqual(report.reason, "door_opened")
        self.assertTrue(report.door_opened)
        self.assertFalse(report.captured)
        self.assertAlmostEqual(report.door_opened_after_s or 0, 2.0)

    def test_door_opened_after_capture_keeps_capture(self) -> None:
        monitor = self.monitor()
        monitor.pir(0.0)
        self.assertTrue(monitor.tick(6.0))
        monitor.door_opened(8.0)

        report = monitor.leave(9.0)

        self.assertEqual(report.reason, "dwell_timeout")
        self.assertTrue(report.captured)
        self.assertTrue(report.door_opened)

    def test_left_early_without_capture(self) -> None:
        monitor = self.monitor()
        monitor.pir(0.0)
        monitor.tick(4.0)

        report = monitor.leave(4.0)

        self.assertEqual(report.reason, "left_early")
        self.assertFalse(report.captured)

    def test_cooldown_blocks_next_pir(self) -> None:
        monitor = self.monitor(cooldown_s=10.0)
        monitor.pir(0.0)
        monitor.leave(1.0)

        self.assertFalse(monitor.pir(5.0))
        self.assertTrue(monitor.pir(11.0))

    def test_pir_while_active_is_ignored(self) -> None:
        monitor = self.monitor()
        self.assertTrue(monitor.pir(0.0))
        self.assertFalse(monitor.pir(1.0))
        self.assertAlmostEqual(monitor.leave(3.0).dwell_s, 3.0)

    def test_leave_without_session_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            self.monitor().leave(1.0)


if __name__ == "__main__":
    unittest.main()
