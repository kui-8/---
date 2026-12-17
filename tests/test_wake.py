"""唤醒层测试：唤醒词命中、唤醒行里残余问题、未唤醒提示。"""

from __future__ import annotations

import unittest

from app.wake import WakeWordDetector


class FakeUi:
    def __init__(self) -> None:
        self.hints: list[str] = []

    def hint(self, text: str) -> None:
        self.hints.append(text)


class FakeLines:
    def __init__(self, *items: str | None) -> None:
        self._items = list(items)

    async def next_line(self, timeout: float | None = None) -> str | None:
        return self._items.pop(0) if self._items else None


class WakeWordDetectorTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.ui = FakeUi()

    def detector(self, *lines: str | None) -> WakeWordDetector:
        return WakeWordDetector("小八", FakeLines(*lines), self.ui)  # type: ignore[arg-type]

    async def test_wake_with_inline_question(self) -> None:
        wake = self.detector("小八，今天谁来了")
        self.assertTrue(await wake.wait_for_wake())
        self.assertEqual(wake.pending_query, "今天谁来了")

    async def test_wake_without_question(self) -> None:
        wake = self.detector("小八")
        self.assertTrue(await wake.wait_for_wake())
        self.assertEqual(wake.pending_query, "")

    async def test_punctuation_is_trimmed(self) -> None:
        wake = self.detector("小八：天气怎么样？")
        self.assertTrue(await wake.wait_for_wake())
        self.assertEqual(wake.pending_query, "天气怎么样")

    async def test_line_without_wake_is_ignored(self) -> None:
        wake = self.detector("今天谁来了")
        self.assertFalse(await wake.wait_for_wake())
        self.assertIn("未检测到唤醒词", self.ui.hints[0])

    async def test_missing_wake_hint_is_shown_once(self) -> None:
        wake = self.detector("今天谁来了", "明天呢", "小八，后天呢")

        self.assertTrue(await wake.wait_for_wake())
        self.assertEqual(len(self.ui.hints), 1)
        self.assertIn("未检测到唤醒词", self.ui.hints[0])

    async def test_eof_stops_loop(self) -> None:
        wake = self.detector()
        self.assertFalse(await wake.wait_for_wake())
        self.assertEqual(wake.pending_query, "")


if __name__ == "__main__":
    unittest.main()
