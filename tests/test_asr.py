"""ASR 层测试：本地假服务验证 multipart 往返、工厂降级、录音行流。"""

from __future__ import annotations

import array
import io
import json
import os
import tempfile
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app.asr import (
    MockTranscriber,
    OpenAIWhisperTranscriber,
    SherpaSenseVoiceTranscriber,
    build_transcriber,
)
from app.audio import SpeechLineSource
from app.config import Settings

WAV = b"RIFF\x00\x00\x00\x00WAVEfmt fake-audio-bytes"


class FakeServer:
    """最小可用的 /audio/transcriptions 假服务，记录原始请求。"""

    def __init__(self, reply: dict | str, status: int = 200) -> None:
        self.capture: dict = {}
        capture = self.capture

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                capture["path"] = self.path
                capture["auth"] = self.headers.get("Authorization")
                capture["content_type"] = self.headers.get("Content-Type")
                capture["body"] = self.rfile.read(length)

                body = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
                data = body.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args) -> None:  # 静音
                pass

        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


class OpenAIWhisperTranscriberTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.server: FakeServer | None = None

    def tearDown(self) -> None:
        if self.server is not None:
            self.server.close()

    def transcriber(self, reply, status: int = 200, **kwargs) -> OpenAIWhisperTranscriber:
        self.server = FakeServer(reply, status)
        options = {"timeout_s": 5.0, "language": "zh"}
        options.update(kwargs)
        return OpenAIWhisperTranscriber(
            self.server.base_url, "whisper-1", "EIGHT_TEST_ASR_KEY", **options  # type: ignore[arg-type]
        )

    async def test_request_shape_and_text(self) -> None:
        transcriber = self.transcriber({"text": " 小八，今天谁来了 "})
        with mock.patch.dict(os.environ, {"EIGHT_TEST_ASR_KEY": "sk-asr"}):
            text = await transcriber.transcribe(WAV)

        self.assertEqual(text, "小八，今天谁来了")
        assert self.server is not None
        capture = self.server.capture
        self.assertEqual(capture["path"], "/v1/audio/transcriptions")
        self.assertEqual(capture["auth"], "Bearer sk-asr")
        self.assertTrue(capture["content_type"].startswith("multipart/form-data; boundary="))

        body = capture["body"]
        self.assertIn(b'name="model"\r\n\r\nwhisper-1', body)
        self.assertIn(b'name="language"\r\n\r\nzh', body)
        self.assertIn(b'name="file"; filename="audio.wav"', body)
        self.assertIn(b"Content-Type: audio/wav", body)
        self.assertIn(WAV, body)

    async def test_missing_text_field_is_empty(self) -> None:
        transcriber = self.transcriber({"foo": "bar"})
        with mock.patch.dict(os.environ, {"EIGHT_TEST_ASR_KEY": "sk-asr"}):
            self.assertEqual(await transcriber.transcribe(WAV), "")

    async def test_missing_api_key_raises(self) -> None:
        transcriber = self.transcriber({"text": "不该走到这里"})
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EIGHT_TEST_ASR_KEY", None)
            with self.assertRaises(RuntimeError) as ctx:
                await transcriber.transcribe(WAV)
        self.assertIn("EIGHT_TEST_ASR_KEY", str(ctx.exception))

    async def test_http_error_raises_with_detail(self) -> None:
        transcriber = self.transcriber({"error": "boom"}, status=500)
        with mock.patch.dict(os.environ, {"EIGHT_TEST_ASR_KEY": "sk-asr"}):
            with self.assertRaises(RuntimeError) as ctx:
                await transcriber.transcribe(WAV)
        self.assertIn("HTTP 500", str(ctx.exception))


class BuildTranscriberTest(unittest.TestCase):
    def test_none_provider(self) -> None:
        self.assertIsNone(build_transcriber(Settings(asr_provider="none")))

    def test_mock_provider(self) -> None:
        self.assertIsInstance(build_transcriber(Settings(asr_provider="mock")), MockTranscriber)

    def test_missing_api_key_degrades(self) -> None:
        settings = Settings(asr_provider="openai", asr_api_key_env="EIGHT_TEST_MISSING_ASR")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EIGHT_TEST_MISSING_ASR", None)
            self.assertIsNone(build_transcriber(settings))

    def test_api_key_from_env(self) -> None:
        settings = Settings(asr_provider="openai", asr_api_key_env="EIGHT_TEST_ASR_KEY")
        with mock.patch.dict(os.environ, {"EIGHT_TEST_ASR_KEY": "sk-local"}):
            self.assertIsInstance(build_transcriber(settings), OpenAIWhisperTranscriber)

    def test_unknown_provider_degrades(self) -> None:
        self.assertIsNone(build_transcriber(Settings(asr_provider="unknown-backend")))

    def test_sherpa_without_model_degrades(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(asr_provider="sherpa", asr_model_dir=tmp)
            self.assertIsNone(build_transcriber(settings))

    def test_sherpa_with_model_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "model.int8.onnx").write_bytes(b"onnx")
            Path(tmp, "tokens.txt").write_text("a 0\n", encoding="utf-8")
            transcriber = build_transcriber(
                Settings(asr_provider="sherpa", asr_model_dir=tmp)
            )
        self.assertIsInstance(transcriber, SherpaSenseVoiceTranscriber)


class FakeStream:
    def __init__(self, text: str = " 小八，今天谁来了 ") -> None:
        self.result = SimpleNamespace(text=text)
        self.sample_rate: int | None = None
        self.samples: list[float] | None = None

    def accept_waveform(self, sample_rate: int, samples) -> None:
        self.sample_rate = sample_rate
        self.samples = list(samples)


class FakeRecognizer:
    def __init__(self) -> None:
        self.stream = FakeStream()
        self.decoded = 0

    def create_stream(self) -> FakeStream:
        return self.stream

    def decode_stream(self, stream: FakeStream) -> None:
        self.decoded += 1


def make_wav(samples: list[int], rate: int = 16000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(array.array("h", samples).tobytes())
    return buffer.getvalue()


class SherpaSenseVoiceTranscriberTest(unittest.IsolatedAsyncioTestCase):
    async def test_wav_is_normalized_and_decoded(self) -> None:
        recognizer = FakeRecognizer()
        transcriber = SherpaSenseVoiceTranscriber("m", "t", recognizer=recognizer)

        text = await transcriber.transcribe(make_wav([0, 16384, -16384]))

        self.assertEqual(text, "小八，今天谁来了")
        self.assertEqual(recognizer.stream.sample_rate, 16000)
        self.assertEqual(recognizer.stream.samples, [0.0, 0.5, -0.5])
        self.assertEqual(recognizer.decoded, 1)

    async def test_stereo_is_downmixed(self) -> None:
        recognizer = FakeRecognizer()
        transcriber = SherpaSenseVoiceTranscriber("m", "t", recognizer=recognizer)

        await transcriber.transcribe(make_wav([16384, 0, 0, 16384], channels=2))

        self.assertEqual(recognizer.stream.samples, [0.25, 0.25])

    async def test_invalid_wav_raises(self) -> None:
        transcriber = SherpaSenseVoiceTranscriber(
            "m", "t", recognizer=FakeRecognizer()
        )
        with self.assertRaises(wave.Error):
            await transcriber.transcribe(b"not-a-wav")


class MockTranscriberTest(unittest.IsolatedAsyncioTestCase):
    async def test_script_order_and_calls(self) -> None:
        transcriber = MockTranscriber(["小八", "今天谁来了"])
        self.assertEqual(await transcriber.transcribe(WAV), "小八")
        self.assertEqual(await transcriber.transcribe(WAV + b"!"), "今天谁来了")
        self.assertEqual(len(transcriber.calls), 2)
        self.assertEqual(transcriber.calls[0], WAV)
        # 脚本用完回落到默认值
        self.assertEqual(await transcriber.transcribe(WAV), "")


class FakeRecorder:
    def __init__(self, *results: bytes | None) -> None:
        self._results = list(results)
        self.durations: list[float] = []

    def __call__(self, duration: float, sample_rate: int) -> bytes | None:
        self.durations.append(duration)
        return self._results.pop(0) if self._results else None


class FakeUi:
    def __init__(self) -> None:
        self.hints: list[str] = []

    def hint(self, text: str) -> None:
        self.hints.append(text)


class SpeechLineSourceTest(unittest.IsolatedAsyncioTestCase):
    def source(
        self, recorder: FakeRecorder, *script: str
    ) -> tuple[SpeechLineSource, MockTranscriber, FakeUi]:
        transcriber = MockTranscriber(list(script))
        ui = FakeUi()
        return (
            SpeechLineSource(transcriber, ui, record_s=4.0, recorder=recorder),  # type: ignore[arg-type]
            transcriber,
            ui,
        )

    async def test_capture_once_returns_text(self) -> None:
        lines, transcriber, _ = self.source(FakeRecorder(WAV), "小八")
        self.assertEqual(await lines.capture_once(), "小八")
        self.assertEqual(transcriber.calls, [WAV])

    async def test_capture_once_without_recording(self) -> None:
        lines, _, _ = self.source(FakeRecorder(None))
        self.assertIsNone(await lines.capture_once())

    async def test_interaction_timeout_shortens_recording(self) -> None:
        recorder = FakeRecorder(WAV)
        lines, _, _ = self.source(recorder, "天气怎么样")
        self.assertEqual(await lines.next_line(timeout=2.0), "天气怎么样")
        self.assertEqual(recorder.durations, [2.0])

    async def test_empty_transcription_is_none(self) -> None:
        lines, _, _ = self.source(FakeRecorder(WAV), "")
        self.assertIsNone(await lines.next_line(timeout=4.0))

    async def test_listening_mode_skips_empty_and_errors(self) -> None:
        # 常驻监听下空白结果不能结束唤醒循环，要一直录到有内容为止
        recorder = FakeRecorder(WAV, WAV, WAV)
        lines, _, _ = self.source(recorder, "", "小八")
        self.assertEqual(await lines.next_line(), "小八")

    async def test_failure_only_drops_one_turn(self) -> None:
        class BrokenTranscriber:
            async def transcribe(self, wav: bytes) -> str:
                raise RuntimeError("网络断了")

        ui = FakeUi()
        lines = SpeechLineSource(
            BrokenTranscriber(),  # type: ignore[arg-type]
            ui,
            record_s=1.0,
            recorder=FakeRecorder(WAV),  # type: ignore[arg-type]
        )
        self.assertIsNone(await lines.capture_once())
        self.assertIn("没听清", ui.hints[-1])


if __name__ == "__main__":
    unittest.main()
