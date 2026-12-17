"""ASR 层：把一段 WAV 音频转成文字。

和 llm.py 保持同一套模式，原因是这两个模块面对的问题完全一样：

- ``Transcriber`` 协议：本地 SenseVoice / Mock / OpenAI 兼容各一个实现，
  换后端不改调用方；
- ``build_transcriber`` 在配置错误、缺 Key、模型缺失时返回 None，
  应用退回键盘输入，不崩机；
- 推理和网络请求都走 ``asyncio.to_thread``，不阻塞事件循环——门铃响铃
  不能被识别拖慢（这条和 weather.py 的处理一致）。

默认走本地 sherpa-onnx + SenseVoice：离线、免费、中文识别质量好，
模型目录见 ``Settings.asr_model_dir``。云端 Whisper 只作为可选方案保留。
"""

from __future__ import annotations

import array
import asyncio
import io
import json
import logging
import os
import sys
import threading
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Protocol

from app.config import Settings

logger = logging.getLogger(__name__)


class Transcriber(Protocol):
    """一句音频进，一行文字出。返回空串表示"没听清"。"""

    async def transcribe(self, wav: bytes) -> str:
        """识别一句 WAV 音频，返回文字；没听清时返回空串。"""
        ...


class MockTranscriber:
    """按脚本返回识别结果。

    存在的理由和 MockProvider 一样：没有云 Key、没有麦克风的机器上，
    也能把"录音 → 识别 → 唤醒判定 → 回答"整条链路跑通并写测试。
    """

    def __init__(
        self,
        script: list[str] | None = None,
        default_text: str = "",
    ) -> None:
        """``script`` 按顺序返回，用完后返回 ``default_text``；``calls`` 记录收到的音频。"""
        self._script = list(script or [])
        self._default = default_text
        self.name = "mock"
        self.calls: list[bytes] = []

    async def transcribe(self, wav: bytes) -> str:
        """记录本次音频，返回脚本里的下一句或默认文本。"""
        self.calls.append(wav)
        if self._script:
            return self._script.pop(0)
        return self._default


class OpenAIWhisperTranscriber:
    """OpenAI 兼容的语音识别接口：``POST {base_url}/audio/transcriptions``。

    这个协议被 OpenAI、Groq、SiliconFlow、以及大量本地 faster-whisper
    服务实现，所以换服务商只需要改 base_url 和 model。
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        timeout_s: float = 12.0,
        language: str = "zh",
    ) -> None:
        """``base_url`` 是服务根地址（这里补 /audio/transcriptions），Key 从环境变量读。"""
        self._url = f"{base_url.rstrip('/')}/audio/transcriptions"
        self._model = model
        self._key_env = api_key_env
        self._timeout_s = timeout_s
        self._language = language
        self.name = f"openai/{model}"

    async def transcribe(self, wav: bytes) -> str:
        """把整段 WAV 丢到线程里去请求云端识别，不阻塞事件循环。"""
        return await asyncio.to_thread(self._post, wav)

    def _post(self, wav: bytes) -> str:
        """同步发 multipart 请求，返回识别文本；缺 Key 或 HTTP 错误抛异常。"""
        api_key = os.environ.get(self._key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"未设置环境变量 {self._key_env}")

        boundary = f"----eight{uuid.uuid4().hex}"
        body = _multipart(
            boundary,
            fields={"model": self._model, "language": self._language},
            filename="audio.wav",
            payload=wav,
        )
        request = urllib.request.Request(
            self._url,
            data=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:200]
            raise RuntimeError(f"识别接口 HTTP {exc.code}: {detail}") from exc

        # 各家返回体略有差异，只认 text 字段，缺失就当作没听清
        return str(data.get("text") or "").strip()


class SherpaSenseVoiceTranscriber:
    """本地离线识别（sherpa-onnx + SenseVoice），免费且不联网。

    模型目录里需要两个文件（官方发布包里自带）：``model.int8.onnx``、
    ``tokens.txt``。识别器在第一次使用时加载（1–2 秒），之后常驻内存，
    每次识别通常在几十到几百毫秒。

    放在门铃里的意义：断网也能听懂唤醒后的指令，且没有按次计费。
    """

    def __init__(
        self,
        model: str,
        tokens: str,
        language: str = "zh",
        num_threads: int = 2,
        use_itn: bool = True,
        recognizer=None,
    ) -> None:
        """``recognizer`` 可注入替身（测试用）；不注入时首次识别才加载模型。"""
        self._model = model
        self._tokens = tokens
        self._language = language
        self._num_threads = num_threads
        self._use_itn = use_itn
        self._recognizer = recognizer
        # 识别器内部不是线程安全的，多路录音时串行解码
        self._lock = threading.Lock()
        self.name = "sherpa/sensevoice"

    async def transcribe(self, wav: bytes) -> str:
        """本地解码一段 WAV，返回识别文本。"""
        return await asyncio.to_thread(self._run, wav)

    def _run(self, wav: bytes) -> str:
        """解码 WAV 后串行调用识别器（识别器内部不是线程安全的）。"""
        sample_rate, samples = _decode_wav(wav)
        recognizer = self._recognizer or self._load()
        with self._lock:
            stream = recognizer.create_stream()
            stream.accept_waveform(sample_rate, samples)
            recognizer.decode_stream(stream)
            return str(stream.result.text or "").strip()

    def _load(self):
        """惰性导入 sherpa_onnx 并建识别器，之后常驻内存复用。"""
        import sherpa_onnx

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=self._model,
            tokens=self._tokens,
            num_threads=self._num_threads,
            use_itn=self._use_itn,
            debug=False,
            language=self._language,
        )
        return self._recognizer


def _decode_wav(wav: bytes) -> tuple[int, list[float]]:
    """WAV 字节 → (采样率, [-1, 1] 的浮点样本)。"""
    with wave.open(io.BytesIO(wav), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())

    if width != 2:
        raise ValueError(f"只支持 16bit PCM，收到 {width * 8}bit")

    raw = array.array("h")
    raw.frombytes(frames)
    if sys.byteorder == "big":
        raw.byteswap()

    samples = [value / 32768.0 for value in raw]
    if channels > 1:
        # 立体声按帧取平均，模型只吃单声道
        samples = [
            sum(samples[i : i + channels]) / channels
            for i in range(0, len(samples), channels)
        ]
    return sample_rate, samples


def _multipart(
    boundary: str,
    fields: dict[str, str],
    filename: str,
    payload: bytes,
) -> bytes:
    """手写 multipart/form-data：为了不引入 requests 之类的第三方依赖。"""
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
            f"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="{filename}"\r\nContent-Type: audio/wav\r\n\r\n'.encode("utf-8")
    )
    parts.append(payload)
    parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts)


def build_transcriber(settings: Settings) -> Transcriber | None:
    """按配置构造识别器；不可用时返回 None，退回键盘输入。"""
    kind = settings.asr_provider.strip().lower()
    if kind in ("", "none", "off"):
        return None
    if kind == "mock":
        return MockTranscriber(default_text="")

    if kind in ("sherpa", "sensevoice", "local"):
        model_dir = Path(settings.asr_model_dir)
        model = model_dir / "model.int8.onnx"
        tokens = model_dir / "tokens.txt"
        if not model.exists() or not tokens.exists():
            logger.warning(
                "[识别] 本地模型不完整（%s 下需要 model.int8.onnx 与 tokens.txt），"
                "本次退回键盘输入",
                model_dir,
            )
            return None
        return SherpaSenseVoiceTranscriber(
            str(model),
            str(tokens),
            language=settings.asr_language,
        )

    if kind in ("openai", "openai_compatible", "whisper"):
        api_key = os.environ.get(settings.asr_api_key_env, "").strip()
        if not api_key:
            logger.warning(
                "[识别] 未设置环境变量 %s，本次退回键盘输入", settings.asr_api_key_env
            )
            return None
        return OpenAIWhisperTranscriber(
            settings.asr_base_url,
            settings.asr_model,
            settings.asr_api_key_env,
            timeout_s=settings.asr_timeout_s,
            language=settings.asr_language,
        )

    logger.warning("[识别] 未知的 asr_provider=%s，本次退回键盘输入", settings.asr_provider)
    return None
