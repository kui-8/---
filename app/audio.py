"""录音层：把"麦克风录一句 → ASR → 文字"包装成和 LineSource 一样的行流。

分层的位置很关键：
- ``record_wav`` 只负责"录一段、编成 WAV"，不关心识别；
- ``SpeechLineSource`` 负责"录一句 → 交给 Transcriber → 返回文字"，
  对上层暴露的接口和终端模拟的 ``LineSource`` 完全一致。

所以 indoor.py 的交互编排、唤醒判定、连续对话窗口一行都不用改，
换输入源只换构造出来的对象。

依赖说明：录音用 sounddevice（可选依赖，``pip install sounddevice numpy``，
sounddevice 的 rec() 依赖 numpy）。
没装、没麦克风、被占用时都返回 None，由 ``SpeechLineSource`` 自动退回
键盘输入——开发和联调永远有一条能走通的路。
"""

from __future__ import annotations

import asyncio
import io
import logging
import wave
from collections.abc import Callable
from functools import partial

from app.asr import Transcriber
from app.notifier import ConsoleUi
from app.wake import LineSource

logger = logging.getLogger(__name__)

Recorder = Callable[[float, int], "bytes | None"]


def record_wav(
    duration_s: float, sample_rate: int = 16000, device: int | None = None
) -> bytes | None:
    """录一段单声道 16bit PCM，返回完整 WAV 字节；录不了返回 None。

    ``device`` 为 None 或负数时用系统默认输入设备，否则按 sounddevice 的设备序号录。
    """
    try:
        import sounddevice as sd
    except Exception as exc:  # 未安装或被禁用的环境
        logger.warning("[录音] 未安装 sounddevice，无法录音：%s", exc)
        return None

    frames = max(1, int(duration_s * sample_rate))
    extra = {"device": device} if device is not None and device >= 0 else {}

    # 统一用 float32 录制：部分设备（如 MME 下的笔记本阵列）不接受 int16，
    # 但 float32 都能用；录完再转成 16bit PCM 写 WAV。
    try:
        import numpy as np
    except Exception as exc:  # sounddevice 的 rec() 需要 numpy
        logger.warning("[录音] 未安装 numpy，无法录音：%s", exc)
        return None

    audio = None
    error: Exception | None = None
    for channels in (1, 2):
        try:
            audio = sd.rec(
                frames,
                samplerate=sample_rate,
                channels=channels,
                dtype="float32",
                **extra,
            )
            sd.wait()
            break
        except Exception as exc:  # 声道数不被支持时换立体声再试一次
            error = exc
            audio = None
    if audio is None:
        logger.warning("[录音] 麦克风不可用：%s", error)
        return None

    if audio.ndim > 1:
        audio = audio.mean(axis=1)  # 立体声降成单声道
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("int16")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


class SpeechLineSource:
    """录音 + 识别，实现与 ``LineSource`` 相同的 ``next_line()``。

    两种调用场景：
    - 唤醒阶段 ``next_line()`` 不带超时：当成"常驻麦克风"，没听清就继续录，
      不能因为一句空白或一次网络失败就退出唤醒循环；
    - 交互阶段 ``next_line(timeout)`` 带超时：只录一次，录音时长不超过等待
      窗口，返回 None 交给上层判断"没听到问题"。
    """

    def __init__(
        self,
        transcriber: Transcriber,
        ui: ConsoleUi,
        record_s: float = 4.0,
        sample_rate: int = 16000,
        recorder: Recorder | None = None,
        device: int | None = None,
    ) -> None:
        """``recorder`` 可注入替身（测试用），默认用 ``record_wav`` 录真麦克风。"""
        self._transcriber = transcriber
        self._ui = ui
        self._record_s = record_s
        self._sample_rate = sample_rate
        self._device = device if device is not None and device >= 0 else None
        self._recorder: Recorder = recorder or partial(record_wav, device=self._device)
        self._fallback: LineSource | None = None

    def start(self) -> None:
        """打印录音参数；录音按需触发，这里不启动常驻线程。"""
        # 录音是按需触发的，没有常驻线程；这里只把当前输入方式说清楚
        self._ui.hint(f"录音模式：每次约 {self._record_s:g} 秒，说完稍等识别结果")
        if self._device is not None:
            self._ui.hint(f"录音设备：序号 {self._device}")

    async def capture_once(self) -> str | None:
        """录一句并识别；没录到（无麦克风）或没听清时返回 None。"""
        wav = await asyncio.to_thread(self._recorder, self._record_s, self._sample_rate)
        if wav is None:
            return None
        return await self._recognize(wav)

    async def next_line(self, timeout: float | None = None) -> str | None:
        """等一行识别结果；``timeout`` 为 None 时一直录到听清为止。"""
        if self._fallback is not None:
            return await self._fallback.next_line(timeout=timeout)

        if timeout is None:
            # 常驻监听：空白录音、识别失败都不算结束
            while True:
                text = await self._capture(None)
                if text:
                    return text

        return await self._capture(timeout)

    # ---------------- 内部实现 ----------------

    async def _capture(self, timeout: float | None) -> str | None:
        """录一句并识别；录音不可用时切键盘输入并改走兜底源。"""
        duration = self._record_s if timeout is None else min(self._record_s, timeout)
        wav = await asyncio.to_thread(self._recorder, duration, self._sample_rate)
        if wav is None:
            self._switch_to_keyboard()
            return await self._fallback.next_line(timeout=timeout)  # type: ignore[union-attr]
        return await self._recognize(wav)

    async def _recognize(self, wav: bytes) -> str | None:
        """调用识别器；异常只丢这一句，空白结果归一成 None。"""
        try:
            text = await self._transcriber.transcribe(wav)
        except Exception as exc:
            # 一次识别失败只丢这一句，不能让整个语音交互挂掉
            logger.warning("[识别] 本次识别失败：%s", exc)
            self._ui.hint("没听清，请再说一次")
            return None
        return text.strip() or None

    def _switch_to_keyboard(self) -> None:
        """录音不可用时建一个键盘输入源，之后一直走它。"""
        if self._fallback is not None:
            return
        self._ui.hint("录音不可用，已退回键盘输入")
        self._fallback = LineSource()
        self._fallback.start()
