"""通知层：屏幕卡片 + 语音播报。

真实设备上这里会换成 LCD 渲染和音频 codec；上层只依赖 Decision，
所以替换这两个类不影响策略逻辑。
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import unicodedata

from app.config import Settings
from app.models import Channel, Decision
from app.sensors import Reading

logger = logging.getLogger(__name__)


def _display_width(text: str) -> int:
    """按终端显示宽度计算（中文算 2 格），保证卡片边框对齐。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    """按显示宽度右侧补空格，保证卡片边框对齐。"""
    return text + " " * max(0, width - _display_width(text))


class ConsoleUi:
    """终端版"显示屏"。"""

    def hint(self, text: str) -> None:
        """打印一条交互提示。"""
        print(f"[提示] {text}")

    def banner(self, settings: Settings, stored_events: int) -> None:
        """打印启动横幅：监听地址、历史事件数与关键策略参数。"""
        print("=" * 56)
        print("  Eight  ·  内机提醒中心")
        print("=" * 56)
        print(
            f"  监听 {settings.http_host}:{settings.http_port}/events"
            f"   历史事件 {stored_events} 条"
        )
        print(
            f"  静默 {settings.quiet_start_hour}:00-{settings.quiet_end_hour}:00"
            f"   单日播报上限 {settings.daily_speech_limit} 条"
            f"   合并窗口 {int(settings.merge_window_s)}s"
        )
        if settings.wake_enabled:
            print(
                f"  唤醒词「{settings.wake_word}」 · 实体按键作为兜底唤醒（硬件待接入）"
            )
        print("=" * 56)

    def show_card(self, title: str, lines: list[str]) -> None:
        """按中文宽画一个 ASCII 边框卡片。"""
        width = max([_display_width(title)] + [_display_width(line) for line in lines])
        border = "+" + "-" * (width + 2) + "+"
        print(border)
        print("| " + _pad(title, width) + " |")
        print(border)
        for line in lines:
            print("| " + _pad(line, width) + " |")
        print(border)

    def show_environment(self, reading: Reading, now_text: str) -> None:
        """打印一行温湿度读数。"""
        print(
            f"[环境] {reading.temperature_c:.1f}°C  "
            f"{reading.humidity_pct:.0f}%RH   {now_text}"
        )

    async def deliver(self, decision: Decision, speaker: "Speaker") -> None:
        """先显示卡片，语音通道再把同一句话交给 speaker 播报。"""
        detail = f"通道 {decision.channel.value}"
        if decision.reason:
            detail += f" · {decision.reason}"
        self.show_card(decision.title, [decision.text, detail])
        if decision.channel in (Channel.SPEECH, Channel.BOTH):
            await speaker.speak(decision.text)


class Speaker:
    """语音播报接口。"""

    async def speak(self, text: str) -> None:  # pragma: no cover - 由子类实现
        """播报一句话；子类必须实现。"""
        raise NotImplementedError

    async def stop(self) -> None:
        """打断当前播报；默认实现是空操作。"""
        return None


class ConsoleSpeaker(Speaker):
    """只打印，不出声。开发时默认用这个，避免调试被声音打断。"""

    async def speak(self, text: str) -> None:
        """只打印文本，不出声。"""
        print(f"[播报] {text}")


class SapiSpeaker(Speaker):
    """调用 Windows 系统语音（System.Speech），零依赖出声。

    没有可用中文语音包时会自动降级为纯文字输出。
    用子进程而不是阻塞调用，是为了唤醒时能立刻打断正在播的长句。
    """

    def __init__(self, active: bool) -> None:
        """``active`` 为 False 时退化成纯文字输出。"""
        self._active = active
        self._broken = False
        self._proc: asyncio.subprocess.Process | None = None

    async def speak(self, text: str) -> None:
        """先打印文本，再起子进程调系统语音念出来。"""
        print(f"[播报] {text}")
        if not self._active or self._broken:
            return

        path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", suffix=".txt", delete=False, encoding="utf-8"
            ) as handle:
                handle.write(text)
                path = handle.name
            # System.Speech 在部分环境会报“未安装语音”，COM 的 SAPI.SpVoice 更稳；
            # 优先挑中文语音，避免默认英文语音把中文读成乱码。
            script = (
                "$v = New-Object -ComObject SAPI.SpVoice;"
                "$zh = $v.GetVoices() | Where-Object {"
                " $_.GetDescription() -match 'Chinese|Huihui|zh-CN' } | Select-Object -First 1;"
                "if ($zh) { $v.Voice = $zh };"
                "$v.Rate = -1;"
                f"$v.Speak((Get-Content -Path '{path}' -Encoding UTF8 -Raw));"
            )
            proc = await asyncio.create_subprocess_exec(
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                script,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            self._proc = proc
            try:
                await asyncio.wait_for(proc.wait(), timeout=30)
            except TimeoutError:
                proc.kill()
        except Exception as exc:  # 语音包缺失、权限问题等
            self._broken = True
            logger.warning("[播报] TTS 不可用，已降级为文字输出：%s", exc)
        finally:
            self._proc = None
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass

    async def stop(self) -> None:
        """打断正在播报的子进程，最多等 2 秒后强杀。"""
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2)
        except TimeoutError:
            proc.kill()
