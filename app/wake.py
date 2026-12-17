"""唤醒层：唤醒词为主唤醒，实体按键为兜底唤醒。

真实设备上的链路（替换本文件即可，其他模块不用动）：
    麦克风 → 16k 环形缓冲 → KWS 常开检测（sherpa-onnx / openWakeWord）
    → 命中「小八」→ 唤醒事件 → 进入交互窗口 → VAD 截取一句话 → ASR

软件阶段用终端输入模拟"麦克风 + KWS"：
输入任意包含唤醒词的一行文字，就等价于硬件上检测到唤醒词。
这样"唤醒 → 交互窗口"整条链路可以先跑通，后面换真 KWS 只改这个文件。

=====================================================================
【备用唤醒：实体按键】—— 当前只写契约，不实现 GPIO 层
=====================================================================
唤醒词失效或误唤醒被用户关掉时，内机面板上的实体按键必须仍然可用：

1. 短按 → 与唤醒词走同一个入口（indoor._start_interaction），
   也就是"按键唤醒"和"说小八"对上层完全等价，不写第二套逻辑。
2. 长按 3 秒 → 物理闭麦：切断麦克风供电，KWS 与 ASR 都停。
   这是隐私敏感用户能"确定它没在听"的唯一手段，也是 KWS 故障时的保险丝。
3. 按键唤醒不依赖 KWS，功耗与误唤醒都为零，所以保留它是低成本高收益。
4. 硬件上按键是中断唤醒，MCU 为主控时不需要 CPU 常开。

待接入时新增 ``ButtonWake``，与 ``WakeWordDetector`` 实现同一个
``wait_for_wake()`` 接口，indoor 的编排逻辑无需修改。
"""

from __future__ import annotations

import asyncio
import sys
import threading
from typing import Protocol

from app.notifier import ConsoleUi


class LineInput(Protocol):
    """"说一句"的输入源：终端行流和「录音 + ASR」都实现它。

    indoor 的交互编排只依赖这个协议，所以换输入方式不用改交互逻辑。
    """

    def start(self) -> None:
        """启动输入源（起线程或开录音），在事件循环里调用一次。"""
        ...

    async def next_line(self, timeout: float | None = None) -> str | None:
        """取下一句输入；超时或输入结束返回 None。"""
        ...


class LineSource:
    """把终端输入变成可异步消费的行流，替代真实设备的音频流。"""

    def __init__(self) -> None:
        """建一个队列，把终端阻塞读转成可 await 的异步行流。"""
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """记住当前事件循环并起一个守护线程读 stdin。"""
        self._loop = asyncio.get_running_loop()
        self._thread = threading.Thread(target=self._read_stdin, daemon=True)
        self._thread.start()

    def _read_stdin(self) -> None:
        """在独立线程里逐行读 stdin；EOF 时投 None 通知上层退出。"""
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:
                line = ""
            if not line:
                # 输入结束（EOF）或非交互环境，通知上层退出
                self._put(None)
                return
            self._put(line.rstrip("\r\n"))

    def _put(self, line: str | None) -> None:
        """从读线程把一行投回事件循环的队列；跨线程必须走 call_soon_threadsafe。"""
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._queue.put_nowait, line)

    async def next_line(self, timeout: float | None = None) -> str | None:
        """等下一行；超时返回 None 而不抛异常，调用方不用包 try。"""
        try:
            return await asyncio.wait_for(self._queue.get(), timeout)
        except asyncio.TimeoutError:
            return None


class WakeSource(Protocol):
    """唤醒源统一接口：唤醒词检测和实体按键都实现它。"""

    async def wait_for_wake(self) -> bool:
        """等一次唤醒；返回 False 表示输入结束，上层应退出。"""
        ...


class WakeWordDetector:
    """唤醒词检测（软件阶段为终端模拟，硬件阶段替换 _detect 的实现）。"""

    def __init__(self, word: str, lines: LineInput, ui: ConsoleUi) -> None:
        """保存唤醒词、输入源与终端界面；pending_query 承接唤醒词后的残余提问。"""
        self._word = word
        self._lines = lines
        self._ui = ui
        # 唤醒词后面的残余部分，例如"小八，今天谁来了"里的"今天谁来了"
        self.pending_query: str = ""
        # 没有屏幕时提示只出现一次，避免每输入一行都刷屏
        self._warned = False

    async def wait_for_wake(self) -> bool:
        """阻塞直到命中唤醒词；返回 False 表示输入结束，应退出。"""
        self.pending_query = ""
        while True:
            line = await self._lines.next_line()
            if line is None:
                return False
            if self._word in line:
                # 真实设备上唤醒词之后的音频会直接进 ASR，
                # 这里把同一行的剩余部分当作第一句提问，避免多问一次
                self.pending_query = line.split(self._word, 1)[1].strip(
                    " ，,。.：:！!？?"
                )
                return True
            if line.strip() and not self._warned:
                self._warned = True
                self._ui.hint(
                    f"未检测到唤醒词「{self._word}」，"
                    f"请先说「{self._word}」再提问题"
                )
