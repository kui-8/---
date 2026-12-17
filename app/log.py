"""日志配置：诊断信息走 logging，屏幕/TTS 这类「UI 输出」仍走 print。

约定：
- print 只用于用户可见的界面（模拟屏幕、播报、交互提示）
- logging 用于排障，带时间戳、级别、模块名，方便落盘检索

真实设备上把 basicConfig 换成写文件 + 轮转即可，各模块的 logger 调用无需改动。
"""

from __future__ import annotations

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """配置根 logger 的级别与格式；已有 handler 时保持原样，重复调用无副作用。"""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
