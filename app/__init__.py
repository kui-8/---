"""Eight —— 智能门铃软件骨架。

分两个进程运行，模拟两台设备：
- ``app.outdoor``  外机：PIR 感知 + 人形检测 + 上报
- ``app.indoor``   内机：事件接收 + 提醒策略 + 屏幕/TTS + 环境与天气

部署到真实硬件时，只需替换感知层与通知层的实现，其余逻辑不变。
"""

import sys

# Windows 控制台默认 GBK，统一改为 UTF-8，避免中文输出异常。
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
