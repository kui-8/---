"""访客照片落盘与清理。

外机把摄像头图片以 base64 放进事件 payload，内机解码后按日期归档：

    data/snapshots/2026-11-20/<event_id>.png

三条边界：
1. 文件名只用 event_id 的「安全字符」，扩展名走白名单 —— 防止路径穿越
2. 单张有大小上限，解码前先看 base64 长度，避免异常包打爆内存/磁盘
3. 只保留最近 N 天，读取文件 mtime 判断，定时清理并删掉空目录

照片是隐私数据，默认不出内机、不上传云端；保留期到了就删。
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from app.models import Event

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png", "webp")
_SAFE_NAME = re.compile(r"[^0-9A-Za-z_-]+")


class SnapshotStore:
    """访客照片存储：按日期归档、限制单张大小、到期清理。"""

    def __init__(
        self, root: str | Path, retention_days: int = 7, max_bytes: int = 5_000_000
    ) -> None:
        """记录照片根目录、保留天数与单张大小上限。"""
        self.root = Path(root)
        self.retention_days = retention_days
        self.max_bytes = max_bytes

    # ---------------- 对外入口 ----------------

    def save_event(self, event: Event) -> Path | None:
        """把事件里的 ``snapshot_b64`` 落盘。

        保存成功后把 payload 里的 base64 换成 ``snapshot_path``：
        数据库只留路径，避免每次查历史都把几 MB 图片读出来。
        """
        encoded = event.payload.get("snapshot_b64")
        if not encoded:
            return None

        ext = str(event.payload.get("snapshot_ext") or "jpg").lower().lstrip(".")
        if ext not in ALLOWED_EXTENSIONS:
            logger.warning("[照片] 不支持的扩展名 %s，按 jpg 保存", ext)
            ext = "jpg"

        # base64 膨胀约 4/3，先按编码后的长度粗筛一次，避免无谓的大内存分配
        if len(str(encoded)) > self.max_bytes * 2:
            logger.warning("[照片] 事件 %s 的图片超过大小上限，已丢弃", event.id)
            event.payload.pop("snapshot_b64", None)
            return None

        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            logger.warning("[照片] 事件 %s 的图片不是合法 base64，已丢弃", event.id)
            event.payload.pop("snapshot_b64", None)
            return None

        if len(data) > self.max_bytes:
            logger.warning("[照片] 事件 %s 的图片超过大小上限，已丢弃", event.id)
            event.payload.pop("snapshot_b64", None)
            return None

        path = self.save(event.id, data, ext=ext, ts=event.ts)
        if path is None:
            event.payload.pop("snapshot_b64", None)
            return None

        event.payload.pop("snapshot_b64", None)
        event.payload["snapshot_path"] = str(path)
        event.payload["snapshot_bytes"] = len(data)
        return path

    def save(
        self,
        event_id: str,
        data: bytes,
        ext: str = "jpg",
        ts: float | None = None,
    ) -> Path | None:
        """按「日期/事件 ID」写入，返回落盘路径；磁盘异常时返回 None。"""
        day = datetime.fromtimestamp(ts if ts is not None else time.time()).strftime("%Y-%m-%d")
        target = self.root / day / f"{_safe_name(event_id)}.{ext}"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        except OSError as exc:
            logger.warning("[照片] 保存失败（%s）：%s", target, exc)
            return None
        logger.info("[照片] 已保存 %s（%d 字节）", target, len(data))
        return target

    def cleanup(self, now: float | None = None) -> int:
        """删除超过保留期的照片，返回删除数量。"""
        if not self.root.exists():
            return 0
        if self.retention_days <= 0:
            logger.warning("[照片] 保留天数 <= 0，跳过清理")
            return 0

        cutoff = (now if now is not None else time.time()) - self.retention_days * 86400
        removed = 0
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed += 1
            except OSError as exc:
                logger.warning("[照片] 清理失败（%s）：%s", path, exc)

        # 顺手清掉空日期目录，避免根目录下堆一堆空文件夹
        for folder in sorted(self.root.iterdir(), reverse=True):
            if folder.is_dir():
                try:
                    folder.rmdir()
                except OSError:
                    pass
        if removed:
            logger.info("[照片] 清理了 %d 张过期照片", removed)
        return removed


def _safe_name(raw: str) -> str:
    """事件 ID 来自网络，必须消毒后才能拼进路径。"""
    cleaned = _SAFE_NAME.sub("", str(raw))[:40]
    return cleaned or uuid.uuid4().hex[:12]


def file_age_days(path: Path, now: float | None = None) -> float:
    """测试和排查用：文件已经存在多少天。"""
    return ((now if now is not None else time.time()) - os.path.getmtime(path)) / 86400
