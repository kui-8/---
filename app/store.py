"""事件存储：P1 用 SQLite，云端接入后换远程库即可，接口不变。"""

from __future__ import annotations

import json
import sqlite3
import threading

from app.models import Event, EventType


class EventStore:
    """SQLite 事件库。

    连接以 ``check_same_thread=False`` 打开，同时用一把锁串行化所有访问。
    目前读写恰好都发生在事件循环线程，但 HTTP 处理线程未来可能直接写库；
    加锁后即使跨线程使用，也不会让 SQLite 连接被并发访问而损坏。
    """

    def __init__(self, path: str) -> None:
        """打开（必要时创建）库文件并建表；连接跨线程复用，靠锁串行化。"""
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                ts REAL NOT NULL,
                payload TEXT NOT NULL,
                channel TEXT,
                notified_ts REAL
            )
            """
        )
        self._conn.commit()

    def add(self, event: Event) -> None:
        """写入一条事件；同 ID 覆盖，补传重放时不会产生重复记录。"""
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO events (id, type, ts, payload) VALUES (?, ?, ?, ?)",
                (
                    event.id,
                    event.type.value,
                    event.ts,
                    json.dumps(event.payload, ensure_ascii=False),
                ),
            )
            self._conn.commit()

    def mark_notified(self, event_ids: list[str], channel: str, ts: float) -> None:
        """标记这些事件已按某渠道播报过，页面据此区分“已提醒”。"""
        if not event_ids:
            return
        with self._lock:
            self._conn.executemany(
                "UPDATE events SET channel = ?, notified_ts = ? WHERE id = ?",
                [(channel, ts, event_id) for event_id in event_ids],
            )
            self._conn.commit()

    def update_payload(self, event_id: str, extra: dict) -> bool:
        """合并更新事件 payload（例如人离开后补写真实停留时长）。

        只更新已存在的事件；事件不存在返回 False。
        """
        if not extra:
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM events WHERE id = ?", (event_id,)
            ).fetchone()
            if row is None:
                return False
            payload = json.loads(row[0] or "{}")
            payload.update(extra)
            self._conn.execute(
                "UPDATE events SET payload = ? WHERE id = ?",
                (json.dumps(payload, ensure_ascii=False), event_id),
            )
            self._conn.commit()
        return True

    def get(self, event_id: str) -> Event | None:
        """按 ID 取单条事件，供网页读照片路径等场景使用。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, type, ts, payload FROM events WHERE id = ?", (event_id,)
            ).fetchone()
        return self._to_event(row) if row is not None else None

    def cleanup(self, before_ts: float) -> int:
        """删除早于 ``before_ts`` 的事件，返回删除条数。"""
        with self._lock:
            cursor = self._conn.execute("DELETE FROM events WHERE ts < ?", (before_ts,))
            self._conn.commit()
            return int(cursor.rowcount or 0)

    def count(self) -> int:
        """库里的事件总数，网页状态接口用。"""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM events").fetchone()
        return int(row[0]) if row else 0

    def count_since(self, ts: float, types: list[str]) -> int:
        """统计某时间点之后指定类型的事件数，供"今天谁来过"这类查询使用。"""
        if not types:
            return 0
        placeholders = ",".join("?" for _ in types)
        with self._lock:
            row = self._conn.execute(
                f"SELECT COUNT(*) FROM events WHERE ts >= ? AND type IN ({placeholders})",
                (ts, *types),
            ).fetchone()
        return int(row[0]) if row else 0

    def summary_since(self, ts: float, types: list[str]) -> dict[str, dict]:
        """按类型汇总某时间点之后的事件：数量 + 最近一次时间。"""
        if not types:
            return {}
        placeholders = ",".join("?" for _ in types)
        with self._lock:
            rows = self._conn.execute(
                "SELECT type, COUNT(*), MAX(ts) FROM events "
                f"WHERE ts >= ? AND type IN ({placeholders}) GROUP BY type",
                (ts, *types),
            ).fetchall()
        return {
            str(row[0]): {"count": int(row[1]), "last_ts": float(row[2])}
            for row in rows
        }

    def recent_since(self, ts: float, types: list[str], limit: int = 3) -> list[Event]:
        """最近的事件明细（按时间倒序），用于"几点来的"这类追问。"""
        if not types or limit <= 0:
            return []
        placeholders = ",".join("?" for _ in types)
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, type, ts, payload FROM events "
                f"WHERE ts >= ? AND type IN ({placeholders}) ORDER BY ts DESC LIMIT ?",
                (ts, *types, limit),
            ).fetchall()
        return [self._to_event(row) for row in rows]

    def recent(self, limit: int = 20) -> list[Event]:
        """全类型最近事件，供 ``--history`` 查看。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, type, ts, payload FROM events ORDER BY ts DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [self._to_event(row) for row in rows]

    @staticmethod
    def _to_event(row: tuple) -> Event:
        """把一行查询结果还原成 Event，payload 列存的是 JSON 文本。"""
        return Event(
            type=EventType(row[1]),
            ts=float(row[2]),
            payload=json.loads(row[3] or "{}"),
            id=str(row[0]),
        )

    def close(self) -> None:
        """关闭数据库连接，进程退出前调用。"""
        with self._lock:
            self._conn.close()
