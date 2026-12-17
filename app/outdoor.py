"""外机模拟器：PIR 触发 → 人形检测 → 停留过滤 → 上报内机。

真实设备上把 simulate_visitor() 换成"PIR 中断 + 摄像头抓帧 + 端侧人形检测"，
上报逻辑与断网缓存可以直接复用。

运行：
    python -m app.outdoor              # 回车触发一次，交互式
    python -m app.outdoor --auto       # 定时随机触发
    python -m app.outdoor --doorbell   # 模拟按门铃
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import random
import struct
import sys
import time
import urllib.request
import zlib
from datetime import datetime
from pathlib import Path

from app.config import Settings, event_token
from app.log import configure_logging
from app.models import Event, EventType
from app.presence import PresenceMonitor

logger = logging.getLogger(__name__)

SNAPSHOT_WIDTH = 240
SNAPSHOT_HEIGHT = 180


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    """拼一个 PNG 数据块：长度 + 类型 + 数据 + CRC32。"""
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def demo_snapshot_png(ts: float, known: bool = False) -> bytes:
    """生成一张占位照片（纯标准库），让照片链路在没有摄像头时也能跑通。

    真实设备上换成摄像头抓帧 + 编码，上报字段不用变。
    """
    width, height = SNAPSHOT_WIDTH, SNAPSHOT_HEIGHT
    top = (28, 60, 46) if known else (32, 44, 68)
    bottom = (10, 14, 20)
    rows = []
    for y in range(height):
        ratio = y / max(1, height - 1)
        bg = tuple(int(top[i] * (1 - ratio) + bottom[i] * ratio) for i in range(3))
        row = bytearray([0])  # PNG 每行开头的 filter type
        for x in range(width):
            dx, dy = x - width // 2, y - 62
            if dx * dx + dy * dy <= 22 * 22:
                row += bytes((16, 16, 20))          # 头
            elif 84 <= x <= 156 and 96 <= y < height:
                row += bytes((16, 16, 20))          # 身体
            else:
                row += bytes(bg)
        rows.append(bytes(row))

    raw = zlib.compress(b"".join(rows), 9)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", raw)
        + _png_chunk(b"IEND", b"")
    )


def _open_camera(cv2, index: int):
    """打开指定序号的摄像头（Windows 走 DirectShow），打不开返回 None。"""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture.release()
        return None
    return capture


def _encode_jpeg(cv2, frame) -> bytes | None:
    """把一帧相机图像编码成 JPEG（质量 85），编码失败返回 None。"""
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return bytes(buffer) if ok else None


class FaceDetector:
    """优先 YuNet（对侧脸、光线更稳），模型缺失时退回 Haar 正脸。"""

    def __init__(self, cv2, yunet=None, cascade=None) -> None:
        """持有 OpenCV 模块与已加载的检测器，两者只传其一即可。"""
        self._cv2 = cv2
        self._yunet = yunet
        self._cascade = cascade

    @property
    def backend(self) -> str:
        """当前生效的检测器名字，供日志和 --face-check 输出。"""
        return "yunet" if self._yunet is not None else "haar"

    def detect(self, frame) -> bool:
        """判断整帧里有没有人脸：优先 YuNet，否则 Haar 加直方图均衡。"""
        if self._yunet is not None:
            height, width = frame.shape[:2]
            self._yunet.setInputSize((width, height))
            _, faces = self._yunet.detect(frame)
            return faces is not None and len(faces) > 0
        gray = self._cv2.equalizeHist(self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY))
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=5, minSize=(60, 60)
        )
        return len(faces) > 0


def _model_path(configured: str) -> Path:
    """把模型路径解析成绝对路径，相对路径按项目根目录算。"""
    path = Path(configured)
    return path if path.is_absolute() else Path(__file__).resolve().parent.parent / path


def _face_detector(cv2, model_path: str) -> FaceDetector | None:
    """加载 YuNet 模型；文件缺失或加载失败时退回 Haar 正脸检测器。"""
    path = _model_path(model_path)
    if path.is_file():
        try:
            yunet = cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.6, 0.3, 5000)
            return FaceDetector(cv2, yunet=yunet)
        except Exception as exc:
            logger.warning("[相机] YuNet 加载失败（%s），改用 Haar", exc)

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        return None
    return FaceDetector(cv2, cascade=cascade)


def face_check(settings: Settings) -> bool:
    """抓一帧检查能否检出人脸，用来调整摄像头角度。"""
    try:
        import cv2
    except ImportError:
        print("[外机] 未安装 opencv-python-headless")
        return False

    capture = _open_camera(cv2, settings.camera_index)
    if capture is None:
        print(f"[外机] 打不开摄像头 {settings.camera_index}")
        return False
    detector = _face_detector(cv2, settings.face_model_path)
    try:
        if detector is None:
            print("[外机] 人脸检测模型加载失败")
            return False
        found = False
        for _ in range(12):
            ok, frame = capture.read()
            if ok and frame is not None and detector.detect(frame):
                found = True
                break
            time.sleep(0.15)
        print(f"[外机] 检测器 {detector.backend}：", end="")
        print("检测到人脸" if found else "未检测到人脸，请正对镜头或调整角度")
        return found
    finally:
        capture.release()


def camera_snapshot_jpeg(index: int = 0, timeout_s: float = 3.0) -> bytes | None:
    """用本机摄像头抓一帧，返回 JPEG 字节；不可用时返回 None。

    OpenCV 是可选依赖：没装、没摄像头、被其他程序占用都只是退回占位图，
    不会让外机起不来。
    """
    try:
        import cv2
    except ImportError:
        logger.warning("[相机] 未安装 opencv-python-headless，退回占位图")
        return None

    capture = _open_camera(cv2, index)
    if capture is None:
        logger.warning("[相机] 打不开设备 %s，退回占位图", index)
        return None
    try:
        frame = None
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            ok, candidate = capture.read()
            if ok and candidate is not None:
                frame = candidate
                break
            time.sleep(0.1)
        if frame is None:
            logger.warning("[相机] 设备 %s 没有返回画面，退回占位图", index)
            return None

        # 刚打开的几帧可能过暗，连读三帧取最后一帧
        for _ in range(3):
            ok, candidate = capture.read()
            if ok and candidate is not None:
                frame = candidate
        return _encode_jpeg(cv2, frame)
    except Exception as exc:  # 驱动异常、权限被拒等
        logger.warning("[相机] 抓拍失败：%s", exc)
        return None
    finally:
        capture.release()


def watch_camera(settings: Settings, known: bool = False) -> None:
    """持续监控本机摄像头：人脸停留超过门槛就实时抓拍。

    没有门磁硬件，暂不判断“主人是否开门”；只按人脸在画面里的
    连续停留时长做判定，离开超过 ``watch_face_grace_s`` 视为人走。
    """
    try:
        import cv2
    except ImportError:
        print("[外机] 未安装 opencv-python-headless，无法使用 --watch")
        return

    capture = _open_camera(cv2, settings.camera_index)
    if capture is None:
        print(f"[外机] 打不开摄像头 {settings.camera_index}")
        return
    detector = _face_detector(cv2, settings.face_model_path)
    if detector is None:
        capture.release()
        print("[外机] 人脸检测模型加载失败")
        return

    monitor = PresenceMonitor(
        capture_after_s=settings.capture_after_s,
        min_presence_s=0.0,
        cooldown_s=settings.pir_cooldown_s,
    )
    grace = settings.watch_face_grace_s
    last_face_at: float | None = None
    last_detect = 0.0
    last_hint = 0.0
    last_idle_hint = 0.0
    face_present = False
    failures = 0
    captured_event_id: str | None = None

    print(
        f"[外机] 检测器 {detector.backend}；摄像头监控中："
        f"人脸停留超过 {settings.capture_after_s:.1f}s 立即抓拍"
        "（无门磁信号，暂不判断主人开门）；Ctrl+C 退出"
    )
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 50:
                    print("[外机] 摄像头连续读帧失败，退出监控")
                    return
                time.sleep(0.1)
                continue
            failures = 0
            now = time.time()

            # 人脸检测降频到 5Hz，读帧仍保持实时，避免占满 CPU
            if now - last_detect >= 0.2:
                last_detect = now
                face_present = detector.detect(frame)
                if face_present:
                    last_face_at = now

            if face_present:
                if not monitor.active:
                    if monitor.pir(now):
                        print("[外机] 检测到有人，开始停留计时")
                elif monitor.tick(now):
                    started = monitor.started_at or now
                    jpeg = _encode_jpeg(cv2, frame)
                    if jpeg is None:
                        logger.warning("[相机] 实时抓拍编码失败")
                    else:
                        elapsed = now - started
                        captured_at = time.time()
                        payload = {
                            "visit_started_at": datetime.fromtimestamp(
                                started
                            ).isoformat(timespec="seconds"),
                            "capture_time": datetime.fromtimestamp(captured_at).isoformat(
                                timespec="seconds"
                            ),
                            "dwell_s": round(elapsed, 1),
                            "door_opened": False,
                            "trigger": "face_dwell_timeout",
                            "snapshot_ext": "jpg",
                            "snapshot_b64": base64.b64encode(jpeg).decode("ascii"),
                            "snapshot_source": "camera",
                        }
                        event = Event(
                            EventType.VISITOR_KNOWN if known else EventType.VISITOR_STRANGER,
                            ts=captured_at,
                            payload=payload,
                        )
                        print(
                            f"[外机] 人脸停留 {elapsed:.1f}s，实时抓拍："
                            f"{payload['capture_time']}"
                        )
                        print(f"[外机] 生成事件 {event.id}（{event.type.value}）")
                        captured_event_id = event.id if _send(settings, event) else None
                else:
                    started = monitor.started_at or now
                    if now - last_hint >= 2.0:
                        print(f"[外机] 已停留 {now - started:.1f}s")
                        last_hint = now
            elif monitor.active and last_face_at is not None and now - last_face_at >= grace:
                report = monitor.leave(last_face_at)
                if report.captured and captured_event_id:
                    _close_visit(
                        settings,
                        captured_event_id,
                        report.dwell_s,
                        last_face_at,
                        report.door_opened,
                        report.reason,
                    )
                    print(
                        f"[外机] 人离开，本次停留 {report.dwell_s:.1f}s"
                        "（已抓拍，记录已更新）"
                    )
                elif report.captured:
                    print(f"[外机] 人离开，本次停留 {report.dwell_s:.1f}s（已抓拍）")
                else:
                    print(
                        f"[外机] 人离开，停留 {report.dwell_s:.1f}s，"
                        "未到门槛，不抓拍"
                    )
                last_face_at = None
                last_hint = 0.0
                captured_event_id = None

            if not face_present and not monitor.active and now - last_idle_hint >= 5.0:
                print("[外机] 等待人脸进入画面…")
                last_idle_hint = now

            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n[外机] 监控已停止")
    finally:
        capture.release()


def _snapshot_payload(ts: float, known: bool, settings: Settings) -> dict:
    """优先用真实摄像头；不可用时退到纯标准库生成的占位图。"""
    if settings.camera_enabled:
        jpeg = camera_snapshot_jpeg(settings.camera_index)
        if jpeg:
            print(f"[外机] 摄像头抓拍成功（{len(jpeg) // 1024} KB）")
            return {
                "snapshot_ext": "jpg",
                "snapshot_b64": base64.b64encode(jpeg).decode("ascii"),
                "snapshot_source": "camera",
            }

    png = demo_snapshot_png(ts, known)
    return {
        "snapshot_ext": "png",
        "snapshot_b64": base64.b64encode(png).decode("ascii"),
        "snapshot_source": "demo",
    }


def _post(settings: Settings, event: Event) -> bool:
    """把一条事件 POST 给内机；返回是否收到 2xx，异常只记日志不抛出。"""
    body = json.dumps(event.to_dict(), ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    token = event_token(settings)
    if token:
        headers["X-Eight-Token"] = token
    request = urllib.request.Request(
        settings.indoor_url,
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            return 200 <= response.status < 300
    except Exception as exc:
        logger.warning("[外机] 上报失败：%s", exc)
        return False


def _spool(settings: Settings, event: Event) -> None:
    """把上报失败的事件追加进断网缓存文件，每行一条 JSON。"""
    with open(settings.outdoor_spool_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
    logger.info("[外机] 已写入断网缓存 %s", settings.outdoor_spool_path)


def _flush_spool(settings: Settings) -> None:
    """上报成功后把缓存的事件重新补传。"""
    try:
        with open(settings.outdoor_spool_path, "r", encoding="utf-8") as handle:
            pending = [json.loads(line) for line in handle if line.strip()]
    except FileNotFoundError:
        return

    remaining: list[dict] = []
    for index, item in enumerate(pending):
        if not _post(settings, Event.from_dict(item)):
            remaining = pending[index:]
            break

    _write_spool(settings, remaining)
    if remaining:
        logger.warning("[外机] 仍有 %d 条事件待补传", len(remaining))


def _write_spool(settings: Settings, items: list[dict]) -> None:
    """原子写回缓存：先写临时文件再 replace，中途崩溃也不会丢数据。"""
    if not items:
        # 全部补传成功，清空缓存
        try:
            os.remove(settings.outdoor_spool_path)
        except FileNotFoundError:
            pass
        return

    tmp = settings.outdoor_spool_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(tmp, settings.outdoor_spool_path)


def _send(settings: Settings, event: Event) -> bool:
    """上报事件；失败时落盘缓存。返回是否真的送达内机。"""
    _flush_spool(settings)
    if _post(settings, event):
        return True
    _spool(settings, event)
    return False


def _indoor_base(settings: Settings) -> str:
    """取内机基地址：去掉上报地址末尾的 /events，用来拼其它接口。"""
    url = settings.indoor_url.rstrip("/")
    return url[: -len("/events")] if url.endswith("/events") else url


def _close_visit(
    settings: Settings,
    event_id: str,
    dwell_s: float,
    ended_at: float,
    door_opened: bool = False,
    reason: str = "left",
) -> None:
    """人离开后把真实停留时长补写回内机事件记录。"""
    body = json.dumps(
        {
            "event_id": event_id,
            "dwell_s": round(dwell_s, 1),
            "left_at": datetime.fromtimestamp(ended_at).isoformat(timespec="seconds"),
            "door_opened": door_opened,
            "reason": reason,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    token = event_token(settings)
    if token:
        headers["X-Eight-Token"] = token
    request = urllib.request.Request(
        f"{_indoor_base(settings)}/visits/close",
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            response.read()
    except Exception as exc:
        logger.warning("[外机] 停留记录回写失败：%s", exc)


def simulate_visitor(
    settings: Settings,
    known: bool = False,
    force_door_opened: bool = False,
    dwell_override: float | None = None,
) -> None:
    """模拟一次完整的门前停留，验证抓拍算法。

    真实硬件把这里的 sleep 换成 PIR/门磁中断即可：
    PIR 中断 → pir()，门磁状态变化 → door_opened()，主循环 → tick()。
    """
    print("[外机] PIR 触发")
    if random.random() > 0.92:
        print("[外机] 人形检测未通过，判定为误触发，忽略")
        return

    dwell = (
        dwell_override
        if dwell_override is not None
        else random.uniform(0.5, settings.sim_max_dwell_s)
    )
    door_after: float | None = None
    if force_door_opened or random.random() < settings.sim_door_open_prob:
        door_after = random.uniform(0.5, max(0.6, settings.capture_after_s - 0.5))
        if door_after >= dwell:
            door_after = None  # 人都走了才开门，按"没人开门"处理

    monitor = PresenceMonitor(
        capture_after_s=settings.capture_after_s,
        min_presence_s=settings.min_presence_s,
        cooldown_s=settings.pir_cooldown_s,
    )
    started = time.time()
    monitor.pir(started)
    print(
        f"[外机] 停留计时开始（预计 {dwell:.1f}s，"
        f"抓拍门槛 {settings.capture_after_s:.1f}s）"
    )

    while True:
        now = time.time()
        elapsed = now - started

        if door_after is not None and elapsed >= door_after:
            monitor.door_opened(now)
            report = monitor.leave(now)
            print(
                f"[外机] 主人已开门（第 {report.door_opened_after_s:.1f}s），"
                f"不抓拍；本次停留 {report.dwell_s:.1f}s"
            )
            return

        if monitor.tick(now):
            captured_at = time.time()
            payload = {
                "visit_started_at": datetime.fromtimestamp(started).isoformat(
                    timespec="seconds"
                ),
                "capture_time": datetime.fromtimestamp(captured_at).isoformat(
                    timespec="seconds"
                ),
                "dwell_s": round(elapsed, 1),
                "door_opened": False,
                "trigger": "dwell_timeout",
                **_snapshot_payload(captured_at, known, settings),
            }
            event = Event(
                EventType.VISITOR_KNOWN if known else EventType.VISITOR_STRANGER,
                ts=captured_at,
                payload=payload,
            )
            print(
                f"[外机] 停留 {payload['dwell_s']}s 仍无人开门，抓拍："
                f"{payload['capture_time']}"
            )
            print(f"[外机] 生成事件 {event.id}（{event.type.value}）")
            _send(settings, event)
            return

        if elapsed >= dwell:
            break
        time.sleep(min(0.1, max(0.01, dwell - elapsed)))

    report = monitor.leave(time.time())
    if report.reason == "passed_by":
        print(f"[外机] 停留 {report.dwell_s:.1f}s，判定为路过，忽略")
    elif report.reason == "left_early":
        print(f"[外机] 停留 {report.dwell_s:.1f}s 后离开，未到抓拍门槛，不抓拍")
    else:
        logger.info(
            "[外机] 本次停留 %.1fs，未抓拍（%s）", report.dwell_s, report.reason
        )


def simulate_doorbell(settings: Settings) -> None:
    """模拟按键门铃：拍照后生成门铃事件上报；真机换成长按中断触发。"""
    ts = time.time()
    event = Event(
        EventType.DOORBELL_PRESS,
        ts=ts,
        payload=_snapshot_payload(ts, False, settings),
    )
    print(f"[外机] 门铃按下，生成事件 {event.id}")
    _send(settings, event)


def main() -> None:
    """命令行入口：按参数选择面检、持续监控、门铃、单次或交互式模拟。"""
    configure_logging()
    parser = argparse.ArgumentParser(description="Eight 外机：感知与上报")
    parser.add_argument("--auto", action="store_true", help="定时随机触发")
    parser.add_argument("--doorbell", action="store_true", help="模拟按门铃")
    parser.add_argument("--once", action="store_true", help="触发一次访客后退出")
    parser.add_argument("--known", action="store_true", help="模拟已识别的家人")
    parser.add_argument(
        "--watch",
        action="store_true",
        help="持续监控电脑相机：人脸停留超过门槛立即抓拍（Ctrl+C 退出）",
    )
    parser.add_argument(
        "--face-check",
        action="store_true",
        help="抓一帧检查能否检测到人脸（调整摄像头角度用）",
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="用本机摄像头抓一张真实照片（失败自动退回占位图）",
    )
    parser.add_argument("--camera-index", type=int, default=None, help="摄像头序号，默认 0")
    parser.add_argument(
        "--door-opened",
        action="store_true",
        help="模拟主人已开门：本次不抓拍（验证开门分支）",
    )
    parser.add_argument(
        "--dwell", type=float, default=None, help="指定停留秒数（测试用，默认随机）"
    )
    parser.add_argument("--interval", type=float, default=15.0, help="auto 模式触发间隔（秒）")
    args = parser.parse_args()

    overrides: dict = {}
    if args.camera or args.watch or args.face_check:
        overrides["camera_enabled"] = True
    if args.camera_index is not None:
        overrides["camera_index"] = args.camera_index
    settings = Settings.from_env(**overrides)
    if settings.camera_enabled:
        print(f"[外机] 照片来源：本机摄像头 {settings.camera_index}")
    print(
        f"[外机] 上报地址 {settings.indoor_url}；"
        f"抓拍门槛 {settings.capture_after_s:.1f}s"
    )

    try:
        if args.face_check:
            face_check(settings)
            return

        if args.watch:
            watch_camera(settings, known=args.known)
            return

        if args.doorbell:
            simulate_doorbell(settings)
            return

        if args.once:
            simulate_visitor(
                settings,
                known=args.known,
                force_door_opened=args.door_opened,
                dwell_override=args.dwell,
            )
            return

        if args.auto:
            print(f"[外机] 自动模式，每 {args.interval}s 触发一次，Ctrl+C 退出")
            while True:
                simulate_visitor(
                    settings,
                    known=args.known,
                    force_door_opened=args.door_opened,
                    dwell_override=args.dwell,
                )
                time.sleep(max(args.interval, settings.pir_cooldown_s))

        print("[外机] 交互模式：回车触发一次 PIR，输入 q 退出")
        while True:
            try:
                command = input("> ").strip().lower()
            except EOFError:
                break
            if command == "q":
                break
            simulate_visitor(
                settings,
                known=args.known,
                force_door_opened=args.door_opened,
                dwell_override=args.dwell,
            )
    except KeyboardInterrupt:
        print("\n[外机] 已停止")


if __name__ == "__main__":
    main()
