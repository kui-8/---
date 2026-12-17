"""内机：事件接收 + 提醒策略 + 屏幕/TTS + 环境与天气。

运行：python -m app.indoor [--tts sapi]
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from app.asr import build_transcriber
from app.assistant import Assistant
from app.audio import SpeechLineSource
from app.config import Settings, event_token
from app.llm import build_online_provider, build_provider
from app.log import configure_logging
from app.models import Channel, Decision, Event
from app.notifier import ConsoleSpeaker, ConsoleUi, SapiSpeaker, Speaker
from app.policy import ReminderPolicy
from app.router import Router
from app.sensors import SimulatedSensor, build_sensor_alert
from app.snapshots import SnapshotStore
from app.store import EventStore
from app.tools import ToolContext, ToolRegistry
from app.wake import LineInput, LineSource, WakeWordDetector
from app.weather import WeatherService, care_text
from app.web import RecordingUi, WebState, dumps, guess_content_type


class EventInbox:
    """把 HTTP 线程收到的事件安全地丢进 asyncio 事件循环。"""

    def __init__(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue) -> None:
        """记住事件循环与队列，供 HTTP 线程跨线程投递事件。"""
        self._loop = loop
        self._queue = queue

    def put(self, event: Event) -> None:
        """从 HTTP 线程安全地把事件放进 asyncio 队列。"""
        self._loop.call_soon_threadsafe(self._queue.put_nowait, event)


def _authorized(token: str, supplied: str | None) -> bool:
    """Token 为空时表示本机试用模式；设置了就必须完全一致。"""
    if not token:
        return True
    return hmac.compare_digest((supplied or "").strip(), token)


class _EventHandler(BaseHTTPRequestHandler):
    """HTTP 处理器：外机上报走 /events，网页测试台走 /api/*。"""

    def __init__(
        self,
        inbox: EventInbox,
        store: EventStore,
        token: str,
        web: WebState | None = None,
        *args,
        **kwargs,
    ) -> None:
        """先存依赖再调父类，因为父类构造时就会开始处理请求。"""
        self._inbox = inbox
        self._store = store
        self._token = token
        self._web = web
        super().__init__(*args, **kwargs)

    def _reply(self, status: int, payload: dict) -> None:
        """回一个 JSON 响应。"""
        self._reply_bytes(status, dumps(payload), "application/json; charset=utf-8")

    def _reply_bytes(self, status: int, body: bytes, content_type: str) -> None:
        """回原始字节并禁用缓存，保证测试面板看到实时状态。"""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # 测试面板要看到实时状态，一律不缓存
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """只读请求：页面、状态接口、访客照片。"""
        web = self._web
        if web is None:
            self.send_error(404)
            return
        parsed = urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            if path == "/":
                self._reply_bytes(
                    200, web.page().encode("utf-8"), "text/html; charset=utf-8"
                )
            elif path == "/api/state":
                # limit 允许页面自己调，但限制上限，防止一次拉出整库
                raw = parse_qs(parsed.query).get("limit", ["20"])[0]
                self._reply(200, web.state_json(max(1, min(int(raw), 100))))
            elif path.startswith("/media/"):
                target = web.media_path(path[len("/media/"):])
                if target is None:
                    self.send_error(404)
                    return
                self._reply_bytes(200, target.read_bytes(), guess_content_type(target))
            else:
                self.send_error(404)
        except ValueError:
            self.send_error(400, "invalid query")

    def _handle_api(self, path: str) -> None:
        """网页测试接口：问答、模拟访客、朗读。

        这些接口是给本机页面用的，不校验事件 Token；跨机暴露需自行加鉴权。
        """
        web = self._web
        if web is None:
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            self.send_error(400, "invalid json")
            return

        if path == "/api/ask":
            result = web.ask(str(data.get("text") or ""))
        elif path == "/api/say":
            result = web.say(str(data.get("text") or ""))
        else:
            try:
                dwell = float(data.get("dwell_s") or 0)
            except (TypeError, ValueError):
                self.send_error(400, "invalid dwell_s")
                return
            result = web.simulate(
                bool(data.get("known")), dwell, bool(data.get("photo", True))
            )
        self._reply(200, result)

    def do_POST(self) -> None:
        """写请求：网页测试接口免 Token，事件接口校验 Token 后入队。"""
        path = urlsplit(self.path).path.rstrip("/")
        if path in ("/api/ask", "/api/say", "/api/simulate"):
            self._handle_api(path)
            return
        if path not in ("/events", "/visits/close"):
            self.send_error(404)
            return
        if not _authorized(self._token, self.headers.get("X-Eight-Token")):
            self.send_error(401, "invalid token")
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            self.send_error(400, "invalid json")
            return

        if path == "/visits/close":
            event_id = str(data.get("event_id") or "")
            extra = {
                key: data[key]
                for key in ("dwell_s", "left_at", "door_opened", "reason")
                if key in data
            }
            ok = bool(event_id) and self._store.update_payload(event_id, extra)
            self._reply(200 if ok else 404, {"ok": ok})
            return

        try:
            event = Event.from_dict(data)
        except Exception:
            self.send_error(400, "invalid event payload")
            return

        self._inbox.put(event)
        self._reply(200, {"ok": True})

    def log_message(self, fmt: str, *args) -> None:
        """默认实现会打印访问日志，这里关掉以免刷屏。"""
        # 关掉默认访问日志，避免刷屏
        return


def start_http_server(
    settings: Settings,
    inbox: EventInbox,
    store: EventStore,
    web: WebState | None = None,
) -> ThreadingHTTPServer:
    """同时承载事件接收（外机上报）和网页测试台。"""
    token = event_token(settings)
    httpd = ThreadingHTTPServer(
        (settings.http_host, settings.http_port),
        lambda *args, **kwargs: _EventHandler(inbox, store, token, web, *args, **kwargs),
    )
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


async def _handle_event(
    event: Event,
    store: EventStore,
    policy: ReminderPolicy,
    ui: ConsoleUi,
    speaker: Speaker,
    snapshots: SnapshotStore,
) -> None:
    """单个事件的流程：存照片 → 入库 → 按策略播报并标记已通知。"""
    # 先落盘再入库：数据库里只保存路径，历史查询不用把图片读出来
    path = snapshots.save_event(event)
    if path is not None:
        ui.hint(f"照片已保存：{path}")
    store.add(event)
    now = time.time()
    for decision in policy.on_event(event, now):
        await ui.deliver(decision, speaker)
        store.mark_notified(decision.event_ids, decision.channel.value, time.time())


async def _event_loop(
    queue: asyncio.Queue,
    store: EventStore,
    policy: ReminderPolicy,
    ui: ConsoleUi,
    speaker: Speaker,
    snapshots: SnapshotStore,
) -> None:
    """从队列里逐个取事件处理，永不退出。"""
    while True:
        event = await queue.get()
        await _handle_event(event, store, policy, ui, speaker, snapshots)


async def _snapshot_loop(snapshots: SnapshotStore, interval_s: float) -> None:
    """定时清理过期照片；启动时已经清过一次。"""
    while True:
        await asyncio.sleep(max(60.0, interval_s))
        snapshots.cleanup()


async def _store_cleanup_loop(store: EventStore, retention_days: int, interval_s: float) -> None:
    """定时清理过期事件；保留天数 <= 0 时永久保留，不启动清理。"""
    if retention_days <= 0:
        return
    while True:
        await asyncio.sleep(max(600.0, interval_s))
        store.cleanup(time.time() - retention_days * 86400)


async def _sensor_loop(
    settings: Settings,
    store: EventStore,
    policy: ReminderPolicy,
    ui: ConsoleUi,
    speaker: Speaker,
    assistant: Assistant,
    snapshots: SnapshotStore,
    state: WebState | None = None,
) -> None:
    """定时读温湿度：更新助手读数，越界时转成环境事件走提醒。"""
    sensor = SimulatedSensor(
        temperature_c=settings.sensor_temp_c,
        humidity_pct=settings.sensor_humidity_pct,
        fixed=settings.sensor_fixed,
    )
    shown = False
    while True:
        reading = sensor.read()
        assistant.update_reading(reading)
        # 网页测试台要实时看到读数，终端仍然只显示一次
        if state is not None:
            state.reading = reading
        # 没有屏幕硬件时，终端只在启动时显示一次，避免定时刷屏
        if not shown:
            ui.show_environment(reading, datetime.now().strftime("%H:%M:%S"))
            shown = True
        alert = build_sensor_alert(reading, settings, time.time())
        if alert is not None:
            await _handle_event(alert, store, policy, ui, speaker, snapshots)
        await asyncio.sleep(settings.sensor_report_interval_s)


async def _weather_loop(
    settings: Settings, ui: ConsoleUi, speaker: Speaker, weather: WeatherService
) -> None:
    """每天 ``weather_speak_hour`` 点播一次出门关怀，同一天只播一次。"""
    spoken_day = None
    while True:
        now = datetime.now()
        if now.hour == settings.weather_speak_hour and spoken_day != now.date():
            spoken_day = now.date()
            forecast = await weather.today()
            decision = Decision(
                [],
                Channel.SPEECH,
                care_text(forecast),
                title="出门提醒",
                reason=f"每日定时关怀 · 数据源 {forecast.source}",
            )
            await ui.deliver(decision, speaker)
        await asyncio.sleep(60)


async def _warmup_task(router: Router, ui: ConsoleUi) -> None:
    """后台预热本机模型，并把结果明确告诉用户，避免误以为没预热。"""
    started = time.perf_counter()
    ok = await router.warmup()
    elapsed = time.perf_counter() - started
    if ok:
        ui.hint(f"本机模型预热完成（{elapsed:.1f}s）")
    else:
        ui.hint("本机模型预热失败，首次提问可能较慢或超时")


EXIT_PHRASES = ("不问了", "没事了", "不用了", "没有了", "再见", "退下", "先这样")
FAREWELL = "好，有需要再叫我。"


def _is_exit(text: str) -> bool:
    """用户是否说了结束对话的话术。"""
    return any(phrase in text for phrase in EXIT_PHRASES)


async def _start_interaction(
    settings: Settings,
    ui: ConsoleUi,
    speaker: Speaker,
    lines: LineInput,
    router: Router,
    history: list[dict],
    first_query: str | None = None,
) -> None:
    """唤醒后的统一入口，也是一次"连续对话"的开始。

    唤醒词和实体按键都汇到这里，所以只要接口一致，按键唤醒接入时
    不需要再写第二套交互逻辑。

    连续对话：第一次问完不再退回待唤醒，而是在 follow_up_window_s 内
    继续等追问（"那明天呢"不用再喊「小八」），静默或说"没事了"就结束。
    """
    # 用户开口时正在播的长句要立刻停下，否则会出现"小八"和自己的播报抢话
    await speaker.stop()
    await ui.deliver(Decision([], Channel.SPEECH, "我在，请说。", title="唤醒"), speaker)

    turns = 0
    pending = first_query
    while True:
        if pending:
            query = pending
            pending = None
        else:
            # 首问等得久一点（用户刚被唤醒，还在组织语言），追问等得短
            timeout = (
                settings.interaction_window_s
                if turns == 0
                else settings.follow_up_window_s
            )
            # 真实设备上这一步是 VAD 截取一句话再送 ASR；
            # 软件阶段直接用终端输入模拟 ASR 的识别结果。
            query = await lines.next_line(timeout=timeout)

        if query is None:
            if turns == 0:
                await ui.deliver(
                    Decision([], Channel.SPEECH, "没有听到问题，我先退下了。", title="唤醒"),
                    speaker,
                )
            else:
                # 追问窗口静默结束就不播报了：没必要在用户没说话时打扰他
                ui.hint("没有继续提问，已退出对话")
            return

        query = query.strip()
        if not query:
            ui.hint("对话结束")
            return
        if _is_exit(query):
            await ui.deliver(Decision([], Channel.SPEECH, FAREWELL, title="对话结束"), speaker)
            return

        result = await router.ask(query, history=history)

        # 维护一个小窗口，追问（"那明天呢"）才有上下文可依
        history.extend(
            [
                {"role": "user", "content": query},
                {"role": "assistant", "content": result.text},
            ]
        )
        keep = max(1, settings.history_turns) * 2
        del history[: max(0, len(history) - keep)]

        await ui.deliver(
            Decision(
                [],
                Channel.SPEECH,
                result.text,
                title=f"回答 · {result.source} · {result.latency_ms}ms",
            ),
            speaker,
        )

        turns += 1
        if turns >= max(1, settings.follow_up_max_turns):
            # 不限制连续次数，一次唤醒后会一直"竖着耳朵"，隐私上不合适
            await ui.deliver(Decision([], Channel.SPEECH, FAREWELL, title="对话结束"), speaker)
            return
        if turns == 1:
            ui.hint("可以直接继续提问，不用再喊「小八」")


async def _wake_loop(
    settings: Settings,
    ui: ConsoleUi,
    speaker: Speaker,
    wake: WakeWordDetector,
    lines: LineInput,
    router: Router,
    history: list[dict],
) -> None:
    """反复等唤醒，每次唤醒进入一轮交互；输入结束时退出。"""
    while True:
        if not await wake.wait_for_wake():
            ui.hint("输入已结束，语音交互停止")
            return
        await _start_interaction(
            settings,
            ui,
            speaker,
            lines,
            router,
            history,
            first_query=wake.pending_query or None,
        )


async def run(settings: Settings, tts_active: bool, open_web: bool = False) -> None:
    """内机主流程：装配各组件、起后台任务与 HTTP 服务，直到被中断。"""
    store = EventStore(settings.db_path)
    snapshots = SnapshotStore(
        settings.snapshot_dir,
        settings.snapshot_retention_days,
        settings.snapshot_max_bytes,
    )
    policy = ReminderPolicy(settings)
    weather = WeatherService(settings.weather_city, settings.weather_timeout_s)
    assistant = Assistant(store, settings, weather)
    speaker: Speaker = SapiSpeaker(tts_active) if tts_active else ConsoleSpeaker()

    provider = build_provider(settings)
    registry = ToolRegistry(
        ToolContext(
            store=store,
            weather=weather,
            settings=settings,
            reading_provider=lambda: assistant.reading,
        )
    )
    online = build_online_provider(settings)
    router = Router(assistant, provider, registry, settings, online=online)
    history: list[dict] = []

    queue: asyncio.Queue[Event] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    inbox = EventInbox(loop, queue)
    # 网页测试台与终端共用同一个 UI：终端照常打印，网页额外收到一份播报记录
    web_state = WebState(loop, router, store, snapshots, speaker, settings, inbox.put)
    ui = RecordingUi(web_state)

    ui.banner(settings, store.count())
    if provider is None:
        ui.hint(f"模型未接入（llm_provider={settings.llm_provider}），只启用本地问答")
    else:
        ui.hint(f"模型已接入：{settings.llm_provider} / {settings.llm_model}")
        if settings.llm_provider.strip().lower() == "ollama":
            ui.hint("本机模型首次加载较慢，正在后台预热（可能几十秒）")
    if online is None:
        if settings.llm_online_provider.strip().lower() not in ("", "none", "off"):
            ui.hint(
                f"联网模型未启用（缺少环境变量 {settings.llm_online_api_key_env}），"
                "开放问题继续用本地模型"
            )
    else:
        ui.hint(
            f"联网模型已接入：{settings.llm_online_provider} / {settings.llm_online_model}"
            "（开放问题优先走云端，断网自动退回本地）"
        )

    httpd = start_http_server(settings, inbox, store, web_state)
    # 页面始终提供；--web 只是顺手把浏览器打开
    web_host = "127.0.0.1" if settings.http_host in ("0.0.0.0", "") else settings.http_host
    web_url = f"http://{web_host}:{settings.http_port}/"
    ui.hint(f"网页测试台：{web_url}（文字提问 / 模拟访客 / 历史照片）")
    if open_web:
        webbrowser.open(web_url)

    if event_token(settings):
        ui.hint("事件接口已启用 Token 鉴权")
    else:
        ui.hint(
            f"事件接口未设 Token（本机试用模式）；跨机部署请设置 {settings.events_token_env}"
        )

    removed = snapshots.cleanup()
    ui.hint(
        f"访客照片目录：{settings.snapshot_dir}"
        f"（保留 {settings.snapshot_retention_days} 天）"
    )
    if removed:
        ui.hint(f"已清理 {removed} 张过期照片")

    if settings.event_retention_days > 0:
        purged = store.cleanup(time.time() - settings.event_retention_days * 86400)
        ui.hint(f"事件库：{settings.db_path}（保留 {settings.event_retention_days} 天）")
        if purged:
            ui.hint(f"已清理 {purged} 条过期事件")
    else:
        ui.hint(f"事件库：{settings.db_path}（永久保留）")

    if settings.sensor_fixed:
        ui.hint(
            f"传感器读数已写死：{settings.sensor_temp_c:.1f}°C / "
            f"{settings.sensor_humidity_pct:.0f}%RH（软件联调模式）"
        )

    # 每次启动先播一次天气关怀；之后每天 weather_speak_hour 点由 _weather_loop 再播
    forecast = await weather.today()
    decision = Decision(
        [],
        Channel.SPEECH,
        care_text(forecast),
        title="出门提醒",
        reason=f"启动即播报 · 数据源 {forecast.source}",
    )
    await ui.deliver(decision, speaker)

    tasks: list = [
        _event_loop(queue, store, policy, ui, speaker, snapshots),
        _sensor_loop(settings, store, policy, ui, speaker, assistant, snapshots, web_state),
        _weather_loop(settings, ui, speaker, weather),
        _snapshot_loop(snapshots, settings.snapshot_cleanup_interval_s),
        _store_cleanup_loop(
            store, settings.event_retention_days, settings.event_cleanup_interval_s
        ),
    ]
    if provider is not None:
        tasks.append(_warmup_task(router, ui))

    if settings.wake_enabled:
        transcriber = build_transcriber(settings)
        lines: LineInput
        if transcriber is None:
            lines = LineSource()
            ui.hint(f"输入方式：键盘模拟，请打一行含「{settings.wake_word}」的话")
        else:
            lines = SpeechLineSource(
                transcriber,
                ui,
                record_s=settings.asr_record_s,
                sample_rate=settings.asr_sample_rate,
                device=settings.asr_input_device,
            )
            ui.hint(f"语音识别已接入：{transcriber.name}")
            ui.hint(f"唤醒方式：先说「{settings.wake_word}」，再说问题")
        lines.start()
        wake = WakeWordDetector(settings.wake_word, lines, ui)
        tasks.append(_wake_loop(settings, ui, speaker, wake, lines, router, history))
    else:
        # 唤醒词关闭时只保留实体按键唤醒（硬件阶段接入，见 app/wake.py 顶部注释）
        ui.hint("唤醒词已关闭，等待实体按键唤醒")

    try:
        await asyncio.gather(*tasks)
    finally:
        httpd.shutdown()
        store.close()


EVENT_LABELS = {
    "visitor_stranger": "陌生访客",
    "visitor_known": "家人",
    "doorbell_press": "门铃",
    "sensor_alert": "环境",
}


def print_history(settings: Settings, limit: int) -> None:
    """命令行查看历史事件：试用阶段没有屏幕 UI，这是最直接的入口。"""
    store = EventStore(settings.db_path)
    try:
        events = store.recent(limit)
    finally:
        store.close()

    if not events:
        print("[历史] 还没有事件记录。")
        return
    print(f"[历史] 最近 {len(events)} 条（{settings.db_path}）")
    for event in events:
        when = datetime.fromtimestamp(event.ts).strftime("%m-%d %H:%M:%S")
        label = EVENT_LABELS.get(event.type.value, event.type.value)
        if event.type.value in ("visitor_known", "visitor_stranger"):
            payload = event.payload
            capture_time = payload.get("capture_time") or payload.get("captured_at")
            dwell_s = payload.get("dwell_s", payload.get("presence_s"))
            parts: list[str] = []
            if capture_time:
                parts.append(f"抓拍 {capture_time}")
            if dwell_s is not None:
                parts.append(f"停留 {dwell_s}s")
            if payload.get("left_at"):
                parts.append(f"离开 {payload['left_at']}")
            if payload.get("door_opened"):
                parts.append("主人开门")
            print(f"  {when}  {label:<4}  {event.id}  {' | '.join(parts)}")
            print(f"      照片 {payload.get('snapshot_path', '-')}")
        else:
            print(f"  {when}  {label:<4}  {event.id}  {event.payload}")


def main() -> None:
    """命令行入口：解析参数覆盖配置后启动内机，或直接打印历史事件。"""
    configure_logging()
    parser = argparse.ArgumentParser(description="Eight 内机：提醒中心")
    parser.add_argument(
        "--tts",
        choices=["console", "sapi"],
        default="console",
        help="console 只打印文案；sapi 调用系统语音出声",
    )
    parser.add_argument(
        "--no-wake",
        action="store_true",
        help="关闭唤醒词，只保留实体按键唤醒",
    )
    parser.add_argument(
        "--llm",
        choices=["none", "mock", "openai", "ollama"],
        default=None,
        help="临时覆盖 llm_provider，方便联调（mock 不需要任何 Key）",
    )
    parser.add_argument(
        "--asr",
        choices=["none", "sherpa", "mock", "openai"],
        default=None,
        help="临时覆盖 asr_provider（sherpa 本地离线，默认；openai 为云端计费方案）",
    )
    parser.add_argument(
        "--llm-online",
        choices=["none", "zhipu", "openai"],
        default=None,
        help="选择联网模型（默认智谱 GLM-4-Flash，免费；需在环境变量里放 Key）",
    )
    parser.add_argument(
        "--sensor-temp",
        type=float,
        default=None,
        help="写死室内温度（摄氏度），用于无硬件联调",
    )
    parser.add_argument(
        "--sensor-humidity",
        type=float,
        default=None,
        help="写死室内湿度（%%RH），用于无硬件联调",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="启动后自动用浏览器打开网页测试台（端口上始终提供页面）",
    )
    parser.add_argument(
        "--history",
        type=int,
        nargs="?",
        const=20,
        default=None,
        metavar="N",
        help="打印最近 N 条事件后退出（默认 20）",
    )
    args = parser.parse_args()

    if args.history is not None:
        print_history(Settings.from_env(), args.history)
        return

    overrides: dict = {}
    if args.no_wake:
        overrides["wake_enabled"] = False
    if args.llm:
        overrides["llm_provider"] = args.llm
    if args.asr:
        overrides["asr_provider"] = args.asr
    if args.llm_online:
        overrides["llm_online_provider"] = args.llm_online
    if args.sensor_temp is not None:
        overrides["sensor_temp_c"] = args.sensor_temp
        overrides["sensor_fixed"] = True
    if args.sensor_humidity is not None:
        overrides["sensor_humidity_pct"] = args.sensor_humidity
        overrides["sensor_fixed"] = True
    settings = Settings.from_env(**overrides)
    try:
        asyncio.run(run(settings, args.tts == "sapi", open_web=args.web))
    except KeyboardInterrupt:
        print("\n[内机] 已停止")


if __name__ == "__main__":
    main()
