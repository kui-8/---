"""集中配置：阈值不散落在业务代码里，方便后续做成设备配置文件。

部署时不用改代码：任何字段都可以用 ``EIGHT_<字段名大写>`` 的环境变量覆盖，
例如 ``EIGHT_WEATHER_CITY=北京``、``EIGHT_QUIET_START_HOUR=22``。
"""

from __future__ import annotations

import logging
import os
from dataclasses import MISSING, dataclass, fields

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    """全部可调参数；任意字段都能用 ``EIGHT_<字段名大写>`` 环境变量覆盖。"""

    # ---- 外机（感知层）----
    pir_cooldown_s: float = 10.0      # PIR 冷却时间，避免同一人连续触发
    min_presence_s: float = 2.0       # 停留时长门槛，低于此值判定为路过
    capture_after_s: float = 10.0     # 停留超过该时长且没人开门 → 抓拍
    sim_max_dwell_s: float = 14.0     # 模拟停留时长上限
    sim_door_open_prob: float = 0.0   # 无门磁硬件，默认不模拟开门；--door-opened 可强制
    watch_face_grace_s: float = 1.5   # 摄像头监控：人脸消失多久算人离开
    face_model_path: str = "models/face_detection_yunet_2023mar.onnx"  # YuNet 模型，缺失时退回 Haar

    # ---- 提醒策略 ----
    merge_window_s: float = 30.0      # 同类访客事件的合并窗口
    quiet_start_hour: int = 23        # 静默时段起点（含）
    quiet_end_hour: int = 7           # 静默时段终点（不含）
    daily_speech_limit: int = 5       # 单日语音播报上限，防止打扰

    # ---- 环境 ----
    temp_high_c: float = 28.0
    temp_low_c: float = 16.0
    humidity_high_pct: float = 70.0
    sensor_alert_cooldown_s: float = 10.0    # 同一类环境提醒的冷却时间（联调期调小；量产可设 900）
    sensor_report_interval_s: float = 5.0    # 温湿度采样间隔（只用于判断环境提醒；终端只在启动时显示一次）
    sensor_fixed: bool = False        # 写死温湿度读数，方便无硬件联调
    sensor_temp_c: float = 22.0       # sensor_fixed 时使用的固定温度
    sensor_humidity_pct: float = 55.0  # sensor_fixed 时使用的固定湿度

    # ---- 语音交互 ----
    wake_word: str = "小八"           # 主唤醒方式：唤醒词
    wake_enabled: bool = True         # 关掉后只剩实体按键唤醒（硬件阶段）
    interaction_window_s: float = 8.0  # 唤醒后等待提问的窗口
    follow_up_window_s: float = 5.0    # 回答后继续等待追问的窗口，不用重新唤醒
    follow_up_max_turns: int = 4       # 单次唤醒内最多连续问答次数
    llm_timeout_s: float = 20.0       # 单轮模型超时；本机 CPU 推理比云端慢，留足余量

    # ---- 模型（L2/L3）----
    llm_provider: str = "ollama"      # 默认本机 Ollama：免费、不联网、不出户
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen2.5:3b"
    llm_api_key_env: str = "OPENAI_API_KEY"  # Key 只放环境变量，不进配置
    llm_max_tokens: int = 120         # 播报要短，生成也要短
    llm_temperature: float = 0.3
    history_turns: int = 2            # 追问时携带的最近轮数（问答各算一条）
    system_prompt_file: str = ""      # 自定义系统提示词文件（如 prompts/system_test.txt）；留空用内置默认

    # ---- 联网模型（开放问题优先走它；没配 Key 时自动退回本地模型）----
    # 默认智谱 GLM-4-Flash：官方永久免费，中文好，接口 OpenAI 兼容。
    # 换别家只改这三行 + 对应的 Key 环境变量名即可。
    llm_online_provider: str = "zhipu"  # zhipu / openai / deepseek / siliconflow ...
    llm_online_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    llm_online_model: str = "glm-4-flash"
    llm_online_api_key_env: str = "ZHIPUAI_API_KEY"  # Key 只放环境变量
    llm_online_timeout_s: float = 8.0  # 云端比本地快，超时设短一点

    # ---- 语音识别（ASR）----
    asr_provider: str = "sherpa"      # 默认本地 SenseVoice：免费、离线
    asr_model_dir: str = "models/sensevoice"  # 含 model.int8.onnx 与 tokens.txt
    asr_base_url: str = "https://api.openai.com/v1"
    asr_model: str = "whisper-1"
    asr_api_key_env: str = "OPENAI_API_KEY"  # Key 只放环境变量，不进配置
    asr_timeout_s: float = 12.0       # 识别接口超时，失败只丢这一句、不中断对话
    asr_language: str = "zh"
    asr_record_s: float = 4.0         # 单次录音时长；真机由 VAD 提前截断
    asr_sample_rate: int = 16000      # 语音识别通用的 16k 单声道
    asr_input_device: int = -1        # 录音设备序号；-1 用系统默认（序号会随设备插拔变化，一般不用改）

    # ---- 定时 ----
    weather_speak_hour: int = 7       # 每天出门关怀播报的小时
    weather_city: str = "中山"         # 天气查询城市，Open-Meteo 按名称自动定位
    weather_timeout_s: float = 4.0    # 天气接口超时，失败回落兜底文案

    # ---- 访客照片 ----
    snapshot_dir: str = "data/snapshots"   # 按日期分目录存放
    snapshot_retention_days: int = 3       # 超过天数的照片自动删除
    snapshot_max_bytes: int = 5_000_000    # 单张上限，防止异常大包打爆磁盘
    snapshot_cleanup_interval_s: float = 3600.0  # 定时清理间隔
    camera_enabled: bool = False           # 用本机摄像头抓拍（--camera）
    camera_index: int = 0                  # 摄像头序号，多摄像头时选设备

    # ---- 网络 ----
    http_host: str = "127.0.0.1"
    http_port: int = 8123
    events_token_env: str = "EIGHT_EVENTS_TOKEN"  # 设置后外机必须带同一个 Token
    db_path: str = "eight_events.db"
    outdoor_spool_path: str = "outdoor_spool.jsonl"

    # ---- 事件库清理 ----
    event_retention_days: int = 30    # 超过天数的事件自动删除；<=0 表示永久保留
    event_cleanup_interval_s: float = 6 * 3600.0   # 运行期间的定时清理间隔

    @property
    def indoor_url(self) -> str:
        """外机上报事件用的完整 URL。"""
        return f"http://{self.http_host}:{self.http_port}/events"

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        """在默认值之上叠加环境变量，返回一份新的配置。

        只做类型转换，不做合法性校验：写错的值会退回默认值并记一条警告，
        避免一个笔误让门铃起不来（对家用设备来说"能用"优先于"严格报错"）。
        """
        values: dict = {}
        for item in fields(cls):
            raw = os.environ.get(f"EIGHT_{item.name.upper()}", "").strip()
            if not raw or item.default is MISSING:
                continue
            default = item.default
            try:
                if isinstance(default, bool):
                    values[item.name] = raw.lower() in ("1", "true", "yes", "on")
                elif isinstance(default, int):
                    values[item.name] = int(raw)
                elif isinstance(default, float):
                    values[item.name] = float(raw)
                else:
                    values[item.name] = raw
            except ValueError:
                logger.warning(
                    "[配置] 环境变量 EIGHT_%s=%s 无法解析，沿用默认值 %s",
                    item.name.upper(),
                    raw,
                    default,
                )
        values.update(overrides)
        return cls(**values)


def event_token(settings: Settings) -> str:
    """事件接口的共享 Token；没设置时返回空串（本机试用模式）。"""
    return os.environ.get(settings.events_token_env, "").strip()
