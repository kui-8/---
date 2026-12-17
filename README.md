# Eight · 小八

智能门铃软件骨架。分两个进程运行，模拟两台设备：

- **外机**（`app.outdoor`）：PIR 感知 → 人形检测 → 停留计时 → 是否开门 → 超时抓拍 → 上报内机
- **内机**（`app.indoor`）：事件接收 → 提醒策略 → 屏幕/TTS + 环境与天气 + 语音问答

纯标准库实现核心逻辑；语音识别与麦克风录音是可选依赖（见「模型与语音」）。

## 快速开始

```bash
# 1. 启动内机（提醒中心），保持前台运行
python -m app.indoor

# 2. 另开一个终端，模拟外机触发一次访客
python -m app.outdoor --once
#    或定时随机触发：python -m app.outdoor --auto
#    或模拟按门铃：   python -m app.outdoor --doorbell
```

内机启动后在终端里输入含「小八」的一行文字即可触发语音问答，例如：

```
小八，今天谁来了
小八，明天天气怎么样
```

### 常用参数

| 命令 | 说明 |
| --- | --- |
| `python -m app.indoor --tts sapi` | 用 Windows 系统语音出声（默认只打印文案）；启动时自动播报一次天气 |
| `python -m app.indoor --no-wake` | 关闭唤醒词，只保留实体按键唤醒 |
| `python -m app.indoor --llm mock` | 用脚本化模型跑通工具链路（无需 Key） |
| `python -m app.indoor --asr sherpa` | 本地离线语音识别（默认；需先装可选依赖） |
| `python -m app.indoor --llm-online zhipu` | 开放问题走联网模型（默认智谱 GLM-4-Flash） |
| `python -m app.indoor --history 20` | 打印最近 20 条事件后退出 |
| `python -m app.indoor --web` | 启动后自动用浏览器打开网页测试台 |
| `python -m app.indoor --sensor-temp 30 --sensor-humidity 80` | 写死温湿度读数，用来验证环境提醒（无需硬件） |
| `python -m app.outdoor --auto` | 定时随机触发访客 |
| `python -m app.outdoor --watch` | 监控电脑相机：人脸停留超 10s 立即抓拍 |
| `python -m app.outdoor --face-check` | 抓一帧检查能否检测到人脸（调摄像头角度用） |
| `python -m app.outdoor --once --camera` | 用本机摄像头抓真实照片上报（失败退回占位图） |
| `python -m app.evaluate` | 跑评估集（不需要模型的用例） |

> 也可以 `pip install -e .` 后使用 `eight-indoor` / `eight-outdoor` / `eight-evaluate` 入口命令。

## 网页测试台

内机自带一个网页面板，复用 8123 端口，不用另起服务：

```bash
python -m app.indoor --web     # 启动后自动打开浏览器
```

打开 `http://127.0.0.1:8123/` 可以：

- **文字提问**：等价于对着内机说话，显示回答、来源（local / llm / online / tool）和耗时，可一键朗读
- **模拟访客**：选陌生人/家人、停留秒数、是否带照片，走完整的落盘 → 策略 → 播报链路
- **最近事件**：抓拍时间、停留时长、离开时间、照片缩略图（点开看原图）
- **室内环境**：当前温湿度与最近播报记录

| 接口 | 说明 |
| --- | --- |
| `GET /api/state?limit=20` | 事件、环境读数、播报日志、模型信息 |
| `GET /media/<event_id>` | 访问该事件的访客照片（只允许照片目录内的文件） |
| `POST /api/ask` | `{"text": "今天谁来了"}` 文字提问 |
| `POST /api/simulate` | `{"known": false, "dwell_s": 12, "photo": true}` 模拟访客 |
| `POST /api/say` | `{"text": "..."}` 让内机读出来，验证 TTS |

网页接口不校验 Token，默认只监听 `127.0.0.1`；把 `http_host` 改成 `0.0.0.0` 暴露到局域网前请自行加鉴权。

## 模型与语音（默认全免费）

| 环节 | 默认实现 | 位置 | 说明 |
| --- | --- | --- | --- |
| 语音识别 | SenseVoice-Small int8 + sherpa-onnx | 本地 | 离线、免费，模型放 `models/sensevoice` |
| 本地问答模型 | Ollama `qwen2.5:3b` | 本机 | `http://127.0.0.1:11434/v1`，不联网 |
| 联网问答模型 | 智谱 `glm-4-flash` | 云端 | 官方标称永久免费，需 `ZHIPUAI_API_KEY` |
| 语音播报 | Windows SAPI | 本地 | 只有 `--tts sapi` 才出声 |

语音链路需要额外安装：

```bash
pip install -e ".[voice]"   # sherpa-onnx + numpy + sounddevice
```

没装或模型缺失时会自动退回键盘输入，不影响其他功能。

联网模型不填 Key 也能用：开放问题自动退回本地模型；填了 Key 就优先走云端、失败再退本地：

```bash
# PowerShell
$env:ZHIPUAI_API_KEY="你的Key"
python -m app.indoor
```

换别家只改 `app/config.py` 里 `llm_online_base_url` / `llm_online_model` / `llm_online_api_key_env` 三行。

## 架构

整个软件的抽象只有两个：**Event**（发生了什么）和 **Decision**（该怎么提醒）。
外机只产生 Event，内机策略只消费 Event 并产出 Decision。

语音问答走三层路由（`app/router.py`）：

1. **L1 本地规则**（`app/assistant.py`）：确定的事实就地回答（今天谁来过、室内温湿度、天气），不联网、毫秒返回、断网可用。
2. **L2 工具层**（`app/tools.py`）：只读事实查询（时间、天气、访客统计、室内环境），全部只读、无写操作。
3. **L3 模型层**（`app/llm.py`）：未命中的问题交给 LLM。固定事实（时间、访客、温湿度）走本地模型 + 只读工具；开放问题优先走联网模型，两边互为兜底。`llm_provider` 支持 `none` / `mock` / `openai` / `ollama`，`llm_online_provider` 支持 `zhipu` / `openai` / `deepseek` / `siliconflow` 等。

提醒策略引擎（`app/policy.py`）实现四条规则：**分级、静默时段、单日频控、合并窗口**。

## 抓拍算法（外机）

没有硬件时，用电脑摄像头模拟红外：**人脸在画面里连续停留超过 10s** 就实时抓拍。

```powershell
python -m app.outdoor --watch              # 持续监控摄像头，Ctrl+C 退出
python -m app.outdoor --watch --camera-index 1
```

判定由 `app/presence.py` 的状态机完成：

1. 人脸出现 → 开始停留计时
2. 人脸离开超过 `watch_face_grace_s`（默认 1.5s）→ 视为人走，计时结束
3. 连续停留达到 `capture_after_s`（默认 10s）→ **立即抓拍**，记录抓拍时刻与停留时长
4. 没到门槛就离开 → 不抓拍
5. 同一次停留只抓一张；离开后进入 `pir_cooldown_s` 冷却

当前**没有门磁硬件，不判断“主人是否开门”**；状态机保留了 `door_opened()` 接口，接上门磁后即可启用。

模拟模式（不占用摄像头长时间监控）仍可用一次命令验证：

```powershell
python -m app.outdoor --once --camera --dwell 12                # 停留 12s → 抓拍
python -m app.outdoor --once --camera --dwell 12 --door-opened  # 主人开门 → 不抓拍
python -m app.outdoor --once --camera --dwell 1                 # 路过 → 忽略
```

接真实硬件时，把 `simulate_visitor` 里的 sleep 换成中断：PIR → `pir()`、门磁 → `door_opened()`、主循环 → `tick()`、离开 → `leave()`。

> 检测器优先用 YuNet（`models/face_detection_yunet_2023mar.onnx`，对侧脸和光线更稳），模型缺失时自动退回 OpenCV Haar 正脸；侧脸、遮挡、距离过远仍可能影响识别。可用 `--face-check` 先确认能否检测到。

## 访客照片

外机把图片以 base64 放进事件（`snapshot_b64` + `snapshot_ext`），内机解码后按日期保存：

```
data/snapshots/2026-11-20/<event_id>.png
```

- 数据库只存 `snapshot_path`，不存图片本体，查历史不会读出几 MB 数据
- 默认保留 7 天，启动时清理一次、之后每小时清理
- 单张上限 5 MB；文件名只保留事件 ID 的安全字符，扩展名走白名单（防路径穿越）
- 模拟外机会生成一张 240×180 的占位 PNG；加 `--camera` 则改为抓本机摄像头的一帧 JPEG，失败自动退回占位图
- 接真实摄像头后只需替换 `camera_snapshot_jpeg`，存储链路不用改

用本机摄像头测试需要额外安装：

```bash
pip install -e ".[camera]"   # opencv-python-headless
```

可用环境变量调整：`EIGHT_SNAPSHOT_DIR`、`EIGHT_SNAPSHOT_RETENTION_DAYS`、`EIGHT_SNAPSHOT_MAX_BYTES`。

触发一次访客后，用 `python -m app.indoor --history` 能看到照片路径。

## 事件记录

事件存在 `eight_events.db`（SQLite），默认保留 **30 天**：启动时清一次，运行期间每 6 小时再清一次。

```powershell
$env:EIGHT_EVENT_RETENTION_DAYS="90"        # 保留天数，0 表示永久保留
$env:EIGHT_EVENT_CLEANUP_INTERVAL_S="3600"  # 定时清理间隔（秒）
```

## 配置

所有阈值集中在 `app/config.py` 的 `Settings` 里（静默时段、播报上限、合并窗口、天气城市、模型参数等）。部署时不用改代码，任何字段都能用 `EIGHT_<字段名大写>` 覆盖：

```powershell
$env:EIGHT_WEATHER_CITY="北京"
$env:EIGHT_QUIET_START_HOUR="22"
$env:EIGHT_DAILY_SPEECH_LIMIT="3"
python -m app.indoor
```

外机上报默认只接受本机请求。跨机部署时给两台设备设同一个 Token，外机会自动带上 `X-Eight-Token` 头：

```powershell
$env:EIGHT_EVENTS_TOKEN="换成一段随机字符串"
```

不设 Token 时是本机试用模式，启动会提示。

接入真实模型时，`llm_provider=openai` 并设置环境变量 `OPENAI_API_KEY`（Key 只放环境变量，不进仓库）。

## 模拟 vs 真实硬件

代码刻意把「替换点」集中在少数文件，接硬件时只需换实现、其余逻辑不变：

| 层 | 模拟实现 | 真实替换 |
| --- | --- | --- |
| 感知 | `outdoor.simulate_visitor()` | PIR 中断 + 摄像头 + 端侧人形检测 |
| 传感器 | `sensors.SimulatedSensor`（`--sensor-temp/--sensor-humidity` 可写死） | SHT4x 等真实探头 |
| 唤醒 | `wake.WakeWordDetector`（终端输入） | KWS（sherpa-onnx / openWakeWord）+ ASR |
| 通知 | `notifier.ConsoleUi` / `SapiSpeaker` | LCD 渲染 + 音频 codec |
| 存储 | `store.EventStore`（SQLite） | 云端库（接口不变） |

## 测试

```bash
python -m unittest discover -s tests
```

覆盖路由降级、策略规则、工具契约、天气/模型替身、外机断网缓存等。
