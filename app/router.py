"""路由：本地库 → 本地模型 / 联网模型 → 兜底。

分流规则（按问题类型）：
1. L1 本地规则命中就毫秒返回：天气、室内温湿度、今天谁来过（断网保险）
2. 时间/日期/访客统计这类"固定事实"问题 → 本地模型 + 只读工具
3. 其余开放问题 → 联网模型（配置了 Key 才启用）
4. 两边互为兜底：联网断了用本地，本地没起来用联网，都不可用再降级播报

为什么固定事实不交给联网模型：这些问题答案来自设备本地数据（SQLite、
传感器、天气缓存），云端模型既看不到也没必要看；放在本地还省一次往返。
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import Settings
from app.llm import ChatProvider
from app.tools import ToolRegistry

logger = logging.getLogger(__name__)

Message = dict[str, Any]

# 第 1 轮允许调工具，第 2 轮必须给出答案；多轮工具调用在语音场景下不划算
MAX_ROUNDS = 2

OFFLINE_TEXT = "我这边网络不太顺畅，过一会儿再问我吧。"
ERROR_TEXT = "我这边出了点小问题，稍后再试试。"
TIMEOUT_TEXT = "我想得有点久，先不答了，你等一下再问我。"

# 刻意写短：本机小模型（3B 级）在长提示词下会无视工具、直接凭记忆作答。
# 规则越少、工具映射越直接，它调工具的准确率越高。
# 也不注入"当前时间"——模型看到现成的时间就会跳过 get_datetime。
SYSTEM_PROMPT = """你是门铃内机上的语音助手「小八」。回答要短，口语化，最多两句、60 字。
下面这些问题必须先调用工具，不能凭记忆回答：
- 几点、几号、星期几 → get_datetime
- 谁来过、来了几次、访客数量 → count_visitors
- 天气、下雨、带伞 → get_forecast（今天/明天/后天）
- 室内温度、湿度 → read_indoor_climate
其他问题（常识、算术、闲聊）直接用你已有的知识回答，不要说“与门铃无关”。
只有确实不知道时才说不知道。不要用列表、星号、emoji、链接。
不执行开门、改设置这类操作，礼貌拒绝。"""


def load_system_prompt(settings: Settings) -> str:
    """系统提示词：配置了文件就用文件内容，读不到或为空则退回内置版本。"""
    path = settings.system_prompt_file.strip()
    if not path:
        return SYSTEM_PROMPT
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except OSError as exc:
        logger.warning("[模型] 读取提示词文件失败（%s），改用内置提示词", exc)
        return SYSTEM_PROMPT
    if not text:
        logger.warning("[模型] 提示词文件为空（%s），改用内置提示词", path)
        return SYSTEM_PROMPT
    return text

# 这些关键词代表"固定事实"：答案在本地库里，走本地模型 + 工具，不绕云端。
# 天气/室内温湿度命中不了这里也没关系，它们在 L1 就被答掉了。
LOCAL_INTENT_KEYS = (
    "几点",
    "几号",
    "星期几",
    "周几",
    "日期",
    "谁来过",
    "谁来了",
    "有人来过",
    "来了几次",
    "来过几次",
    "访客",
    "门前",
    "门外",
)


def _is_local_intent(text: str) -> bool:
    """判断问题是否属于“固定事实”（时间、访客等），据此决定模型调用顺序。"""
    return any(key in text for key in LOCAL_INTENT_KEYS)


@dataclass
class Answer:
    """一次回答的结果。source 用于日志与评估，能立刻看出是不是模型编的。"""

    text: str
    source: str          # local / llm / online / tool:xxx / timeout / fallback
    latency_ms: int = 0


class LocalAnswerer(Protocol):
    """L1 本地规则的回答者（即 Assistant）。"""

    async def try_answer(self, text: str) -> str | None:
        """毫秒级回答能命中的问题；答不了返回 None，交给后面的模型。"""
        ...


class Router:
    """问答路由：本地规则 → 本地/联网模型 → 兜底，两边互为降级。"""

    def __init__(
        self,
        local: LocalAnswerer,
        provider: ChatProvider | None,
        tools: ToolRegistry,
        settings: Settings,
        online: ChatProvider | None = None,
    ) -> None:
        """注入本地规则、两种模型、工具表与配置，并只加载一次系统提示词。"""
        self._local = local
        self._provider = provider   # 本地模型
        self._online = online       # 联网模型，可空
        self._tools = tools
        self._settings = settings
        self._system_prompt = load_system_prompt(settings)

    async def warmup(self, timeout_s: float = 180.0) -> bool:
        """预热模型。

        本机 Ollama 首次加载要几十秒，如果第一句问题正好撞上加载，
        用户会先听到一次超时降级。启动时后台热一下，回答就稳定了。
        单独传长超时给 Provider：它默认按单轮对话算，等不到模型加载完。
        预热失败只记日志：真正的降级逻辑在 ask() 里。
        """
        if self._provider is None:
            return False
        started = time.perf_counter()
        try:
            await asyncio.wait_for(
                self._provider.chat(
                    [{"role": "user", "content": "你好"}], timeout_s=timeout_s
                ),
                timeout=timeout_s + 5,
            )
            logger.info("[模型] 预热完成，耗时 %.1fs", time.perf_counter() - started)
            return True
        except Exception as exc:
            logger.warning("[模型] 预热失败：%s", exc)
            return False

    async def ask(self, text: str, history: list[Message] | None = None) -> Answer:
        """处理一句提问：先试本地规则，再按 _plan 顺序调模型，全程不向外抛异常。"""
        started = time.perf_counter()

        local_text = await self._safe_local(text)
        if local_text is not None:
            return self._answer(local_text, "local", started)

        plan = self._plan(text)
        if not plan:
            # 本地模型和联网模型都不可用：只保留 L1 能力
            return self._answer(OFFLINE_TEXT, "fallback", started)

        base: list[Message] = [{"role": "system", "content": self._system_prompt}]
        base.extend(history or [])
        base.append({"role": "user", "content": text})

        timed_out = False
        for provider, label, timeout in plan:
            try:
                return await self._run(provider, base, timeout, started, label)
            except asyncio.TimeoutError:
                timed_out = True
                logger.warning("[模型] %s 超时（%.1fs），换下一个", label, timeout)
            except Exception:
                logger.exception("[模型] %s 调用失败，换下一个", label)

        if timed_out:
            return self._answer(TIMEOUT_TEXT, "timeout", started)
        return self._answer(ERROR_TEXT, "fallback", started)

    # ---------------- 内部实现 ----------------

    def _plan(self, text: str) -> list[tuple[ChatProvider, str, float]]:
        """按问题类型决定模型顺序：固定事实本地优先，开放问题联网优先。"""
        local = (
            (self._provider, "llm", self._settings.llm_timeout_s)
            if self._provider is not None
            else None
        )
        online = (
            (self._online, "online", self._settings.llm_online_timeout_s)
            if self._online is not None
            else None
        )
        order = (local, online) if _is_local_intent(text) else (online, local)
        return [item for item in order if item is not None]

    async def _run(
        self,
        provider: ChatProvider,
        base: list[Message],
        timeout: float,
        started: float,
        label: str,
    ) -> Answer:
        """用单个模型跑多轮：允许调工具，超过 MAX_ROUNDS 还没收敛就抛错换模型。"""
        # 每个模型都从干净的消息历史开始，避免上一个模型半路失败污染上下文
        messages = list(base)
        used_tools: list[str] = []

        for _ in range(MAX_ROUNDS):
            reply = await asyncio.wait_for(
                provider.chat(messages, tools=self._tools.schema()), timeout=timeout
            )
            if not reply.wants_tools:
                if used_tools:
                    source = "tool:" + ",".join(used_tools)
                else:
                    source = label
                return self._answer(broadcast(reply.text) or OFFLINE_TEXT, source, started)

            messages.append(reply.assistant_message())
            for call in reply.tool_calls:
                result = await self._tools.execute(call.name, call.arguments)
                used_tools.append(call.name)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

        # 两轮之后还在要工具，说明模型没收敛，交给下一个模型兜底
        raise RuntimeError("工具调用没有收敛")

    async def _safe_local(self, text: str) -> str | None:
        """跑 L1 本地规则；规则抛异常只记日志并当作没命中，不影响整次提问。"""
        try:
            return await self._local.try_answer(text)
        except Exception:  # 本地规则出错不应该让整次提问失败
            logger.exception("[本地] 规则执行失败")
            return None

    @staticmethod
    def _answer(text: str, source: str, started: float) -> Answer:
        """打包回答，并算出从 started 到现在的毫秒耗时。"""
        return Answer(text=text, source=source, latency_ms=int((time.perf_counter() - started) * 1000))


_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MARK = re.compile(r"[*_`#>~|]")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
_SENTENCE = re.compile(r"[^。！？!?]+[。！？!?]?")
_PUNCT = "，、。！？"


def broadcast(text: str, max_chars: int = 60) -> str:
    """把模型的输出改写成能念出来的一句话。

    去 Markdown / 链接 / emoji，只保留前两句，超长时在标点处截断——
    不能让语音在句子中间断掉。
    """
    cleaned = _LINK.sub(r"\1", text)
    cleaned = _MARK.sub("", cleaned)
    cleaned = _EMOJI.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -:\t\n")

    sentences = _SENTENCE.findall(cleaned)
    result = "".join(sentences[:2]).strip()
    if len(result) > max_chars:
        cut = result[:max_chars]
        boundary = max(cut.rfind(char) for char in _PUNCT)
        result = cut[: boundary + 1] if boundary >= max_chars // 2 else cut
    return result
