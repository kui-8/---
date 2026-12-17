"""L3 模型层：Provider 接口 + MockProvider。

真实 Provider（OpenAI 兼容 / Ollama）后续接入，它们和 MockProvider 实现
同一个 ``chat()`` 协议，所以上层路由和工具循环不需要为换模型改任何代码。

MockProvider 的用途不只是"逃过联网"：
- 脚本化返回，可以把"模型要求调用工具 → 工具执行 → 模型组织回答"整条
  L2 链路在本地跑通，不需要任何 API Key
- 可注入延迟，用来验证超时降级是不是真的生效
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.config import Settings

logger = logging.getLogger(__name__)

Message = dict[str, Any]


@dataclass
class ToolCall:
    """一次工具调用请求。"""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:8])


@dataclass
class Reply:
    """模型的一次回复：要么是文本，要么是一组待执行的工具调用。"""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def wants_tools(self) -> bool:
        """这次回复是否要求先执行工具。"""
        return bool(self.tool_calls)

    def assistant_message(self) -> Message:
        """转成 OpenAI 消息格式，方便回灌进对话历史。"""
        message: Message = {"role": "assistant", "content": self.text or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in self.tool_calls
            ]
        return message

    @classmethod
    def tool_call(cls, name: str, arguments: dict[str, Any] | None = None) -> "Reply":
        """构造一条"只要求调用工具"的回复。"""
        return cls(tool_calls=[ToolCall(name=name, arguments=dict(arguments or {}))])


class ChatProvider(Protocol):
    """所有模型实现共同的接口。"""

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        timeout_s: float | None = None,
    ) -> Reply:
        """发一轮对话，返回模型回复；``tools`` 供模型自行决定是否调用。"""
        ...


Responder = Callable[[list[Message], list[dict] | None], Reply | Awaitable[Reply]]


class MockProvider:
    """脚本化的模型替身。

    三种用法，按优先级依次生效：
    1. ``script``：按顺序吐出预设回复，用完即止（用来模拟"先调工具再回答"）
    2. ``responder``：拿到完整消息和 tools，动态生成回复
    3. ``default_text``：兜底文本

    所有收到的消息都会记录在 ``calls`` 里，测试可以直接断言"模型看到了什么"。
    """

    def __init__(
        self,
        script: list[Reply] | None = None,
        *,
        responder: Responder | None = None,
        default_text: str = "这是模拟回答。",
        delay_s: float = 0.0,
    ) -> None:
        """按 script / responder / default_text 三级兜底；``delay_s`` 用于验证超时降级。"""
        self._script = list(script or [])
        self._responder = responder
        self._default_text = default_text
        self._delay_s = delay_s
        self.calls: list[list[Message]] = []
        self.tools_seen: list[list[dict] | None] = []

    @classmethod
    def tool_then_answer(
        cls, name: str, arguments: dict[str, Any] | None, answer: str
    ) -> "MockProvider":
        """最常用的脚本：先要求调用某个工具，拿到结果后给出回答。"""
        return cls(script=[Reply.tool_call(name, arguments), Reply(text=answer)])

    @property
    def remaining(self) -> int:
        """脚本里还剩多少条预设回复。"""
        return len(self._script)

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        timeout_s: float | None = None,
    ) -> Reply:
        """记录收到的消息与 tools，再按脚本/responder/默认文本给回复。"""
        self.calls.append([dict(message) for message in messages])
        self.tools_seen.append(tools)

        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)

        if self._script:
            return self._script.pop(0)

        if self._responder is not None:
            result = self._responder(messages, tools)
            if asyncio.iscoroutine(result):
                return await result
            return result

        return Reply(text=self._default_text)


class OpenAICompatibleProvider:
    """任何遵循 /v1/chat/completions 协议的服务都能用。

    覆盖常见的云端服务（改 base_url + model 即可），也能指向本地 Ollama
    （http://localhost:11434/v1，不需要 Key）。

    网络请求走 asyncio.to_thread，和其他模块保持一致、不阻塞事件循环。
    Key 只从环境变量读取，不进配置文件、不进仓库。
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 10.0,
        temperature: float = 0.3,
        max_tokens: int = 120,
    ) -> None:
        """``api_key`` 为 None 表示不需要鉴权的服务（如本机 Ollama）。"""
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._temperature = temperature
        self._max_tokens = max_tokens

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict] | None = None,
        timeout_s: float | None = None,
    ) -> Reply:
        """组装请求体发一轮对话；``timeout_s`` 可覆盖默认超时（预热时传更长）。"""
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        # 预热时传更长的超时：本机模型首次加载可能几十秒，不能按单轮对话的超时算
        data = await asyncio.to_thread(self._post, payload, timeout_s)
        return self._parse(data)

    # ---------------- 内部实现 ----------------

    def _post(self, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        """同步发 POST 并解析 JSON（跑在线程里，不阻塞事件循环）。"""
        url = f"{self._base_url}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "Eight-Doorbell/0.1",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(
                request, timeout=timeout_s or self._timeout_s
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:200]
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    @staticmethod
    def _parse(data: dict[str, Any]) -> Reply:
        """把 OpenAI 格式响应转成 ``Reply``，没有名字的工具调用直接丢弃。"""
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"响应里没有 choices：{str(data)[:200]}")

        message = choices[0].get("message") or {}
        text = str(message.get("content") or "").strip()

        calls: list[ToolCall] = []
        for item in message.get("tool_calls") or []:
            function = item.get("function") or {}
            name = str(function.get("name") or "")
            if not name:
                continue
            calls.append(
                ToolCall(
                    name=name,
                    arguments=_parse_arguments(function.get("arguments")),
                    id=str(item.get("id") or ToolCall(name=name).id),
                )
            )
        return Reply(text=text, tool_calls=calls)


def _parse_arguments(raw: Any) -> dict[str, Any]:
    """工具参数在协议里是 JSON 字符串，但有的服务直接给对象。"""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        # 解析失败不抛异常：交给工具层返回"参数错误"，比整轮失败好
        return {}
    return parsed if isinstance(parsed, dict) else {}


# 这些都提供 OpenAI 兼容的 /chat/completions，只是默认地址和 Key 变量不同。
# 默认用智谱 GLM-4-Flash（永久免费），其他按需改配置即可。
ONLINE_COMPATIBLE = (
    "openai",
    "openai_compatible",
    "zhipu",
    "deepseek",
    "siliconflow",
    "groq",
    "openrouter",
)


def build_online_provider(settings: Settings) -> ChatProvider | None:
    """联网模型：开放问题走云端，本地模型只负责固定事实类问题。

    默认智谱 GLM-4-Flash，免费额度对家用门铃完全够用。
    没填 Key 不影响使用：返回 None，开放问题自动退回本地模型。
    """
    kind = settings.llm_online_provider.strip().lower()
    if kind in ("", "none", "off"):
        return None
    if kind not in ONLINE_COMPATIBLE:
        logger.warning(
            "[模型] 未知的 llm_online_provider=%s，开放问题继续用本地模型",
            settings.llm_online_provider,
        )
        return None

    api_key = os.environ.get(settings.llm_online_api_key_env, "").strip()
    if not api_key:
        logger.warning(
            "[模型] 联网模型未启用：未设置环境变量 %s，开放问题继续用本地模型",
            settings.llm_online_api_key_env,
        )
        return None

    return OpenAICompatibleProvider(
        base_url=settings.llm_online_base_url,
        model=settings.llm_online_model,
        api_key=api_key,
        timeout_s=settings.llm_online_timeout_s + 1.0,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )


def build_provider(settings: Settings) -> ChatProvider | None:
    """按配置构造模型实现；不可用时返回 None，让应用退回 L1 能力。"""
    kind = settings.llm_provider.strip().lower()
    if kind in ("", "none", "off"):
        return None
    if kind == "mock":
        return MockProvider(default_text="（模拟回答，尚未接入真实模型）")

    if kind in ("openai", "openai_compatible", "ollama"):
        api_key = os.environ.get(settings.llm_api_key_env, "").strip()
        if kind != "ollama" and not api_key:
            logger.warning(
                "[模型] 未设置环境变量 %s，本次只启用本地问答能力",
                settings.llm_api_key_env,
            )
            return None
        return OpenAICompatibleProvider(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=api_key or None,
            # 比路由超时略长，让路由的超时降级先触发，日志才说得清是谁超时
            timeout_s=settings.llm_timeout_s + 1.0,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    logger.warning("[模型] 未知的 llm_provider=%s，本次只启用本地问答能力", settings.llm_provider)
    return None
