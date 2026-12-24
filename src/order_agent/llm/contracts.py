"""LLM 接入层的协议与数据契约。

本模块只回答"长什么样"，不含任何实现逻辑：
- Message：内部统一的消息形状（OpenAI 兼容）
- ToolCallRequest / TokenUsage / ChatResponse：一次调用的结果
- ChatDelta / ChatStreamEnd / StreamEvent：流式输出的增量与终态事件
- LLMProvider：出站端口协议（Port）

约束：不 import runtime/ agent/ mcp/ 模块，也不依赖任何厂商 SDK。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import (
    Any,
    Literal,
    NotRequired,
    Protocol,
    Required,
    TypedDict,
    cast,
    runtime_checkable,
)

from ..abort import AbortSignal


class Message(TypedDict):
    """一条对话消息（OpenAI 兼容形状）。

    Attributes:
        role: 消息角色。
        content: 正文；模型只回工具调用时为 None。
        name: 可选的参与者名字。
        tool_calls: assistant 消息携带的工具调用列表。
        tool_call_id: tool 消息对应的调用 ID。
    """

    role: Required[Literal["system", "user", "assistant", "tool"]]
    content: NotRequired[str | None]
    name: NotRequired[str]
    tool_calls: NotRequired[list[dict[str, Any]]]
    tool_call_id: NotRequired[str]


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    """模型请求的一次工具调用。

    Attributes:
        id: 调用 ID，恒非空（见 :func:`normalize_tool_call_id`）。
        name: 工具名。
        arguments: 原始 JSON 文本；解析责任在调用方。
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """一次调用的 token 用量。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


# 一次模型调用的结束原因（对齐 pi-ai 的 stopReason 口径）：
# - stop：正常结束（或上游没给 finish_reason）；
# - length：达到 max_tokens 被截断；
# - tool_use：模型要求调用工具；
# - error：上游异常结束（如 content_filter）；
# - aborted：本轮中止信号触发，已截断本次调用。
LLMStopReason = Literal["stop", "length", "tool_use", "error", "aborted"]


@dataclass(frozen=True, slots=True)
class ChatResponse:
    """一次对话的结果。

    Attributes:
        content: 助手回复的正文；模型只回工具调用时为 None。
        model: 服务端实际使用的模型名。
        tool_calls: 模型请求的工具调用。
        usage: token 用量；上游未返回时为 None。
        cost: 本次调用的费用；上游未提供时为 None。
        stop_reason: 本次调用的结束原因（见 :data:`LLMStopReason`）。
        raw: 服务端返回的原始响应体。
    """

    content: str | None = None
    model: str = ""
    tool_calls: tuple[ToolCallRequest, ...] = ()
    usage: TokenUsage | None = None
    cost: float | None = None
    stop_reason: LLMStopReason = "stop"
    raw: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.content or ""


@dataclass(frozen=True, slots=True)
class ChatDelta:
    """流式输出中的一段增量文本。

    Attributes:
        content: 增量文本片段，恒非空。
    """

    content: str


@dataclass(frozen=True, slots=True)
class ChatStreamEnd:
    """流式输出的终态事件：携带累积完成的完整响应。

    Attributes:
        response: 与 :class:`ChatResponse` 同构的完整结果：
            content 为全部增量拼接后的正文，tool_calls 按 index 聚合归一。
    """

    response: ChatResponse


# 流式事件：增量文本片段 或 终态事件（正常流以且仅以一个终态收尾）
StreamEvent = ChatDelta | ChatStreamEnd


@runtime_checkable
class LLMProvider(Protocol):
    """LLM provider 协议（出站端口）。

    实现者只需满足本协议；Agent 层不感知底层是哪个厂商、哪种协议。
    """

    @property
    def model(self) -> str:
        """当前使用的模型名。"""
        ...

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        signal: AbortSignal | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """发起一轮对话，返回结构化结果。

        Args:
            messages: 对话历史，OpenAI 兼容形状。
            tools: 可供模型调用的工具声明（OpenAI function calling 形状）。
            tool_choice: 工具选择策略，如 "auto"。
            temperature: 采样温度。
            max_tokens: 最大生成 token 数。
            signal: 本轮中止信号；已中止时不应再发起请求，
                返回 content=None、stop_reason="aborted" 的响应。
            **kwargs: 其余透传给服务端的请求字段。

        Raises:
            LLMError: 网络异常、HTTP 错误状态码或响应结构异常。
        """
        ...

    def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        signal: AbortSignal | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """发起一轮流式对话，产出增量文本与终态响应。

        正常路径以恰好一个 :class:`ChatStreamEnd` 收尾；aborted 时终态
        stop_reason="aborted"、content 保留已收到的部分文本、tool_calls 为空。

        Args:
            messages: 对话历史，OpenAI 兼容形状。
            tools: 可供模型调用的工具声明（OpenAI function calling 形状）。
            tool_choice: 工具选择策略，如 "auto"。
            temperature: 采样温度。
            max_tokens: 最大生成 token 数。
            signal: 本轮中止信号；已中止时不应再发起请求，直接产出
                stop_reason="aborted" 的终态事件。
            **kwargs: 其余透传给服务端的请求字段。

        Yields:
            ChatDelta（增量文本）或 ChatStreamEnd（终态）。

        Raises:
            LLMError: 网络异常、HTTP 错误状态码或响应结构异常。
        """
        ...

    async def aclose(self) -> None:
        """释放底层资源（HTTP 连接等）。"""
        ...


def normalize_tool_call_id(raw_id: str, index: int) -> str:
    """保证 tool_call 的 id 恒非空。

    模型偶尔会漏掉 id；空 id 会让下一轮请求被上游拒绝
    （每个 tool_call 都必须有对应的 tool 回执），这里补一个占位 id。

    归一化只在这里做一次，解析与回填共用同一份结果，ID 天然对齐。

    Args:
        raw_id: 模型返回的原始 id。
        index: 该调用在响应中的序号。

    Returns:
        非空的调用 ID。
    """
    return raw_id.strip() or f"call_{index}"


def to_assistant_message(response: ChatResponse) -> Message:
    """把一次响应转成可回填进对话历史的 assistant 消息。

    content 为 None 时省略该键（与上游对 assistant 消息的宽容度一致）；
    tool_calls 恒带 id，保证与后续 tool 回执一一对应。

    Args:
        response: 一次对话的结果。

    Returns:
        OpenAI 形状的 assistant 消息。
    """
    message: dict[str, Any] = {"role": "assistant"}
    if response.content is not None:
        message["content"] = response.content
    if response.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in response.tool_calls
        ]
    return cast(Message, message)
