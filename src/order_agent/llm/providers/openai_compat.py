"""OpenAI 兼容协议的后端实现。

deepseek / openai / qwen / ollama 都提供 OpenAI 兼容的
``POST {base_url}/chat/completions`` 接口，因此共用本实现。

本模块把上游响应归一成 llm.contracts 里的内部结构，
调用方不需要知道各家协议的差异。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from ..contracts import (
    ChatResponse,
    Message,
    TokenUsage,
    ToolCallRequest,
    normalize_tool_call_id,
)
from ..errors import LLMError, LLMErrorKind

# 错误详情里保留的最大字符数
MAX_ERROR_DETAIL = 300


class OpenAICompatibleProvider:
    """OpenAI 兼容协议的 provider。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """初始化 provider。

        Args:
            base_url: 服务端地址，形如 ``https://api.deepseek.com/v1``。
            api_key: 访问凭证。
            model: 模型名。
            timeout: 单次请求的超时秒数。
            transport: 可选的 httpx 传输层；生产环境留空，测试用它拦截请求。
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            transport=transport,
        )

    @property
    def chat_url(self) -> str:
        """对话接口地址。"""
        return f"{self.base_url}/chat/completions"

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """发起一轮对话，返回结构化结果。

        Args:
            messages: 对话历史，OpenAI 兼容形状。
            tools: 可供模型调用的工具声明（OpenAI function calling 形状）。
            tool_choice: 工具选择策略，如 "auto"。
            temperature: 采样温度。
            max_tokens: 最大生成 token 数。
            **kwargs: 其余透传给服务端的请求字段。

        Raises:
            LLMError: 网络异常、HTTP 错误状态码或响应结构异常。
        """
        payload: dict[str, Any] = {"model": self.model, "messages": list(messages)}
        if tools is not None:
            payload["tools"] = list(tools)
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        payload.update(kwargs)

        try:
            response = await self._client.post(self.chat_url, json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            # TimeoutException 是 RequestError 的子类，必须先捕获，
            # 否则超时会被误归成 NETWORK。
            raise LLMError(
                f"请求 {self.chat_url} 超时: {exc}",
                kind=LLMErrorKind.TIMEOUT,
                retryable=True,
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise _http_error(exc, self.chat_url) from exc
        except httpx.RequestError as exc:
            raise LLMError(
                f"请求 {self.chat_url} 失败: {exc}",
                kind=LLMErrorKind.NETWORK,
                retryable=True,
            ) from exc
        except ValueError as exc:
            raise LLMError(
                f"{self.chat_url} 返回的不是合法 JSON: {exc}",
                kind=LLMErrorKind.BAD_RESPONSE,
            ) from exc

        return _parse_response(data, self.chat_url, self.model)

    async def aclose(self) -> None:
        """关闭底层 HTTP 连接。"""
        await self._client.aclose()

    async def __aenter__(self) -> "OpenAICompatibleProvider":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


def _http_error(exc: httpx.HTTPStatusError, url: str) -> LLMError:
    """把 HTTP 状态码映射成带分类的 LLMError。

    Args:
        exc: httpx 抛出的状态码异常。
        url: 请求地址。

    Returns:
        与状态码对应的 LLMError。
    """
    status = exc.response.status_code
    detail = exc.response.text.strip()
    if len(detail) > MAX_ERROR_DETAIL:
        detail = detail[:MAX_ERROR_DETAIL] + "..."

    if status in (401, 403):
        kind, retryable = LLMErrorKind.AUTH, False
    elif status == 429:
        kind, retryable = LLMErrorKind.RATE_LIMIT, True
    elif status >= 500:
        kind, retryable = LLMErrorKind.UPSTREAM, True
    else:
        kind, retryable = LLMErrorKind.BAD_REQUEST, False

    return LLMError(
        f"HTTP {status} {url}: {detail}",
        kind=kind,
        retryable=retryable,
    )


def _parse_response(data: Any, url: str, fallback_model: str) -> ChatResponse:
    """把上游响应归一成内部 ChatResponse。

    Args:
        data: 上游返回的 JSON。
        url: 请求地址。
        fallback_model: 上游没回 model 时用它兜底。

    Returns:
        归一后的响应。

    Raises:
        LLMError: 响应结构异常。
    """
    message = _extract_message(data)
    if message is None:
        raise LLMError(
            f"{url} 响应结构异常，缺少 choices[0].message",
            kind=LLMErrorKind.BAD_RESPONSE,
        )

    return ChatResponse(
        content=message.get("content"),
        model=str(data.get("model") or fallback_model),
        tool_calls=_parse_tool_calls(message.get("tool_calls")),
        usage=_parse_usage(data.get("usage")),
        raw=data,
    )


def _extract_message(data: Any) -> dict[str, Any] | None:
    """取出 choices[0].message；结构对不上时返回 None。"""
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    return message if isinstance(message, dict) else None


def _parse_tool_calls(raw_calls: Any) -> tuple[ToolCallRequest, ...]:
    """解析 tool_calls；id 缺失时补占位 id，保证恒非空。"""
    if not isinstance(raw_calls, list):
        return ()

    calls: list[ToolCallRequest] = []
    for index, raw in enumerate(raw_calls):
        if not isinstance(raw, dict):
            continue
        function = raw.get("function")
        if not isinstance(function, dict):
            function = {}
        calls.append(
            ToolCallRequest(
                id=normalize_tool_call_id(str(raw.get("id") or ""), index),
                name=str(function.get("name") or ""),
                arguments=str(function.get("arguments") or ""),
            )
        )
    return tuple(calls)


def _parse_usage(raw_usage: Any) -> TokenUsage | None:
    """解析 usage；上游没返回时返回 None。"""
    if not isinstance(raw_usage, dict):
        return None
    return TokenUsage(
        prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
        completion_tokens=int(raw_usage.get("completion_tokens") or 0),
        total_tokens=int(raw_usage.get("total_tokens") or 0),
    )
