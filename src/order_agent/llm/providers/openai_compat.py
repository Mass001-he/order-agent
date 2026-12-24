"""OpenAI 兼容协议的后端实现。

deepseek / openai / qwen / ollama 都提供 OpenAI 兼容的
``POST {base_url}/chat/completions`` 接口，因此共用本实现。

本模块把上游响应归一成 llm.contracts 里的内部结构，
并把底层异常归一成 llm.errors 里的 LLMError，
调用方不需要知道各家协议的差异。

两种调用形态：
- ``complete()``：整包 JSON 响应；
- ``astream()``：SSE 流式响应（``stream: true``），产出增量文本与终态；
  上游忽略 ``stream`` 直接回整包 JSON 时自动降级为等价结果。

约束：本模块只做"发一次请求 + 翻译响应/异常"，
不做重试——重试是网关层（llm/retry.py）的职责。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

import httpx

from ...abort import AbortSignal
from ..contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    LLMStopReason,
    Message,
    StreamEvent,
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
        timeout: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """初始化 provider。

        Args:
            base_url: 服务端地址，形如 ``https://api.deepseek.com/v1``。
            api_key: 访问凭证。
            model: 模型名。
            timeout: 单次请求的超时秒数；由网关策略注入。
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
            signal: 本轮中止信号；检查点（发请求前 / 异常后 / 响应后）
                主动判断 aborted，提前以 stop_reason="aborted" 结束。
            **kwargs: 其余透传给服务端的请求字段。

        Raises:
            LLMError: 网络异常、HTTP 错误状态码或响应结构异常。
        """
        # 检查点 1：发请求前已中止，不再发请求
        if signal is not None and signal.aborted:
            return ChatResponse(
                content=None, model=self.model, stop_reason="aborted"
            )

        payload = self._build_payload(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

        try:
            response = await self._client.post(self.chat_url, json=payload)
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            # 检查点 2：中止导致在飞请求被断开/失败：按中止收束，不归类成链路故障
            if signal is not None and signal.aborted:
                return ChatResponse(
                    content=None, model=self.model, stop_reason="aborted"
                )
            raise _classify(exc, self.chat_url) from exc

        parsed = _parse_response(data, self.chat_url, self.model)
        # 检查点 3：响应已到但本轮已中止：保留内容，标记 aborted
        if signal is not None and signal.aborted:
            return replace(parsed, stop_reason="aborted")
        return parsed

    def _build_payload(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """组装对话请求体（complete / astream 共用）。

        Args:
            messages: 对话历史，OpenAI 兼容形状。
            tools: 工具声明；为 None 时不进 payload。
            tool_choice: 工具选择策略；为 None 时不进 payload。
            temperature: 采样温度；为 None 时不进 payload。
            max_tokens: 最大生成 token 数；为 None 时不进 payload。
            **kwargs: 其余字段原样透传。

        Returns:
            请求体字典。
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
        return payload

    async def astream(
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

        Args:
            messages: 对话历史，OpenAI 兼容形状。
            tools: 可供模型调用的工具声明（OpenAI function calling 形状）。
            tool_choice: 工具选择策略，如 "auto"。
            temperature: 采样温度。
            max_tokens: 最大生成 token 数。
            signal: 本轮中止信号；检查点（发请求前 / 每个 chunk 前 / 异常后）
                主动判断 aborted，提前以 stop_reason="aborted" 的终态收束。
            **kwargs: 其余透传给服务端的请求字段。

        Yields:
            ChatDelta（增量文本）或 ChatStreamEnd（终态）。

        Raises:
            LLMError: 网络异常、HTTP 错误状态码或响应结构异常。
        """
        # 检查点 1：发请求前已中止，不再发请求
        if signal is not None and signal.aborted:
            yield ChatStreamEnd(
                ChatResponse(content=None, model=self.model, stop_reason="aborted")
            )
            return

        payload = self._build_payload(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        # 分帧字段在 kwargs 透传之后强制写入，不允许被调用方覆盖
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

        accumulator = _StreamAccumulator(self.model)
        aborted = False
        try:
            async with self._client.stream(
                "POST", self.chat_url, json=payload
            ) as response:
                await _raise_stream_status(response)
                content_type = response.headers.get("content-type", "").lower()
                if "text/event-stream" not in content_type:
                    # 兼容降级：上游忽略 stream:true，直接回整包 JSON
                    await response.aread()
                    parsed = _parse_response(
                        response.json(), self.chat_url, self.model
                    )
                    # 检查点 3：响应已整包到达但本轮已中止：保留内容，标记 aborted
                    if signal is not None and signal.aborted:
                        parsed = replace(parsed, stop_reason="aborted")
                    if parsed.content:
                        yield ChatDelta(content=parsed.content)
                    yield ChatStreamEnd(parsed)
                    return

                async for line in response.aiter_lines():
                    if signal is not None and signal.aborted:
                        aborted = True
                        break
                    stripped = line.strip()
                    if not stripped or stripped.startswith(":"):
                        # 空行与 SSE 注释行
                        continue
                    if not stripped.startswith("data:"):
                        # event: / id: / retry: 等非数据行
                        continue
                    data_text = stripped[len("data:") :].strip()
                    if data_text == "[DONE]":
                        break
                    chunk = _parse_stream_chunk(data_text, self.chat_url)
                    delta_text = accumulator.feed(chunk)
                    if delta_text:
                        yield ChatDelta(content=delta_text)
        except Exception as exc:
            # 检查点 2：中止导致在飞请求被断开/失败：按中止收束，不归类成链路故障
            if signal is not None and signal.aborted:
                yield ChatStreamEnd(accumulator.build(aborted=True))
                return
            if isinstance(exc, LLMError):
                raise
            raise _classify(exc, self.chat_url) from exc

        # 检查点 4：流已结束但本轮已中止：保留已收内容，标记 aborted
        if aborted or (signal is not None and signal.aborted):
            yield ChatStreamEnd(accumulator.build(aborted=True))
            return
        yield ChatStreamEnd(accumulator.build())

    async def aclose(self) -> None:
        """关闭底层 HTTP 连接。"""
        await self._client.aclose()

    async def __aenter__(self) -> "OpenAICompatibleProvider":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


def _classify(exc: Exception, url: str) -> LLMError:
    """把底层异常归一成带分类的 LLMError。

    分类集中在这里，适配器不再在各个 except 分支里各写一套：
    否则新增一种异常就要改多个地方，分类口径迟早不一致。

    Args:
        exc: 底层异常。
        url: 请求地址。

    Returns:
        与异常性质对应的 LLMError。
    """
    if isinstance(exc, httpx.TimeoutException):
        # TimeoutException 是 RequestError 的子类，必须先判，
        # 否则超时会被误归成 NETWORK。
        return LLMError(
            f"请求 {url} 超时: {exc}",
            kind=LLMErrorKind.TIMEOUT,
            retryable=True,
        )
    if isinstance(exc, httpx.HTTPStatusError):
        return _http_error(exc, url)
    if isinstance(exc, httpx.RequestError):
        return LLMError(
            f"请求 {url} 失败: {exc}",
            kind=LLMErrorKind.NETWORK,
            retryable=True,
        )
    if isinstance(exc, ValueError):
        return LLMError(
            f"{url} 返回的不是合法 JSON: {exc}",
            kind=LLMErrorKind.BAD_RESPONSE,
        )
    # 认不出来：fail-closed，不重试
    return LLMError(
        f"请求 {url} 失败: {exc}",
        kind=LLMErrorKind.BAD_RESPONSE,
    )


async def _raise_stream_status(response: httpx.Response) -> None:
    """非 2xx 时先读完错误体再抛状态码异常。

    streaming 模式下响应体未读时 ``response.text`` 会抛 ``ResponseNotRead``，
    而 ``_http_error`` 依赖错误详情；所以只在失败分支读体。

    Args:
        response: 流式响应对象。

    Raises:
        httpx.HTTPStatusError: 非 2xx 状态码。
    """
    if response.is_success:
        return
    await response.aread()
    response.raise_for_status()


def _parse_stream_chunk(data_text: str, url: str) -> dict[str, Any]:
    """解析一条 SSE data 负载。

    Args:
        data_text: ``data:`` 后面的负载文本。
        url: 请求地址，用于错误信息。

    Returns:
        解析后的 chunk 字典。

    Raises:
        LLMError: 负载不是合法 JSON 对象。
    """
    try:
        chunk = json.loads(data_text)
    except ValueError as exc:
        raise LLMError(
            f"{url} 流式响应不是合法 JSON: {exc}",
            kind=LLMErrorKind.BAD_RESPONSE,
        ) from exc
    if not isinstance(chunk, dict):
        raise LLMError(
            f"{url} 流式响应结构异常，chunk 不是对象",
            kind=LLMErrorKind.BAD_RESPONSE,
        )
    return chunk


class _StreamAccumulator:
    """把流式 chunk 聚合成一次完整的 ChatResponse。"""

    def __init__(self, fallback_model: str) -> None:
        """初始化累加器。

        Args:
            fallback_model: 上游没回 model 时用它兜底。
        """
        self._fallback_model = fallback_model
        self._model = ""
        self._content: list[str] = []
        self._usage: TokenUsage | None = None
        self._finish_reason: Any = None
        self._chunks: list[dict[str, Any]] = []
        # index -> {id, name, arguments(分片列表)}
        self._tool_calls: dict[int, dict[str, Any]] = {}

    def feed(self, chunk: dict[str, Any]) -> str:
        """吸收一个 chunk，返回其中的增量文本（无文本时为空串）。

        Args:
            chunk: 上游返回的一个 SSE chunk。

        Returns:
            本 chunk 携带的增量文本；没有时为空串。
        """
        self._chunks.append(chunk)
        model = chunk.get("model")
        if isinstance(model, str) and model and not self._model:
            self._model = model
        usage = _parse_usage(chunk.get("usage"))
        if usage is not None:
            self._usage = usage

        delta_text = ""
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            first = choices[0]
            finish_reason = first.get("finish_reason")
            if finish_reason is not None:
                self._finish_reason = finish_reason
            delta = first.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str) and content:
                    self._content.append(content)
                    delta_text = content
                self._merge_tool_calls(delta.get("tool_calls"))
        return delta_text

    def _merge_tool_calls(self, raw_calls: Any) -> None:
        """按 index 聚合同一调用的分片（id/name 取首个非空，arguments 拼接）。"""
        if not isinstance(raw_calls, list):
            return
        for position, raw in enumerate(raw_calls):
            if not isinstance(raw, dict):
                continue
            index = raw.get("index")
            if not isinstance(index, int):
                index = position
            entry = self._tool_calls.setdefault(
                index, {"id": "", "name": "", "arguments": []}
            )
            raw_id = raw.get("id")
            if isinstance(raw_id, str) and raw_id.strip() and not entry["id"]:
                entry["id"] = raw_id
            function = raw.get("function")
            if isinstance(function, dict):
                name = function.get("name")
                if isinstance(name, str) and name and not entry["name"]:
                    entry["name"] = name
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    entry["arguments"].append(arguments)

    def build(self, *, aborted: bool = False) -> ChatResponse:
        """组装终态 ChatResponse。

        Args:
            aborted: 是否因中止收束；此时丢弃半截 tool_calls（参数不完整，禁止执行）。

        Returns:
            归一后的完整响应。
        """
        content = "".join(self._content) or None
        if aborted:
            stop_reason: LLMStopReason = "aborted"
            calls: tuple[ToolCallRequest, ...] = ()
        else:
            stop_reason = _map_stop_reason(self._finish_reason)
            calls = tuple(
                ToolCallRequest(
                    id=normalize_tool_call_id(entry["id"], index),
                    name=entry["name"],
                    arguments="".join(entry["arguments"]),
                )
                for index, entry in sorted(self._tool_calls.items())
            )
        return ChatResponse(
            content=content,
            model=self._model or self._fallback_model,
            tool_calls=calls,
            usage=self._usage,
            stop_reason=stop_reason,
            raw={"chunks": list(self._chunks)},
        )


def _parse_retry_after(raw: str | None) -> float | None:
    """解析 Retry-After 响应头。

    只支持"秒数"形式；HTTP-date 形式解析不了就当没给，
    反正本地还有一层退避兜底。

    Args:
        raw: 响应头原始值。

    Returns:
        建议等待的秒数；没有有效值时为 None。
    """
    if not raw:
        return None
    try:
        seconds = float(raw.strip())
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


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
    retry_after = _parse_retry_after(exc.response.headers.get("Retry-After"))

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
        retry_after_s=retry_after,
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
        stop_reason=_map_stop_reason(_extract_finish_reason(data)),
        raw=data,
    )


def _extract_finish_reason(data: Any) -> Any:
    """取出 choices[0].finish_reason；结构对不上时返回 None。"""
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    return first.get("finish_reason")


def _map_stop_reason(finish_reason: Any) -> LLMStopReason:
    """把 OpenAI 的 finish_reason 映射成内部 LLMStopReason（对齐 pi-ai 口径）。

    Args:
        finish_reason: 上游 choices[0].finish_reason。

    Returns:
        stop / length / tool_use / error 之一。
    """
    if finish_reason is None or finish_reason == "stop":
        return "stop"
    if finish_reason == "length":
        return "length"
    if finish_reason in ("tool_calls", "function_call"):
        return "tool_use"
    # content_filter 等其余值：按异常结束处理
    return "error"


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
