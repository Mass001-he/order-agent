"""llm/ 流式输出（astream）的单元测试。

分两部分：
1. OpenAICompatibleProvider.astream：SSE 解析、payload 分帧字段、整包降级、
   中止语义与错误映射（httpx.MockTransport 拦截请求，不联网）；
2. RetryingProvider.astream：首块前重试边界、usage 缺失兜底估算记账、
   中止/取消语义与协议违例兜底。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx
import pytest

from order_agent.abort import AbortController
from order_agent.llm.contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    Message,
    StreamEvent,
    TokenUsage,
    ToolCallRequest,
)
from order_agent.llm.errors import (
    LLMError,
    LLMErrorKind,
    LLMQuotaExceeded,
    LLMRetriesExhausted,
)
from order_agent.llm.policy import LLMRetryPolicy, LLMTokenPolicy
from order_agent.llm.providers import OpenAICompatibleProvider
from order_agent.llm.quota import LLMQuota, estimate_text_tokens
from order_agent.llm.retry import RetryingProvider

BASE_URL = "https://llm.test/v1"
MESSAGES: list[Message] = [{"role": "user", "content": "你好"}]
SSE_HEADERS = {"content-type": "text/event-stream; charset=utf-8"}


# ---------------------------------------------------------------- 装配辅助


def _provider(
    handler: Any,
    model: str = "test-model",
) -> OpenAICompatibleProvider:
    """构造一个走 MockTransport 的 provider。"""
    return OpenAICompatibleProvider(
        BASE_URL,
        "secret-key",
        model,
        transport=httpx.MockTransport(handler),
    )


def _sse_response(body: str) -> httpx.Response:
    """构造一个 200 的 SSE 响应。"""
    return httpx.Response(200, text=body, headers=SSE_HEADERS)


def _sse_body(*events: Any, done: bool = True) -> str:
    """把 chunk 字典 / 原始行拼成 SSE 文本；默认以 [DONE] 收尾。"""
    lines: list[str] = []
    for event in events:
        if isinstance(event, str):
            lines.append(event)
        else:
            lines.append("data: " + json.dumps(event, ensure_ascii=False))
    if done:
        lines.append("data: [DONE]")
    return "\n\n".join(lines) + "\n\n"


def _delta_chunk(
    content: str | None = None,
    *,
    model: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """构造一个流式 chunk。"""
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    chunk: dict[str, Any] = {
        "choices": [{"delta": delta, "finish_reason": finish_reason}]
    }
    if model is not None:
        chunk["model"] = model
    return chunk


def _usage_chunk(prompt: int = 11, completion: int = 7) -> dict[str, Any]:
    """构造一个只带 usage 的收尾 chunk（choices 为空列表）。"""
    return {
        "choices": [],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


async def _collect(stream: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    """收齐一个流式事件序列。"""
    return [event async for event in stream]


def _run_stream(provider: Any, **kwargs: Any) -> list[StreamEvent]:
    """跑一次流式调用并收齐事件。"""
    return asyncio.run(_collect(provider.astream(MESSAGES, **kwargs)))


def _split(events: list[StreamEvent]) -> tuple[list[str], ChatResponse]:
    """拆出增量文本序列与唯一的终态响应；终态必须在最后。"""
    deltas = [event.content for event in events if isinstance(event, ChatDelta)]
    ends = [event for event in events if isinstance(event, ChatStreamEnd)]
    assert len(ends) == 1
    assert isinstance(events[-1], ChatStreamEnd)
    return deltas, ends[0].response


# ============================================================ Provider：SSE


def test_stream_payload_forces_stream_flags_and_keeps_field_rules() -> None:
    """astream 强制写入分帧字段（不可被 kwargs 覆盖）；其余字段规则同 complete。"""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return _sse_response(_sse_body(_delta_chunk("好")))

    provider = _provider(handler)
    _run_stream(
        provider,
        top_p=0.9,
        stream=False,
        stream_options={"include_usage": False},
    )

    payload = captured["payload"]
    assert payload["model"] == "test-model"
    assert payload["messages"] == MESSAGES
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    # 未声明的 kwargs 透传
    assert payload["top_p"] == 0.9
    # 可选字段为 None 时不进 payload（规则同 complete）
    for omitted in ("tools", "tool_choice", "temperature", "max_tokens"):
        assert omitted not in payload


def test_stream_payload_sends_given_optional_fields() -> None:
    """给了 tools / tool_choice / temperature / max_tokens 就原样传给上游。"""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return _sse_response(_sse_body(_delta_chunk("好")))

    tools = [
        {
            "type": "function",
            "function": {"name": "local_get_user_location", "parameters": {}},
        }
    ]
    provider = _provider(handler)
    _run_stream(
        provider,
        tools=tools,
        tool_choice="auto",
        temperature=0.2,
        max_tokens=256,
    )

    payload = captured["payload"]
    assert payload["tools"] == tools
    assert payload["tool_choice"] == "auto"
    assert payload["temperature"] == 0.2
    assert payload["max_tokens"] == 256


def test_stream_text_chunks_concatenate_into_terminal_response() -> None:
    """多 chunk 文本按序产出增量；终态为全文 + model + usage + raw chunks。"""
    c1 = _delta_chunk("你", model="upstream-model")
    c2 = _delta_chunk("好", model="upstream-model")
    c3 = _delta_chunk("呀", model="upstream-model")
    c4 = _delta_chunk("", finish_reason="stop", model="upstream-model")
    usage = _usage_chunk()
    provider = _provider(lambda request: _sse_response(_sse_body(c1, c2, c3, c4, usage)))

    events = _run_stream(provider)

    deltas, response = _split(events)
    assert deltas == ["你", "好", "呀"]
    assert response.content == "你好呀"
    assert response.model == "upstream-model"
    assert response.usage == TokenUsage(
        prompt_tokens=11,
        completion_tokens=7,
        total_tokens=18,
    )
    assert response.stop_reason == "stop"
    assert response.tool_calls == ()
    assert response.raw == {"chunks": [c1, c2, c3, c4, usage]}


def test_stream_tool_calls_are_aggregated_by_index() -> None:
    """tool_calls 按 index 聚合：arguments 逐片拼接、缺 id 补占位、纯工具无文本。"""
    c1 = _delta_chunk(
        tool_calls=[
            {
                "index": 0,
                "id": "call-1",
                "function": {
                    "name": "local_get_user_location",
                    "arguments": '{"ci',
                },
            }
        ]
    )
    c2 = _delta_chunk(
        tool_calls=[
            {"index": 0, "function": {"arguments": 'ty":"北京"}'}},
        ]
    )
    c3 = _delta_chunk(
        tool_calls=[
            {"index": 1, "function": {"name": "local_list_menu", "arguments": "{}"}},
        ]
    )
    c4 = _delta_chunk(finish_reason="tool_calls")
    provider = _provider(lambda request: _sse_response(_sse_body(c1, c2, c3, c4)))

    events = _run_stream(provider)

    deltas, response = _split(events)
    assert deltas == []
    assert response.content is None
    assert response.stop_reason == "tool_use"
    assert response.tool_calls == (
        ToolCallRequest(
            id="call-1",
            name="local_get_user_location",
            arguments='{"city":"北京"}',
        ),
        ToolCallRequest(id="call_1", name="local_list_menu", arguments="{}"),
    )


def test_stream_tool_call_name_uses_first_non_empty_chunk() -> None:
    """name 缺失时可从后续 chunk 补齐；已拿到首个非空值后不再被覆盖。"""
    c1 = _delta_chunk(
        tool_calls=[
            {"index": 0, "id": "call-1", "function": {"arguments": ""}},
        ]
    )
    c2 = _delta_chunk(
        tool_calls=[
            {"index": 0, "function": {"name": "local_demo", "arguments": "{}"}},
        ]
    )
    c3 = _delta_chunk(
        tool_calls=[
            {"index": 0, "function": {"name": "should_not_override"}},
        ]
    )
    c4 = _delta_chunk(finish_reason="tool_calls")
    provider = _provider(lambda request: _sse_response(_sse_body(c1, c2, c3, c4)))

    _, response = _split(_run_stream(provider))

    assert response.tool_calls == (
        ToolCallRequest(id="call-1", name="local_demo", arguments="{}"),
    )


def test_stream_ignores_empty_comment_and_non_data_lines() -> None:
    """空行 / 注释行 / event、id、retry 行被忽略；[DONE] 之后不再处理。"""
    body = (
        "\n".join(
            [
                ": keep-alive",
                "event: message",
                "id: 1",
                "retry: 1000",
                "",
                "data: " + json.dumps(_delta_chunk("你好"), ensure_ascii=False),
                "",
                "data: [DONE]",
                "",
                "data: " + json.dumps(_delta_chunk("不应出现"), ensure_ascii=False),
            ]
        )
        + "\n"
    )
    provider = _provider(lambda request: _sse_response(body))

    events = _run_stream(provider)

    deltas, response = _split(events)
    assert deltas == ["你好"]
    assert response.content == "你好"


def test_stream_invalid_json_chunk_maps_to_bad_response() -> None:
    """SSE data 负载不是合法 JSON 时归成 BAD_RESPONSE（不可重试）。"""
    provider = _provider(lambda request: _sse_response(_sse_body("data: not-json")))

    with pytest.raises(LLMError) as excinfo:
        _run_stream(provider)

    assert excinfo.value.kind is LLMErrorKind.BAD_RESPONSE
    assert excinfo.value.retryable is False


def test_stream_eof_without_finish_reason_defaults_to_stop() -> None:
    """没有 finish_reason 且没等到 [DONE] 就 EOF：按 stop 收尾，model 用配置兜底。"""
    body = "data: " + json.dumps(_delta_chunk("嗨"), ensure_ascii=False) + "\n"
    provider = _provider(lambda request: _sse_response(body))

    deltas, response = _split(_run_stream(provider))

    assert deltas == ["嗨"]
    assert response.content == "嗨"
    assert response.stop_reason == "stop"
    assert response.model == "test-model"


@pytest.mark.parametrize(
    ("status", "kind", "retryable"),
    [
        (401, LLMErrorKind.AUTH, False),
        (429, LLMErrorKind.RATE_LIMIT, True),
        (500, LLMErrorKind.UPSTREAM, True),
    ],
)
def test_stream_http_error_reads_body_before_classifying(
    status: int,
    kind: LLMErrorKind,
    retryable: bool,
) -> None:
    """流式模式下非 2xx：先读完错误体，错误详情与分类跟 complete 一致。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": "boom"})

    provider = _provider(handler)

    with pytest.raises(LLMError) as excinfo:
        _run_stream(provider)

    assert excinfo.value.kind is kind
    assert excinfo.value.retryable is retryable
    message = str(excinfo.value)
    assert str(status) in message
    assert "boom" in message


def test_stream_falls_back_to_whole_json_response() -> None:
    """上游忽略 stream:true 回整包 JSON：一个 delta + 与 complete 等价的终态。"""
    body = {
        "model": "test-model",
        "choices": [
            {
                "message": {"role": "assistant", "content": "整包回复"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    provider = _provider(lambda request: httpx.Response(200, json=body))

    events = _run_stream(provider)
    expected = asyncio.run(provider.complete(MESSAGES))

    deltas, response = _split(events)
    assert deltas == ["整包回复"]
    assert response.content == expected.content == "整包回复"
    assert response.model == expected.model
    assert response.usage == expected.usage
    assert response.tool_calls == expected.tool_calls
    assert response.stop_reason == expected.stop_reason == "stop"


def test_stream_aborted_before_request_emits_only_aborted_terminal() -> None:
    """发请求前已中止：不发请求，只产出一个 aborted 终态。"""
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _sse_response(_sse_body(_delta_chunk("不应到达")))

    controller = AbortController()
    controller.abort("ctrl+c")
    provider = _provider(handler)

    events = _run_stream(provider, signal=controller.signal)

    assert calls == []
    deltas, response = _split(events)
    assert deltas == []
    assert response.content is None
    assert response.stop_reason == "aborted"
    assert response.model == "test-model"


def test_stream_abort_mid_stream_keeps_partial_text_and_drops_tool_calls() -> None:
    """流中中止：保留已收增量文本，丢弃半截 tool_calls（参数不完整禁止执行）。"""
    first = _delta_chunk(
        "说到一半",
        tool_calls=[
            {
                "index": 0,
                "id": "c1",
                "function": {"name": "local_demo", "arguments": '{"a":'},
            }
        ],
    )
    body = _sse_body(
        first,
        _delta_chunk("后面的不该出现"),
        _delta_chunk(finish_reason="tool_calls"),
    )

    async def scenario() -> tuple[StreamEvent, list[StreamEvent]]:
        controller = AbortController()
        provider = _provider(lambda request: _sse_response(body))
        stream = provider.astream(MESSAGES, signal=controller.signal)
        head = await stream.__anext__()
        controller.abort("ctrl+c")
        rest = await _collect(stream)
        return head, rest

    head, rest = asyncio.run(scenario())

    assert head == ChatDelta(content="说到一半")
    deltas, response = _split(rest)
    assert deltas == []
    assert response.content == "说到一半"
    assert response.stop_reason == "aborted"
    assert response.tool_calls == ()


# ============================================================ 网关：重试与记账


class StubProvider:
    """可编程的流式假 provider。

    脚本每项要么是异常（整次调用抛错），要么是事件列表——
    列表里的元素也可以是异常，模拟"吐出部分 delta 后断流"。
    """

    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.model = "stub-model"
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> ChatResponse:  # pragma: no cover - 流式测试不走 complete
        """网关流式路径不应调用 complete。"""
        raise AssertionError("网关流式路径不应调用 complete")

    async def astream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        signal: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """记录请求参数，按脚本产出事件或抛异常。"""
        self.calls.append({"messages": list(messages), "max_tokens": max_tokens})
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        for element in item:
            if isinstance(element, BaseException):
                raise element
            yield element

    async def aclose(self) -> None:
        """释放资源。"""
        return None


def _quota(
    *,
    retry: LLMRetryPolicy | None = None,
    token: LLMTokenPolicy | None = None,
) -> LLMQuota:
    """构造测试用配额账本：默认退避极短，测试不耗时。"""
    return LLMQuota(
        retry_policy=retry
        or LLMRetryPolicy(
            jitter=False,
            backoff_s=0.01,
            max_backoff_s=0.02,
            rate_limit_backoff_s=0.01,
            timeout_s=1.0,
            deadline_s=10.0,
        ),
        token_policy=token,
    )


def _timeout_error() -> LLMError:
    """构造一个可重试的超时异常。"""
    return LLMError("上游超时", kind=LLMErrorKind.TIMEOUT, retryable=True)


def _ok_events(
    text: str = "你好",
    *,
    usage: TokenUsage | None = None,
) -> list[StreamEvent]:
    """构造一次成功的流式事件序列。"""
    return [
        ChatDelta(content=text),
        ChatStreamEnd(
            ChatResponse(content=text, model="stub-model", usage=usage)
        ),
    ]


def test_gateway_passes_events_through_and_charges_usage() -> None:
    """正常流：增量与终态原样透传；终态 usage 记进会话账与轮次账。"""
    usage = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    provider = StubProvider([_ok_events("你好", usage=usage)])
    gateway = RetryingProvider(provider, _quota())

    events = asyncio.run(_collect(gateway.astream(MESSAGES)))

    deltas, response = _split(events)
    assert deltas == ["你好"]
    assert response.usage == usage
    assert len(provider.calls) == 1
    # 调用方没传 max_tokens 时用策略默认值（与 complete 一致）
    assert provider.calls[0]["max_tokens"] == LLMTokenPolicy().max_tokens
    assert gateway.quota.session_tokens == 15
    assert gateway.quota.turn_tokens == 15


def test_gateway_preflight_quota_rejects_before_any_event() -> None:
    """上下文超限：预检即拒绝，零事件零请求。"""
    provider = StubProvider([_ok_events()])
    gateway = RetryingProvider(
        provider,
        _quota(token=LLMTokenPolicy(context_tokens=1)),
    )

    with pytest.raises(LLMQuotaExceeded) as excinfo:
        asyncio.run(_collect(gateway.astream(MESSAGES)))

    assert excinfo.value.scope == "context"
    assert provider.calls == []
    assert gateway.quota.session_tokens == 0


def test_gateway_retries_failure_before_first_delta() -> None:
    """首块前的可重试失败照常重试；成功增量只出现一次，重试次数记账。"""
    provider = StubProvider([_timeout_error(), _ok_events("好")])
    gateway = RetryingProvider(provider, _quota())

    events = asyncio.run(_collect(gateway.astream(MESSAGES)))

    deltas, response = _split(events)
    assert deltas == ["好"]
    assert response.content == "好"
    assert len(provider.calls) == 2
    assert gateway.quota.retries_used == 1


def test_gateway_non_retryable_failure_before_first_delta_raises() -> None:
    """首块前的不可重试失败原样上抛，不记账。"""
    auth = LLMError("凭证无效", kind=LLMErrorKind.AUTH, retryable=False)
    provider = StubProvider([auth])
    gateway = RetryingProvider(provider, _quota())

    with pytest.raises(LLMError) as excinfo:
        asyncio.run(_collect(gateway.astream(MESSAGES)))

    assert excinfo.value is auth
    assert len(provider.calls) == 1
    assert gateway.quota.session_tokens == 0


def test_gateway_stream_interrupted_after_first_delta_is_not_retried() -> None:
    """首块后断流：不重试、不扣重试预算，转 error 终态保留部分文本并保守记账。"""
    broken = LLMError("连接断开", kind=LLMErrorKind.NETWORK, retryable=True)
    provider = StubProvider(
        [
            [ChatDelta(content="说到"), ChatDelta(content="一半"), broken],
            _ok_events("不应重试"),
        ]
    )
    gateway = RetryingProvider(provider, _quota())

    events = asyncio.run(_collect(gateway.astream(MESSAGES)))

    deltas, response = _split(events)
    assert deltas == ["说到", "一半"]
    assert response.stop_reason == "error"
    assert response.content == "说到一半"
    assert response.model == "stub-model"
    assert response.raw == {"error": "连接断开"}
    assert len(provider.calls) == 1
    assert gateway.quota.retries_used == 0
    # NETWORK 可能已被上游计费：按预估输入成本保守记账
    assert (
        gateway.quota.session_tokens
        == LLMQuota().estimate_prompt_tokens(MESSAGES)
    )


def test_gateway_aborted_before_request_never_calls_base() -> None:
    """请求前已中止：不调用底层 provider，只产出 aborted 终态。"""
    controller = AbortController()
    controller.abort("ctrl+c")
    provider = StubProvider([])
    gateway = RetryingProvider(provider, _quota())

    events = asyncio.run(
        _collect(gateway.astream(MESSAGES, signal=controller.signal))
    )

    assert provider.calls == []
    assert events == [
        ChatStreamEnd(
            ChatResponse(content=None, model="stub-model", stop_reason="aborted")
        )
    ]


def test_gateway_abort_during_backoff_yields_aborted_terminal() -> None:
    """退避期间中止：立即产出 aborted 终态，不再发起下一次尝试。"""
    policy = LLMRetryPolicy(
        jitter=False,
        backoff_s=5.0,
        max_backoff_s=10.0,
        timeout_s=1.0,
        deadline_s=100.0,
    )
    provider = StubProvider([_timeout_error()])
    gateway = RetryingProvider(provider, _quota(retry=policy))

    async def scenario() -> list[StreamEvent]:
        controller = AbortController()
        loop = asyncio.get_running_loop()
        loop.call_later(0.02, controller.abort, "ctrl+c")
        return await _collect(
            gateway.astream(MESSAGES, signal=controller.signal)
        )

    events = asyncio.run(scenario())

    assert events == [
        ChatStreamEnd(
            ChatResponse(content=None, model="stub-model", stop_reason="aborted")
        )
    ]
    assert len(provider.calls) == 1
    # take_retry 发生在退避之前：预算已扣，但不会再尝试
    assert gateway.quota.retries_used == 1


class _AbortingProvider:
    """吐出半截文本后由测试触发中止并抛出 LLMError 的假 provider。"""

    def __init__(self, controller: AbortController) -> None:
        self.model = "stub-model"
        self.calls = 0
        self._controller = controller

    async def astream(
        self,
        messages: Sequence[Message],
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """产出半截文本，触发中止后抛错。"""
        self.calls += 1
        yield ChatDelta(content="半截")
        self._controller.abort("ctrl+c")
        raise LLMError("连接被断开", kind=LLMErrorKind.NETWORK, retryable=True)

    async def aclose(self) -> None:
        """释放资源。"""
        return None


def test_gateway_aborted_error_mid_stream_yields_aborted_with_partial() -> None:
    """流中出错且本轮已中止：按中止收束（保留部分文本），不当故障记账。"""
    controller = AbortController()
    provider = _AbortingProvider(controller)
    gateway = RetryingProvider(provider, _quota())

    events = asyncio.run(
        _collect(gateway.astream(MESSAGES, signal=controller.signal))
    )

    deltas, response = _split(events)
    assert deltas == ["半截"]
    assert response.stop_reason == "aborted"
    assert response.content == "半截"
    assert provider.calls == 1
    assert gateway.quota.retries_used == 0
    assert gateway.quota.session_tokens == 0


def test_gateway_estimates_usage_when_upstream_omits_it() -> None:
    """上游没回 usage：按 prompt 预估 + 收到文本粗估兜底记账，护栏不失效。"""
    provider = StubProvider([_ok_events("你好", usage=None)])
    gateway = RetryingProvider(provider, _quota())

    asyncio.run(_collect(gateway.astream(MESSAGES)))

    expected_prompt = LLMQuota().estimate_prompt_tokens(MESSAGES)
    expected_total = expected_prompt + estimate_text_tokens("你好")
    assert gateway.quota.session_tokens == expected_total
    assert gateway.quota.turn_tokens == expected_total


def test_gateway_estimate_covers_tool_call_arguments() -> None:
    """兜底估算把 tool_call 的 name 与 arguments 也算进 completion。"""
    call = ToolCallRequest(id="c1", name="local_demo", arguments='{"a": 1}')
    response = ChatResponse(content=None, model="stub-model", tool_calls=(call,))
    provider = StubProvider([[ChatStreamEnd(response)]])
    gateway = RetryingProvider(provider, _quota())

    asyncio.run(_collect(gateway.astream(MESSAGES)))

    expected_prompt = LLMQuota().estimate_prompt_tokens(MESSAGES)
    expected_completion = estimate_text_tokens("local_demo") + estimate_text_tokens(
        '{"a": 1}'
    )
    assert gateway.quota.session_tokens == expected_prompt + expected_completion


def test_gateway_exhausted_retries_raise_before_first_delta() -> None:
    """首块前重试次数耗尽：抛 LLMRetriesExhausted，携带最后一次失败原因。"""
    policy = LLMRetryPolicy(
        max_retries=1,
        jitter=False,
        backoff_s=0.01,
        max_backoff_s=0.02,
        rate_limit_backoff_s=0.01,
        timeout_s=1.0,
        deadline_s=10.0,
    )
    first, second = _timeout_error(), _timeout_error()
    provider = StubProvider([first, second])
    gateway = RetryingProvider(provider, _quota(retry=policy))

    with pytest.raises(LLMRetriesExhausted) as excinfo:
        asyncio.run(_collect(gateway.astream(MESSAGES)))

    assert excinfo.value.attempts == 2
    assert excinfo.value.cause is second
    assert len(provider.calls) == 2


def test_gateway_retry_budget_stops_stream_retrying() -> None:
    """会话级重试预算耗尽：抛 LLMQuotaExceeded(retry_budget)，不再空转。"""
    policy = LLMRetryPolicy(
        max_retries=5,
        retry_budget=1,
        jitter=False,
        backoff_s=0.01,
        max_backoff_s=0.02,
        rate_limit_backoff_s=0.01,
        timeout_s=1.0,
        deadline_s=10.0,
    )
    provider = StubProvider([_timeout_error(), _timeout_error()])
    gateway = RetryingProvider(provider, _quota(retry=policy))

    with pytest.raises(LLMQuotaExceeded) as excinfo:
        asyncio.run(_collect(gateway.astream(MESSAGES)))

    assert excinfo.value.scope == "retry_budget"
    assert len(provider.calls) == 2


def test_gateway_deadline_stops_stream_retrying() -> None:
    """单次调用总时长上限到了就停止重试（与 complete 口径一致）。"""
    policy = LLMRetryPolicy(
        max_retries=5,
        jitter=False,
        backoff_s=0.5,
        max_backoff_s=1.0,
        timeout_s=0.05,
        deadline_s=0.1,
    )
    provider = StubProvider([_timeout_error(), _timeout_error()])
    gateway = RetryingProvider(provider, _quota(retry=policy))

    with pytest.raises(LLMRetriesExhausted) as excinfo:
        asyncio.run(_collect(gateway.astream(MESSAGES)))

    assert "总时长上限" in str(excinfo.value)
    assert len(provider.calls) == 1


def test_gateway_cancellation_is_not_swallowed() -> None:
    """取消必须往上传播，不能被当成普通失败重试。"""
    provider = StubProvider([asyncio.CancelledError()])
    gateway = RetryingProvider(provider, _quota())

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_collect(gateway.astream(MESSAGES)))

    assert len(provider.calls) == 1


def test_gateway_stream_without_terminal_event_is_handled() -> None:
    """底层协议违例（没产终态就结束）：已吐字转 error 终态，未吐字按 BAD_RESPONSE 上抛。"""
    provider = StubProvider([[ChatDelta(content="有字")], []])
    gateway = RetryingProvider(provider, _quota())

    events = asyncio.run(_collect(gateway.astream(MESSAGES)))
    deltas, response = _split(events)
    assert deltas == ["有字"]
    assert response.stop_reason == "error"
    assert response.content == "有字"
    assert response.raw == {"error": "stream ended without terminal event"}

    with pytest.raises(LLMError) as excinfo:
        asyncio.run(_collect(gateway.astream(MESSAGES)))
    assert excinfo.value.kind is LLMErrorKind.BAD_RESPONSE
    assert len(provider.calls) == 2
