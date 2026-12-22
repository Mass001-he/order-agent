"""llm/ 接入层的单元测试。

用 httpx.MockTransport 拦截请求，不联网、不消耗额度。
覆盖：payload 组装、响应解析、tool_call id 归一化、异常映射与 retryable 标记、
以及 create_llm 的配置校验。
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from order_agent.config import ConfigurationError, Settings
from order_agent.llm import create_llm
from order_agent.llm.contracts import (
    ChatResponse,
    LLMProvider,
    TokenUsage,
    ToolCallRequest,
    normalize_tool_call_id,
    to_assistant_message,
)
from order_agent.llm.errors import LLMError, LLMErrorKind
from order_agent.llm.providers import OpenAICompatibleProvider
from order_agent.llm.retry import RetryingProvider

BASE_URL = "https://llm.test/v1"
CHAT_URL = f"{BASE_URL}/chat/completions"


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


def _ok(payload: dict[str, Any]) -> httpx.Response:
    """构造一个 200 响应。"""
    return httpx.Response(200, json=payload)


def _text_body(content: str = "您好") -> dict[str, Any]:
    """构造一个纯文本响应体。"""
    return {
        "model": "test-model",
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
        },
    }


def _call(
    handler: Any,
    messages: list[dict[str, Any]],
    **kwargs: Any,
) -> Any:
    """跑一次 complete，并把请求内容交给回调观察。"""
    provider = _provider(handler)
    return asyncio.run(
        provider.complete(messages=messages, **kwargs)  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------- payload


def test_payload_contains_model_messages_and_auth_header() -> None:
    """请求带上 model、messages 与 Bearer 凭证。"""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return _ok(_text_body())

    _call(handler, [{"role": "user", "content": "你好"}])

    assert captured["url"] == CHAT_URL
    assert captured["auth"] == "Bearer secret-key"
    assert captured["payload"]["model"] == "test-model"
    assert captured["payload"]["messages"] == [{"role": "user", "content": "你好"}]


def test_optional_fields_are_omitted_when_none() -> None:
    """tools / tool_choice / temperature / max_tokens 为 None 时不进 payload。"""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return _ok(_text_body())

    _call(handler, [{"role": "user", "content": "你好"}])

    payload = captured["payload"]
    assert "tools" not in payload
    assert "tool_choice" not in payload
    assert "temperature" not in payload
    assert "max_tokens" not in payload


def test_optional_fields_are_sent_when_given() -> None:
    """给了值就原样传给上游。"""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return _ok(_text_body())

    tools = [
        {
            "type": "function",
            "function": {"name": "local_get_user_location", "parameters": {}},
        }
    ]
    _call(
        handler,
        [{"role": "user", "content": "你好"}],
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


def test_extra_kwargs_are_passed_through() -> None:
    """未声明的关键字参数原样透传给上游。"""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return _ok(_text_body())

    _call(handler, [{"role": "user", "content": "你好"}], top_p=0.9)

    assert captured["payload"]["top_p"] == 0.9


# ---------------------------------------------------------------- 响应解析


def test_response_is_parsed_into_chat_response() -> None:
    """文本回复被解析成 ChatResponse，带上模型名与 token 用量。"""
    response = _call(lambda request: _ok(_text_body("推荐生椰拿铁")), [])

    assert response.content == "推荐生椰拿铁"
    assert response.model == "test-model"
    assert response.tool_calls == ()
    assert response.usage == TokenUsage(
        prompt_tokens=11,
        completion_tokens=7,
        total_tokens=18,
    )


def test_model_falls_back_to_configured_model() -> None:
    """上游没回 model 时用配置里的模型名兜底。"""
    body = _text_body()
    body.pop("model")

    response = _call(lambda request: _ok(body), [])

    assert response.model == "test-model"


def test_usage_is_none_when_upstream_omits_it() -> None:
    """上游没返回 usage 时为 None。"""
    body = _text_body()
    body.pop("usage")

    response = _call(lambda request: _ok(body), [])

    assert response.usage is None


def test_tool_calls_are_parsed() -> None:
    """工具调用被解析成 ToolCallRequest 列表。"""
    body = {
        "model": "test-model",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "local_get_user_location",
                                "arguments": '{"city": "北京"}',
                            },
                        }
                    ],
                }
            }
        ],
    }

    response = _call(lambda request: _ok(body), [])

    assert response.content is None
    assert response.tool_calls == (
        ToolCallRequest(
            id="call-1",
            name="local_get_user_location",
            arguments='{"city": "北京"}',
        ),
    )


def test_missing_tool_call_id_gets_placeholder() -> None:
    """上游漏掉 id 时补一个占位 id，保证与回执一一对应。"""
    body = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"function": {"name": "a", "arguments": "{}"}},
                        {"id": "  ", "function": {"name": "b", "arguments": "{}"}},
                    ],
                }
            }
        ]
    }

    response = _call(lambda request: _ok(body), [])

    assert [call.id for call in response.tool_calls] == ["call_0", "call_1"]
    assert all(call.id for call in response.tool_calls)


def test_raw_response_is_preserved() -> None:
    """原始响应体保留在 raw 字段里，便于排障与计费。"""
    body = _text_body()

    response = _call(lambda request: _ok(body), [])

    assert response.raw == body


# ---------------------------------------------------------------- 异常映射


@pytest.mark.parametrize(
    ("status", "kind", "retryable"),
    [
        (401, LLMErrorKind.AUTH, False),
        (403, LLMErrorKind.AUTH, False),
        (429, LLMErrorKind.RATE_LIMIT, True),
        (400, LLMErrorKind.BAD_REQUEST, False),
        (404, LLMErrorKind.BAD_REQUEST, False),
        (500, LLMErrorKind.UPSTREAM, True),
        (503, LLMErrorKind.UPSTREAM, True),
    ],
)
def test_http_status_maps_to_error_kind(
    status: int,
    kind: LLMErrorKind,
    retryable: bool,
) -> None:
    """HTTP 状态码映射到错误分类与 retryable 标记。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": "boom"})

    provider = _provider(handler)

    with pytest.raises(LLMError) as excinfo:
        asyncio.run(provider.complete(messages=[{"role": "user", "content": "x"}]))

    assert excinfo.value.kind is kind
    assert excinfo.value.retryable is retryable
    assert str(status) in str(excinfo.value)


def test_error_detail_is_truncated() -> None:
    """错误详情过长时截断，避免日志被撑爆。"""
    long_text = "x" * 5000

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=long_text)

    provider = _provider(handler)

    with pytest.raises(LLMError) as excinfo:
        asyncio.run(provider.complete(messages=[{"role": "user", "content": "x"}]))

    message = str(excinfo.value)
    assert len(message) < 1000
    assert "..." in message


def test_timeout_maps_to_timeout_kind() -> None:
    """超时被归成 TIMEOUT，而不是笼统的 NETWORK。"""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    provider = _provider(handler)

    with pytest.raises(LLMError) as excinfo:
        asyncio.run(provider.complete(messages=[{"role": "user", "content": "x"}]))

    assert excinfo.value.kind is LLMErrorKind.TIMEOUT
    assert excinfo.value.retryable is True


def test_network_error_maps_to_network_kind() -> None:
    """连接不上上游归成 NETWORK。"""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    provider = _provider(handler)

    with pytest.raises(LLMError) as excinfo:
        asyncio.run(provider.complete(messages=[{"role": "user", "content": "x"}]))

    assert excinfo.value.kind is LLMErrorKind.NETWORK
    assert excinfo.value.retryable is True


def test_invalid_json_maps_to_bad_response() -> None:
    """返回的不是合法 JSON 时归成 BAD_RESPONSE。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not a json")

    provider = _provider(handler)

    with pytest.raises(LLMError) as excinfo:
        asyncio.run(provider.complete(messages=[{"role": "user", "content": "x"}]))

    assert excinfo.value.kind is LLMErrorKind.BAD_RESPONSE
    assert excinfo.value.retryable is False


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": []},
        {"choices": [{"message": "not a dict"}]},
    ],
)
def test_unexpected_structure_maps_to_bad_response(body: dict[str, Any]) -> None:
    """响应结构对不上时归成 BAD_RESPONSE。"""
    provider = _provider(lambda request: _ok(body))

    with pytest.raises(LLMError) as excinfo:
        asyncio.run(provider.complete(messages=[{"role": "user", "content": "x"}]))

    assert excinfo.value.kind is LLMErrorKind.BAD_RESPONSE


# ---------------------------------------------------------------- 工厂


def test_create_llm_returns_retrying_provider() -> None:
    """deepseek 走 OpenAI 兼容协议，并被网关包一层重试与配额。"""
    settings = Settings(
        llm_provider="deepseek",
        deepseek_api_key="key",
        deepseek_base_url="https://api.deepseek.com/v1",
        deepseek_model="deepseek-chat",
    )

    provider = create_llm(settings)

    assert isinstance(provider, RetryingProvider)
    assert isinstance(provider, LLMProvider)
    assert provider.model == "deepseek-chat"

    base = provider._base
    assert isinstance(base, OpenAICompatibleProvider)
    assert base.chat_url == "https://api.deepseek.com/v1/chat/completions"


def test_create_llm_injects_timeout_into_provider() -> None:
    """单次尝试的超时由策略注入，不再硬编码在适配器里。"""
    settings = Settings(
        llm_provider="deepseek",
        deepseek_api_key="key",
        llm_timeout_s=12.0,
    )

    provider = create_llm(settings)

    base = provider._base
    assert isinstance(base, OpenAICompatibleProvider)
    assert base._client.timeout == httpx.Timeout(12.0)


def test_create_llm_rejects_unknown_provider() -> None:
    """未知 provider 直接报错。"""
    settings = Settings(llm_provider="unknown-vendor")

    with pytest.raises(ValueError, match="未知的 LLM_PROVIDER"):
        create_llm(settings)


def test_create_llm_requires_api_key() -> None:
    """缺 api_key 时报配置错误。"""
    settings = Settings(llm_provider="deepseek", deepseek_api_key=None)

    with pytest.raises(ConfigurationError, match="DEEPSEEK_API_KEY"):
        create_llm(settings)


def test_create_llm_raises_for_anthropic() -> None:
    """anthropic 还没适配，明确报错而不是静默走错协议。"""
    settings = Settings(llm_provider="anthropic", anthropic_api_key="key")

    with pytest.raises(NotImplementedError, match="anthropic"):
        create_llm(settings)


# ---------------------------------------------------------------- 契约辅助


def test_normalize_tool_call_id() -> None:
    """空 id 补占位，非空 id 原样返回。"""
    assert normalize_tool_call_id("", 0) == "call_0"
    assert normalize_tool_call_id("   ", 3) == "call_3"
    assert normalize_tool_call_id(" call-1 ", 0) == "call-1"


def test_to_assistant_message_omits_none_content() -> None:
    """content 为 None 时不带 content 键。"""
    message = to_assistant_message(ChatResponse(content=None))

    assert message == {"role": "assistant"}


def test_to_assistant_message_includes_tool_calls() -> None:
    """tool_calls 被转成 OpenAI 形状，id 恒非空。"""
    message = to_assistant_message(
        ChatResponse(
            content="查一下",
            tool_calls=(ToolCallRequest(id="c1", name="a", arguments="{}"),),
        )
    )

    assert message["content"] == "查一下"
    assert message["tool_calls"] == [
        {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}}
    ]


def test_provider_satisfies_protocol() -> None:
    """provider 满足 LLMProvider 协议。"""
    provider = _provider(lambda request: _ok(_text_body()))

    assert isinstance(provider, LLMProvider)
    assert hasattr(provider, "complete")
    assert hasattr(provider, "aclose")


def test_aclose_releases_client() -> None:
    """aclose 之后连接池被关闭。"""
    provider = _provider(lambda request: _ok(_text_body()))

    asyncio.run(provider.aclose())

    assert provider._client.is_closed
