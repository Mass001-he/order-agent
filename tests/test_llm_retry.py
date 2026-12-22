"""llm/retry.py 网关重试的单元测试。

网关是全项目唯一的 LLM 重试决策点，这里验证它的硬规则：

1. 只有「分类层说瞬态」且「策略层许可」的失败才重试；
2. 重试次数有上限，间隔按指数退避；
3. 会话级重试预算耗尽就停，不再空转；
4. 取消与配额超限都不被当成普通失败吞掉；
5. 重试对模型透明：成功前不往消息历史里塞任何东西。
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from order_agent.llm.contracts import ChatResponse, Message, TokenUsage
from order_agent.llm.errors import (
    LLMError,
    LLMErrorKind,
    LLMQuotaExceeded,
    LLMRetriesExhausted,
)
from order_agent.llm.policy import LLMRetryPolicy, LLMTokenPolicy
from order_agent.llm.quota import LLMQuota
from order_agent.llm.retry import RetryingProvider

MESSAGES: list[Message] = [{"role": "user", "content": "你好"}]


# ---------------------------------------------------------------- 假 provider


class FakeProvider:
    """按预设顺序抛异常或返回响应的假 provider。"""

    def __init__(
        self,
        failures: list[Exception] | None = None,
        response: ChatResponse | None = None,
    ) -> None:
        """初始化假 provider。

        Args:
            failures: 依次抛出的异常；用完就返回正常响应。
            response: 成功时返回的响应。
        """
        self._failures = list(failures or [])
        self._response = response or ChatResponse(content="ok")
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    @property
    def model(self) -> str:
        """模型名。"""
        return "fake-model"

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
        """记录请求参数，按预设顺序抛错或返回。"""
        self.calls.append({"messages": list(messages), "max_tokens": max_tokens})
        if self._failures:
            raise self._failures.pop(0)
        return self._response

    async def aclose(self) -> None:
        """释放资源。"""
        self.closed = True


def _timeout_error() -> LLMError:
    """构造一个可重试的超时异常。"""
    return LLMError("上游超时", kind=LLMErrorKind.TIMEOUT, retryable=True)


@pytest.fixture(autouse=True)
def _record_backoff(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """把 asyncio.sleep 换成记录器：既不真的等，又能断言退避间隔。"""
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return delays


def _gateway(
    provider: FakeProvider,
    *,
    quota: LLMQuota | None = None,
    **retry_overrides: Any,
) -> RetryingProvider:
    """装配一个网关；retry_overrides 用于改重试策略。"""
    active = quota or LLMQuota(retry_policy=LLMRetryPolicy(**retry_overrides))
    return RetryingProvider(provider, active)


# ---------------------------------------------------------------- 重试判定


def test_retryable_failure_is_retried_until_success() -> None:
    """可重试的失败会重试，直到拿到成功响应。"""
    provider = FakeProvider(failures=[_timeout_error(), _timeout_error()])
    gateway = _gateway(provider, jitter=False)

    response = asyncio.run(gateway.complete(MESSAGES))

    assert response.content == "ok"
    assert len(provider.calls) == 3
    assert gateway.quota.retries_used == 2


def test_non_retryable_failure_is_not_retried() -> None:
    """凭证失效这类不可重试的失败一次都不试。"""
    provider = FakeProvider(
        failures=[LLMError("凭证无效", kind=LLMErrorKind.AUTH, retryable=False)]
    )
    gateway = _gateway(provider)

    with pytest.raises(LLMError) as excinfo:
        asyncio.run(gateway.complete(MESSAGES))

    assert not isinstance(excinfo.value, LLMRetriesExhausted)
    assert len(provider.calls) == 1


def test_kind_alone_is_not_enough_to_retry() -> None:
    """双闸门：kind 可重试但分类层没标瞬态，同样不重试。"""
    provider = FakeProvider(
        failures=[LLMError("上游 5xx", kind=LLMErrorKind.UPSTREAM, retryable=False)]
    )
    gateway = _gateway(provider)

    with pytest.raises(LLMError):
        asyncio.run(gateway.complete(MESSAGES))

    assert len(provider.calls) == 1


# ---------------------------------------------------------------- 退避与上限


def test_backoff_grows_exponentially(_record_backoff: list[float]) -> None:
    """重试间隔按指数退避增长。"""
    provider = FakeProvider(failures=[_timeout_error()] * 4)
    gateway = _gateway(provider, max_retries=3, jitter=False)

    with pytest.raises(LLMRetriesExhausted):
        asyncio.run(gateway.complete(MESSAGES))

    assert _record_backoff == [0.5, 1.0, 2.0]


def test_retry_after_is_respected(_record_backoff: list[float]) -> None:
    """服务端给了 Retry-After 时至少等够它给的时间。"""
    provider = FakeProvider(
        failures=[
            LLMError(
                "限流",
                kind=LLMErrorKind.RATE_LIMIT,
                retryable=True,
                retry_after_s=7.0,
            )
        ]
    )
    gateway = _gateway(provider, jitter=False)

    asyncio.run(gateway.complete(MESSAGES))

    assert _record_backoff == [7.0]


def test_retry_after_never_shortens_backoff(_record_backoff: list[float]) -> None:
    """Retry-After 比本地退避短时，以本地退避为准。"""
    provider = FakeProvider(
        failures=[
            LLMError(
                "限流",
                kind=LLMErrorKind.RATE_LIMIT,
                retryable=True,
                retry_after_s=1.0,
            )
        ]
    )
    gateway = _gateway(provider, jitter=False)

    asyncio.run(gateway.complete(MESSAGES))

    assert _record_backoff == [5.0]


def test_retries_stop_at_max_retries() -> None:
    """重试次数有上限，不会无限重放。"""
    provider = FakeProvider(failures=[_timeout_error()] * 9)
    gateway = _gateway(provider, max_retries=2, jitter=False)

    with pytest.raises(LLMRetriesExhausted) as excinfo:
        asyncio.run(gateway.complete(MESSAGES))

    assert excinfo.value.attempts == 3
    assert len(provider.calls) == 3


def test_exhausted_error_carries_the_original_cause() -> None:
    """耗尽异常保留最后一次失败的原始异常，便于排障。"""
    cause = _timeout_error()
    provider = FakeProvider(failures=[cause, cause, cause])
    gateway = _gateway(provider, max_retries=2, jitter=False)

    with pytest.raises(LLMRetriesExhausted) as excinfo:
        asyncio.run(gateway.complete(MESSAGES))

    assert excinfo.value.cause is cause
    assert excinfo.value.kind is LLMErrorKind.TIMEOUT


def test_session_retry_budget_stops_retrying() -> None:
    """会话级重试预算耗尽后立即收手，不空转。"""
    provider = FakeProvider(failures=[_timeout_error()] * 9)
    gateway = _gateway(provider, max_retries=5, retry_budget=1, jitter=False)

    with pytest.raises(LLMQuotaExceeded) as excinfo:
        asyncio.run(gateway.complete(MESSAGES))

    assert excinfo.value.scope == "retry_budget"
    assert len(provider.calls) == 2


def test_deadline_truncates_the_retry_loop() -> None:
    """单次调用的总时长上限到了就不再重试。"""
    provider = FakeProvider(failures=[_timeout_error()] * 9)
    gateway = _gateway(
        provider,
        max_retries=5,
        deadline_s=0.1,
        timeout_s=0.05,
        jitter=False,
    )

    with pytest.raises(LLMRetriesExhausted) as excinfo:
        asyncio.run(gateway.complete(MESSAGES))

    assert "总时长上限" in str(excinfo.value)
    assert len(provider.calls) == 1


# ---------------------------------------------------------------- 取消与配额


def test_cancellation_is_not_swallowed() -> None:
    """取消必须往上传播，不能被当成普通失败重试。"""
    provider = FakeProvider(failures=[asyncio.CancelledError()])
    gateway = _gateway(provider)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(gateway.complete(MESSAGES))

    assert len(provider.calls) == 1


def test_quota_rejects_the_request_before_it_is_sent() -> None:
    """上下文超限时请求根本没发出去，不烧额度。"""
    provider = FakeProvider()
    quota = LLMQuota(token_policy=LLMTokenPolicy(context_tokens=1))
    gateway = RetryingProvider(provider, quota)

    with pytest.raises(LLMQuotaExceeded) as excinfo:
        asyncio.run(gateway.complete(MESSAGES))

    assert excinfo.value.scope == "context"
    assert provider.calls == []


# ---------------------------------------------------------------- 参数合并


def test_max_tokens_falls_back_to_token_policy() -> None:
    """调用方没传 max_tokens 时用策略默认值。"""
    provider = FakeProvider()
    quota = LLMQuota(token_policy=LLMTokenPolicy(max_tokens=1234))
    gateway = RetryingProvider(provider, quota)

    asyncio.run(gateway.complete(MESSAGES))

    assert provider.calls[0]["max_tokens"] == 1234


def test_explicit_max_tokens_wins() -> None:
    """调用方显式传了 max_tokens 就用它。"""
    provider = FakeProvider()
    quota = LLMQuota(token_policy=LLMTokenPolicy(max_tokens=1234))
    gateway = RetryingProvider(provider, quota)

    asyncio.run(gateway.complete(MESSAGES, max_tokens=64))

    assert provider.calls[0]["max_tokens"] == 64


def test_success_is_charged_to_the_quota() -> None:
    """成功响应的 token 用量记进会话账与轮次账。"""
    provider = FakeProvider(
        response=ChatResponse(
            content="ok",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
    )
    gateway = _gateway(provider)

    asyncio.run(gateway.complete(MESSAGES))

    assert gateway.quota.session_tokens == 15
    assert gateway.quota.turn_tokens == 15


def test_auth_failure_does_not_consume_the_token_budget() -> None:
    """鉴权失败上游没生成内容，不占 token 额度。"""
    provider = FakeProvider(
        failures=[LLMError("凭证无效", kind=LLMErrorKind.AUTH, retryable=False)]
    )
    gateway = _gateway(provider)

    with pytest.raises(LLMError):
        asyncio.run(gateway.complete(MESSAGES))

    assert gateway.quota.session_tokens == 0


def test_timeout_failure_consumes_the_token_budget() -> None:
    """超时可能已被上游计费，按预估输入成本记账。"""
    provider = FakeProvider(failures=[_timeout_error()])
    gateway = _gateway(provider, max_retries=0, jitter=False)

    with pytest.raises(LLMRetriesExhausted):
        asyncio.run(gateway.complete(MESSAGES))

    assert gateway.quota.session_tokens > 0


def test_retry_does_not_touch_the_message_history() -> None:
    """重试对模型透明：每次尝试发的都是同一份消息。"""
    provider = FakeProvider(failures=[_timeout_error()])
    gateway = _gateway(provider, jitter=False)

    asyncio.run(gateway.complete(MESSAGES))

    assert len(provider.calls) == 2
    assert provider.calls[0]["messages"] == provider.calls[1]["messages"]
    assert provider.calls[0]["messages"] == MESSAGES
