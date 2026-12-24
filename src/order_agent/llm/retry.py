"""LLM 网关：唯一一处 LLM 重试决策点。

底层 provider 只负责"发一次请求、翻译响应"；
**该不该重试、什么时候停、还剩多少额度**全部由这里判。

网关对模型是透明的：重试成功后模型拿到的是最终结果，
不占 AgentLoop 的轮次额度，也不往消息历史里塞任何东西。

一次调用的完整流程：

1. 合并 ``max_tokens``（调用方没传就用策略默认值）；
2. 估算上下文 token，**发请求前**先过配额闸门（超了就不花钱）；
3. 尝试调用，失败则按"分类层 + 策略层"双闸门判定能否原样重试；
4. 退避（尊重服务端给的 ``Retry-After``，限流用更大的退避基数）；
5. 每次重试前检查总时长上限与会话级重试预算，够了就收手。

流式形态（``astream``）同样跑这套闸门，但重试边界只在**首块 delta 产出前**：
一旦已经向调用方产出过增量文本，后续失败不再重试（否则会重复输出），
改为产出 stop_reason="error" 的终态，保留已收到的部分文本。

约束：本模块不认识任何厂商 SDK，只依赖 ``llm.contracts.LLMProvider`` 协议。
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from ..abort import AbortSignal
from .contracts import (
    ChatDelta,
    ChatResponse,
    ChatStreamEnd,
    LLMProvider,
    Message,
    StreamEvent,
    TokenUsage,
)
from .errors import (
    LLMError,
    LLMErrorKind,
    LLMQuotaExceeded,
    LLMRetriesExhausted,
    retry_decision,
)
from .quota import LLMQuota, estimate_text_tokens

logger = logging.getLogger(__name__)


class RetryingProvider:
    """带重试与配额拦截的模型网关。

    Attributes:
        base: 底层 provider，负责真正发请求。
        quota: 会话级配额账本。
    """

    def __init__(self, base: LLMProvider, quota: LLMQuota | None = None) -> None:
        """初始化网关。

        Args:
            base: 底层 provider。
            quota: 会话级配额账本；为 None 时新建一份默认的。
        """
        self._base = base
        self._quota = quota or LLMQuota()

    @property
    def model(self) -> str:
        """当前使用的模型名。"""
        return self._base.model

    @property
    def quota(self) -> LLMQuota:
        """会话级配额账本。"""
        return self._quota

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
        """发起一轮对话，失败时按策略有限重试。

        Args:
            messages: 对话历史，OpenAI 兼容形状。
            tools: 可供模型调用的工具声明。
            tool_choice: 工具选择策略。
            temperature: 采样温度。
            max_tokens: 最大生成 token；为 None 时用配额策略的默认值。
            signal: 本轮中止信号；检查点（发请求前 / 异常后 / 退避期间 / 响应后）
                主动判断 aborted，提前返回 stop_reason="aborted" 的响应，不再重试。
            **kwargs: 其余透传给底层 provider。

        Returns:
            归一后的响应。

        Raises:
            LLMQuotaExceeded: 配额不足，请求根本没发出去。
            LLMRetriesExhausted: 重试次数或总时长耗尽后仍然失败。
            LLMError: 不可重试的失败，原样向上抛。
        """
        # 检查点 1：发请求前已中止：不发请求、不重试
        if signal is not None and signal.aborted:
            return ChatResponse(
                content=None, model=self.model, stop_reason="aborted"
            )

        policy = self._quota.retry_policy
        token_policy = self._quota.token_policy

        effective_max_tokens = (
            max_tokens if max_tokens is not None else token_policy.max_tokens
        )
        estimated_prompt = self._quota.estimate_prompt_tokens(messages, tools)
        self._quota.check_before_send(estimated_prompt)

        deadline = time.monotonic() + policy.deadline_s
        attempts = 0
        retries = 0

        while True:
            attempts += 1
            try:
                response = await self._base.complete(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    temperature=temperature,
                    max_tokens=effective_max_tokens,
                    signal=signal,
                    **kwargs,
                )
            except asyncio.CancelledError:
                # 用户中断（Ctrl+C）不是失败，原样往上抛
                raise
            except LLMError as exc:
                # 检查点 2：中止导致的在飞请求失败：按中止收束，不重试也不报错
                if signal is not None and signal.aborted:
                    return ChatResponse(
                        content=None, model=self.model, stop_reason="aborted"
                    )
                # 保守记账：可能已被上游计费的失败才记账
                self._quota.charge_failed_attempt(estimated_prompt, exc.kind)
                if not self._can_retry(exc):
                    raise
                if retries >= policy.max_retries:
                    raise LLMRetriesExhausted(
                        f"重试 {retries} 次后仍失败: {exc}",
                        kind=exc.kind,
                        attempts=attempts,
                        cause=exc,
                    ) from exc

                delay = self._backoff(exc, retries + 1)
                if time.monotonic() + delay + policy.timeout_s > deadline:
                    raise LLMRetriesExhausted(
                        f"超过单次调用的总时长上限 {policy.deadline_s}s，停止重试: {exc}",
                        kind=exc.kind,
                        attempts=attempts,
                        cause=exc,
                    ) from exc

                try:
                    self._quota.take_retry()
                except LLMQuotaExceeded as quota_exc:
                    raise quota_exc from exc

                retries += 1
                logger.warning(
                    "llm_retry kind=%s attempt=%d delay=%.2fs",
                    exc.kind.value,
                    attempts,
                    delay,
                )
                # 检查点 3：退避期间感知中止；signal=None 时保留 asyncio.sleep 路径
                if signal is None:
                    await asyncio.sleep(delay)
                else:
                    try:
                        await asyncio.wait_for(signal.wait(), timeout=delay)
                    except TimeoutError:
                        pass
                    if signal.aborted:
                        return ChatResponse(
                            content=None, model=self.model, stop_reason="aborted"
                        )
                continue

            self._quota.charge(response.usage)
            # 检查点 4：底层 provider 已按中止截断的响应，照常返回由上层收束
            return response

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
        """发起一轮流式对话，首块 delta 产出前按策略有限重试。

        重试边界：一旦已向调用方产出过 ChatDelta，后续失败不再重试
        （重试会重复输出已展示文本），改产出 stop_reason="error" 的终态，
        保留已收到的部分文本。

        Args:
            messages: 对话历史，OpenAI 兼容形状。
            tools: 可供模型调用的工具声明。
            tool_choice: 工具选择策略。
            temperature: 采样温度。
            max_tokens: 最大生成 token；为 None 时用配额策略的默认值。
            signal: 本轮中止信号；检查点（发请求前 / 异常后 / 退避期间 / 流中）
                主动判断 aborted，提前产出 stop_reason="aborted" 的终态，不再重试。
            **kwargs: 其余透传给底层 provider。

        Yields:
            ChatDelta（增量文本）与终态 ChatStreamEnd。

        Raises:
            LLMQuotaExceeded: 配额不足，请求根本没发出去。
            LLMRetriesExhausted: 重试次数或总时长耗尽后仍然失败（仅首块前）。
            LLMError: 不可重试的失败，原样向上抛。
        """
        # 检查点 1：发请求前已中止：不发请求、不重试
        if signal is not None and signal.aborted:
            yield ChatStreamEnd(
                ChatResponse(content=None, model=self.model, stop_reason="aborted")
            )
            return

        policy = self._quota.retry_policy
        token_policy = self._quota.token_policy

        effective_max_tokens = (
            max_tokens if max_tokens is not None else token_policy.max_tokens
        )
        estimated_prompt = self._quota.estimate_prompt_tokens(messages, tools)
        self._quota.check_before_send(estimated_prompt)

        deadline = time.monotonic() + policy.deadline_s
        attempts = 0
        retries = 0

        while True:
            attempts += 1
            emitted = False
            partial: list[str] = []
            try:
                async for event in self._base.astream(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    temperature=temperature,
                    max_tokens=effective_max_tokens,
                    signal=signal,
                    **kwargs,
                ):
                    if isinstance(event, ChatDelta):
                        emitted = True
                        partial.append(event.content)
                        yield event
                    else:
                        self._charge_stream(event.response, estimated_prompt)
                        yield event
                        return
            except asyncio.CancelledError:
                # 用户中断（Ctrl+C）不是失败，原样往上抛
                raise
            except LLMError as exc:
                # 检查点 2：中止导致的在飞请求失败：按中止收束，不重试也不报错
                if signal is not None and signal.aborted:
                    yield ChatStreamEnd(
                        ChatResponse(
                            content="".join(partial) or None,
                            model=self.model,
                            stop_reason="aborted",
                        )
                    )
                    return
                # 保守记账：可能已被上游计费的失败才记账
                self._quota.charge_failed_attempt(estimated_prompt, exc.kind)
                if emitted:
                    # 已经向用户吐过字：重试会重复输出，转为终态保留部分文本
                    logger.warning(
                        "llm_stream_interrupted kind=%s attempt=%d",
                        exc.kind.value,
                        attempts,
                    )
                    yield ChatStreamEnd(
                        ChatResponse(
                            content="".join(partial),
                            model=self.model,
                            stop_reason="error",
                            raw={"error": str(exc)},
                        )
                    )
                    return
                if not self._can_retry(exc):
                    raise
                if retries >= policy.max_retries:
                    raise LLMRetriesExhausted(
                        f"重试 {retries} 次后仍失败: {exc}",
                        kind=exc.kind,
                        attempts=attempts,
                        cause=exc,
                    ) from exc

                delay = self._backoff(exc, retries + 1)
                if time.monotonic() + delay + policy.timeout_s > deadline:
                    raise LLMRetriesExhausted(
                        f"超过单次调用的总时长上限 {policy.deadline_s}s，停止重试: {exc}",
                        kind=exc.kind,
                        attempts=attempts,
                        cause=exc,
                    ) from exc

                try:
                    self._quota.take_retry()
                except LLMQuotaExceeded as quota_exc:
                    raise quota_exc from exc

                retries += 1
                logger.warning(
                    "llm_retry kind=%s attempt=%d delay=%.2fs",
                    exc.kind.value,
                    attempts,
                    delay,
                )
                # 检查点 3：退避期间感知中止；signal=None 时保留 asyncio.sleep 路径
                if signal is None:
                    await asyncio.sleep(delay)
                else:
                    try:
                        await asyncio.wait_for(signal.wait(), timeout=delay)
                    except TimeoutError:
                        pass
                    if signal.aborted:
                        yield ChatStreamEnd(
                            ChatResponse(
                                content=None,
                                model=self.model,
                                stop_reason="aborted",
                            )
                        )
                        return
                continue

            # 协议违例：底层流未产出终态就正常结束
            if emitted:
                yield ChatStreamEnd(
                    ChatResponse(
                        content="".join(partial),
                        model=self.model,
                        stop_reason="error",
                        raw={"error": "stream ended without terminal event"},
                    )
                )
                return
            raise LLMError(
                f"流式响应未产出终态（model={self.model}）",
                kind=LLMErrorKind.BAD_RESPONSE,
            )

    def _charge_stream(
        self,
        response: ChatResponse,
        estimated_prompt_tokens: int,
    ) -> None:
        """流式终态记账：上游给了 usage 用真值，没给就用本地估算兜底。

        流式请求都带 ``stream_options.include_usage``，主流上游会回 usage；
        个别兼容服务不回时，若像非流式那样记为 0，配额护栏会失效，
        所以按「已收到文本 + tool_call 参数」粗估补记（宁可略微高估）。

        Args:
            response: 流式终态响应。
            estimated_prompt_tokens: 本次请求的预估输入 token。
        """
        if response.usage is not None:
            self._quota.charge(response.usage)
            return
        completion = estimate_text_tokens(response.content or "")
        for call in response.tool_calls:
            completion += estimate_text_tokens(call.name)
            completion += estimate_text_tokens(call.arguments)
        estimated_prompt = max(estimated_prompt_tokens, 0)
        self._quota.charge(
            TokenUsage(
                prompt_tokens=estimated_prompt,
                completion_tokens=completion,
                total_tokens=estimated_prompt + completion,
            )
        )

    def _can_retry(self, exc: LLMError) -> bool:
        """判断这个失败该不该原样重试。

        两道闸门：分类层说"瞬态" + 策略层许可。

        Args:
            exc: 本次失败的异常。

        Returns:
            True 表示可以重试。
        """
        return retry_decision(exc, self._quota.retry_policy.retryable_kinds)

    def _backoff(self, exc: LLMError, retry_no: int) -> float:
        """算本次重试要等多久。

        限流（429）用更大的退避基数——它不是"稍后重试"，
        等不够时间必然二次 429。服务端给了 ``Retry-After`` 时以它为准（取下限）。

        Args:
            exc: 本次失败的异常。
            retry_no: 第几次重试（从 1 开始）。

        Returns:
            退避秒数。
        """
        policy = self._quota.retry_policy
        if exc.kind is LLMErrorKind.RATE_LIMIT:
            base = policy.rate_limit_backoff_s
        else:
            base = policy.backoff_s

        delay = min(base * (2 ** (retry_no - 1)), policy.max_backoff_s)
        if policy.jitter:
            # 抖动只往下压，不越过服务端给的等待下限
            delay *= 0.5 + random.random() * 0.5
        if exc.retry_after_s is not None:
            delay = max(delay, exc.retry_after_s)
        return delay

    async def aclose(self) -> None:
        """关闭底层 provider。"""
        await self._base.aclose()
