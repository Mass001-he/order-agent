"""LLM 调用的策略声明：重试规则与 token 配额。

策略只声明"允许到什么程度"，不含任何执行逻辑——
重试的执行在 :mod:`order_agent.llm.retry`，配额的记账在
:mod:`order_agent.llm.quota`。分工与 runtime 侧一致：
``runtime/policy.py`` 声明、``runtime/executor.py`` 执行。

约束：本模块不 import 任何 provider SDK，也不发请求。
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import RETRYABLE_KINDS, LLMErrorKind


@dataclass(frozen=True)
class LLMRetryPolicy:
    """LLM 调用的重试策略。

    Attributes:
        max_retries: 单次调用最多重试几次（不含首次尝试）。
        retry_budget: 整个会话允许的总重试次数。
            它防的是"轮次循环 × 单次重试"相乘——
            轮次再多，会话级的重试总量也不会超过这个数。
        backoff_s: 指数退避基数（秒）。
        max_backoff_s: 单次退避的上限（秒）。
        deadline_s: 单次 ``complete()`` 调用（含全部重试）的墙钟上限。
        timeout_s: 单次尝试的超时上限（秒）。
        retryable_kinds: 策略许可重试的 kind 集合。
        rate_limit_backoff_s: 限流（429）的退避基数（秒）。
            限流不是"稍后重试"，必须等够时间，否则必然二次 429。
        jitter: 是否给退避加随机抖动，避免多个客户端同时重试打爆上游。
    """

    max_retries: int = 2
    retry_budget: int = 8
    backoff_s: float = 0.5
    max_backoff_s: float = 8.0
    deadline_s: float = 45.0
    timeout_s: float = 20.0
    retryable_kinds: frozenset[LLMErrorKind] = RETRYABLE_KINDS
    rate_limit_backoff_s: float = 5.0
    jitter: bool = True

    def __post_init__(self) -> None:
        """校验策略自洽性。

        Raises:
            ValueError: 各项取值非法，或单次超时超过总时长上限。
        """
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.retry_budget < 0:
            raise ValueError(f"retry_budget must be >= 0, got {self.retry_budget}")
        if self.backoff_s <= 0:
            raise ValueError(f"backoff_s must be positive, got {self.backoff_s}")
        if self.max_backoff_s < self.backoff_s:
            raise ValueError(
                f"max_backoff_s ({self.max_backoff_s}) must be >= backoff_s "
                f"({self.backoff_s})"
            )
        if self.deadline_s <= 0:
            raise ValueError(f"deadline_s must be positive, got {self.deadline_s}")
        if self.timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {self.timeout_s}")
        if self.timeout_s > self.deadline_s:
            # 单次超时就吃光整个 deadline，等于永远没有重试机会
            raise ValueError(
                f"timeout_s ({self.timeout_s}) must be <= deadline_s "
                f"({self.deadline_s})，否则没有重试空间"
            )
        if self.rate_limit_backoff_s <= 0:
            raise ValueError(
                f"rate_limit_backoff_s must be positive, got {self.rate_limit_backoff_s}"
            )


@dataclass(frozen=True)
class LLMTokenPolicy:
    """LLM 调用的 token 配额。

    这是**护栏**不是计费：只判断"会不会超"，不按 token 计价、不出账单。

    Attributes:
        max_tokens: 单次请求允许的最大输出 token。
            不能太小——太小会截断 tool_call 的 JSON，
            上游返回不完整内容会被归类成 BAD_RESPONSE（不可重试），工具链直接报废。
        context_tokens: 单次请求允许的最大上下文（输入）token。
            超过就在**发请求前**本地拒绝，不花钱。
        turn_tokens: 一次用户输入（一个轮次）允许累计消耗的 token。
        session_tokens: 整个会话允许累计消耗的 token。
    """

    max_tokens: int = 4096
    context_tokens: int = 60_000
    turn_tokens: int = 120_000
    session_tokens: int = 500_000

    def __post_init__(self) -> None:
        """校验配额自洽性。

        Raises:
            ValueError: 任一上限非正数。
        """
        for name in ("max_tokens", "context_tokens", "turn_tokens", "session_tokens"):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.turn_tokens > self.session_tokens:
            raise ValueError(
                f"turn_tokens ({self.turn_tokens}) must be <= session_tokens "
                f"({self.session_tokens})"
            )
