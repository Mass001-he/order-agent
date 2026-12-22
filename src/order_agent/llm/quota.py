"""会话级配额账本：重试次数、墙钟时长、token 三本账。

一次会话一份 :class:`LLMQuota`，由网关（:mod:`order_agent.llm.retry`）
与 AgentLoop 共同持有：

- **网关**用它记重试次数、记 token，并在发请求前拦截超限的请求；
- **AgentLoop** 用它在每次用户输入开始时开启新的轮次账。

三本账放在同一个对象里，是为了"一次结算"：重试次数、时长、token
互相影响（重试会多烧 token、多耗时间），分成三个账本必然对不上。

约束：本模块只记账与判定，不发请求、不 sleep。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from .contracts import TokenUsage
from .errors import LLMErrorKind, LLMQuotaExceeded
from .policy import LLMRetryPolicy, LLMTokenPolicy

# 每条消息的固定开销（role、分隔符等），粗估用
_MESSAGE_OVERHEAD_TOKENS = 4

# 非 CJK 字符按 4 字符 ≈ 1 token 估
_CHARS_PER_TOKEN = 4

# 这些 kind 的失败**可能已经被上游计费**：上游已开始处理甚至生成完，
# 只是响应没回来（超时、连接断开、5xx），或者响应回来了但结构对不上。
#
# 鉴权失败、请求本身非法、被限流这三类上游并没有生成内容，
# 照记会让账本虚高，把"没花钱"误报成"快到上限了"。
_BILLABLE_ON_FAILURE: frozenset[LLMErrorKind] = frozenset(
    {
        LLMErrorKind.TIMEOUT,
        LLMErrorKind.NETWORK,
        LLMErrorKind.UPSTREAM,
        LLMErrorKind.BAD_RESPONSE,
    }
)


def _is_cjk(code: int) -> bool:
    """判断码点是否属于 CJK 字符区（中日韩文字）。

    Args:
        code: 字符码点。

    Returns:
        True 表示该字符按 1 字 ≈ 1 token 估。
    """
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3040 <= code <= 0x30FF
        or 0x3400 <= code <= 0x4DBF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
    )


def estimate_text_tokens(text: str) -> int:
    """粗估一段文本的 token 数。

    没有分词器可用（各厂商的分词器还不一样），所以走字符启发式：
    CJK 字符按 1 字 1 token，其余按 4 字符 1 token。

    这是**护栏用的粗估**，不是精确计量：宁可略微高估，
    也不要因为低估而放行一个注定超限的请求。

    Args:
        text: 待估算的文本。

    Returns:
        估算出的 token 数。
    """
    if not text:
        return 0
    cjk = 0
    other = 0
    for char in text:
        if _is_cjk(ord(char)):
            cjk += 1
        else:
            other += 1
    return cjk + (other + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN


class LLMQuota:
    """会话级配额账本。

    Attributes:
        retry_policy: 重试策略声明。
        token_policy: token 配额声明。
    """

    def __init__(
        self,
        retry_policy: LLMRetryPolicy | None = None,
        token_policy: LLMTokenPolicy | None = None,
    ) -> None:
        """初始化账本。

        Args:
            retry_policy: 重试策略；为 None 时用默认策略。
            token_policy: token 配额；为 None 时用默认配额。
        """
        self._retry = retry_policy or LLMRetryPolicy()
        self._token = token_policy or LLMTokenPolicy()
        self._retries_used = 0
        self._session_tokens = 0
        self._turn_tokens = 0
        self._last_prompt_tokens = 0

    @property
    def retry_policy(self) -> LLMRetryPolicy:
        """重试策略声明。"""
        return self._retry

    @property
    def token_policy(self) -> LLMTokenPolicy:
        """token 配额声明。"""
        return self._token

    @property
    def retries_used(self) -> int:
        """本会话已经用掉的重试次数。"""
        return self._retries_used

    @property
    def session_tokens(self) -> int:
        """本会话累计消耗的 token。"""
        return self._session_tokens

    @property
    def turn_tokens(self) -> int:
        """当前轮次累计消耗的 token。"""
        return self._turn_tokens

    # ------------------------------------------------------------ 轮次边界

    def begin_turn(self) -> None:
        """开启一次新的用户输入。

        轮次账清零，会话账与重试账保留——一次用户输入不该
        重置整个会话的配额。
        """
        self._turn_tokens = 0

    def reset_session(self) -> None:
        """重置整个会话的账本。

        对应"开启新会话"：历史清空了，之前累计的 token 与重试次数
        也就没有意义了。
        """
        self._retries_used = 0
        self._session_tokens = 0
        self._turn_tokens = 0
        self._last_prompt_tokens = 0

    # -------------------------------------------------------------- 重试账

    def take_retry(self) -> None:
        """扣一次重试额度。

        Raises:
            LLMQuotaExceeded: 会话级重试预算已耗尽。
        """
        if self._retries_used >= self._retry.retry_budget:
            raise LLMQuotaExceeded(
                f"重试预算已耗尽（本会话上限 {self._retry.retry_budget} 次），"
                "不再自动重试",
                scope="retry_budget",
                limit=self._retry.retry_budget,
                used=self._retries_used,
            )
        self._retries_used += 1

    # -------------------------------------------------------------- token 账

    def charge(self, usage: TokenUsage | None) -> None:
        """记一次成功响应的 token 用量。

        Args:
            usage: 上游返回的用量；为 None 表示上游没给（不计）。
        """
        if usage is None:
            return
        total = usage.total_tokens or (usage.prompt_tokens + usage.completion_tokens)
        self._session_tokens += total
        self._turn_tokens += total
        if usage.prompt_tokens > self._last_prompt_tokens:
            self._last_prompt_tokens = usage.prompt_tokens

    def charge_failed_attempt(
        self,
        estimated_prompt_tokens: int,
        kind: LLMErrorKind | None = None,
    ) -> None:
        """记一次失败尝试的成本。

        超时或 5xx 时上游可能**已经生成完并计费**，只是响应没回来，
        错误响应里没有 usage。这种失败如果记 0，账本会严重失真——
        一轮超时风暴在本地显示 0 token，实际烧掉好几份 prompt 的钱。

        所以按本次请求的预估输入成本保守记账。

        Args:
            estimated_prompt_tokens: 本次请求的预估输入 token。
            kind: 本次失败的分类；为 None 时一律照记。
                传入时只有可能已计费的分类才记账（见
                :data:`_BILLABLE_ON_FAILURE`）——鉴权失败、请求非法、被限流
                这三类上游并没有生成内容，照记会让账本虚高。
        """
        if kind is not None and kind not in _BILLABLE_ON_FAILURE:
            return
        charge = max(estimated_prompt_tokens, 0)
        self._session_tokens += charge
        self._turn_tokens += charge

    def estimate_prompt_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> int:
        """估算一次请求的输入（上下文）token。

        估三部分：消息正文、消息里的 tool_calls、工具声明本身。
        工具声明每轮都要全量重发，在场景裁剪之前它的占比不小。

        另外取"上次观测到的 prompt_tokens"作为下界：
        历史只增不减，所以上次的真实用量是本次的可靠下界。

        Args:
            messages: 本次请求的消息列表。
            tools: 本次请求的工具声明。

        Returns:
            估算出的上下文 token 数。
        """
        total = 0
        for message in messages:
            total += _MESSAGE_OVERHEAD_TOKENS
            content = message.get("content")
            if isinstance(content, str):
                total += estimate_text_tokens(content)
            calls = message.get("tool_calls")
            if calls:
                total += estimate_text_tokens(
                    json.dumps(calls, ensure_ascii=False, default=str)
                )
        if tools:
            total += estimate_text_tokens(
                json.dumps(list(tools), ensure_ascii=False, default=str)
            )
        return max(total, self._last_prompt_tokens)

    def check_before_send(self, estimated_prompt_tokens: int) -> None:
        """发请求前的三道闸门。

        顺序按"越窄越先"排：单次上下文最先撞墙，轮次其次，会话最后。

        Args:
            estimated_prompt_tokens: 本次请求的预估输入 token。

        Raises:
            LLMQuotaExceeded: 任一额度不够。
        """
        context_limit = self._token.context_tokens
        if estimated_prompt_tokens > context_limit:
            raise LLMQuotaExceeded(
                f"本次请求上下文估算 {estimated_prompt_tokens} token，"
                f"超过单次上限 {context_limit}；"
                "请缩小问题范围，或输入 /reset 开启新会话",
                scope="context",
                limit=context_limit,
                used=estimated_prompt_tokens,
            )

        turn_limit = self._token.turn_tokens
        if self._turn_tokens + estimated_prompt_tokens > turn_limit:
            raise LLMQuotaExceeded(
                f"本轮累计用量 {self._turn_tokens} token，加本次预估 "
                f"{estimated_prompt_tokens} 超过单轮上限 {turn_limit}；"
                "请输入 /reset 开启新会话",
                scope="turn",
                limit=turn_limit,
                used=self._turn_tokens + estimated_prompt_tokens,
            )

        session_limit = self._token.session_tokens
        if self._session_tokens + estimated_prompt_tokens > session_limit:
            raise LLMQuotaExceeded(
                f"本会话累计用量 {self._session_tokens} token，加本次预估 "
                f"{estimated_prompt_tokens} 超过会话上限 {session_limit}；"
                "请输入 /reset 开启新会话",
                scope="session",
                limit=session_limit,
                used=self._session_tokens + estimated_prompt_tokens,
            )
