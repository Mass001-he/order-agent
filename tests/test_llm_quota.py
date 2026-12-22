"""llm/quota.py 会话级配额账本的单元测试。

账本记三样东西：重试次数、墙钟时长、token。三本账放在一个对象里，
因为它们互相影响（重试会多烧 token、多耗时间），分开记必然对不上。

这里验证记账口径与三道闸门（context / turn / session），
以及失败尝试的保守记账——上游已计费但没回 usage 时记 0 会让账本失真。
"""

from __future__ import annotations

import pytest

from order_agent.llm.contracts import TokenUsage
from order_agent.llm.errors import LLMErrorKind, LLMQuotaExceeded
from order_agent.llm.policy import LLMRetryPolicy, LLMTokenPolicy
from order_agent.llm.quota import LLMQuota, estimate_text_tokens

SHORT_MESSAGES = [{"role": "user", "content": "hi"}]


# ---------------------------------------------------------------- token 粗估


def test_cjk_characters_count_as_one_token_each() -> None:
    """CJK 字符按 1 字 1 token 估。"""
    assert estimate_text_tokens("中文") == 2


def test_other_characters_count_as_four_per_token() -> None:
    """其余字符按 4 字符 1 token 估。"""
    assert estimate_text_tokens("abcd") == 1
    assert estimate_text_tokens("abcde") == 2


def test_empty_text_costs_nothing() -> None:
    """空文本估 0 token。"""
    assert estimate_text_tokens("") == 0


def test_prompt_estimate_includes_message_overhead() -> None:
    """每条消息都算上 role 与分隔符的固定开销。"""
    quota = LLMQuota()

    estimate = quota.estimate_prompt_tokens(SHORT_MESSAGES)

    assert estimate == 4 + estimate_text_tokens("hi")


def test_prompt_estimate_counts_tool_declarations() -> None:
    """工具声明每轮全量重发，也算进上下文估算。"""
    quota = LLMQuota()

    without_tools = quota.estimate_prompt_tokens(SHORT_MESSAGES)
    with_tools = quota.estimate_prompt_tokens(
        SHORT_MESSAGES,
        [{"type": "function", "function": {"name": "local_get_user_location"}}],
    )

    assert with_tools > without_tools


def test_observed_prompt_tokens_are_a_lower_bound() -> None:
    """上次观测到的真实用量是本次估算的可靠下界。"""
    quota = LLMQuota()

    quota.charge(TokenUsage(prompt_tokens=500, completion_tokens=0, total_tokens=500))

    assert quota.estimate_prompt_tokens(SHORT_MESSAGES) >= 500


# ---------------------------------------------------------------- 成功记账


def test_success_is_charged_to_both_ledgers() -> None:
    """成功响应的用量同时记进会话账与轮次账。"""
    quota = LLMQuota()

    quota.charge(TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))

    assert quota.session_tokens == 15
    assert quota.turn_tokens == 15


def test_missing_usage_is_not_charged() -> None:
    """上游没给 usage 时不记账。"""
    quota = LLMQuota()

    quota.charge(None)

    assert quota.session_tokens == 0


def test_total_tokens_is_derived_when_absent() -> None:
    """上游只给分项时按分项求和。"""
    quota = LLMQuota()

    quota.charge(TokenUsage(prompt_tokens=10, completion_tokens=5))

    assert quota.session_tokens == 15


# ---------------------------------------------------------------- 失败记账


def test_failed_attempt_is_charged_conservatively() -> None:
    """失败尝试按预估输入成本记账，避免计费盲区。"""
    quota = LLMQuota()

    quota.charge_failed_attempt(120)

    assert quota.session_tokens == 120
    assert quota.turn_tokens == 120


def test_failed_attempt_never_charges_negative() -> None:
    """预估值异常时不会把账本记成负数。"""
    quota = LLMQuota()

    quota.charge_failed_attempt(-5)

    assert quota.session_tokens == 0


def test_failure_that_cannot_be_billed_is_not_charged() -> None:
    """鉴权失败这类上游没生成内容的失败不记账。"""
    quota = LLMQuota()

    quota.charge_failed_attempt(120, LLMErrorKind.AUTH)

    assert quota.session_tokens == 0


def test_failure_that_may_be_billed_is_charged() -> None:
    """超时这类可能已计费的失败照记。"""
    quota = LLMQuota()

    quota.charge_failed_attempt(120, LLMErrorKind.TIMEOUT)

    assert quota.session_tokens == 120


# ---------------------------------------------------------------- 三道闸门


def test_context_limit_blocks_the_request() -> None:
    """单次上下文超限时直接拒发。"""
    quota = LLMQuota(token_policy=LLMTokenPolicy(context_tokens=10))

    with pytest.raises(LLMQuotaExceeded) as excinfo:
        quota.check_before_send(11)

    assert excinfo.value.scope == "context"
    assert excinfo.value.limit == 10
    assert excinfo.value.used == 11


def test_turn_limit_blocks_the_request() -> None:
    """一轮累计超限时直接拒发。"""
    quota = LLMQuota(
        token_policy=LLMTokenPolicy(turn_tokens=100, session_tokens=1000)
    )
    quota.charge(TokenUsage(prompt_tokens=90, completion_tokens=0, total_tokens=90))

    with pytest.raises(LLMQuotaExceeded) as excinfo:
        quota.check_before_send(20)

    assert excinfo.value.scope == "turn"


def test_session_limit_blocks_the_request() -> None:
    """整个会话累计超限时直接拒发。"""
    quota = LLMQuota(
        token_policy=LLMTokenPolicy(turn_tokens=100, session_tokens=100)
    )
    quota.charge(TokenUsage(prompt_tokens=90, completion_tokens=0, total_tokens=90))
    # 新的一轮：轮次账清零，但会话账保留
    quota.begin_turn()

    with pytest.raises(LLMQuotaExceeded) as excinfo:
        quota.check_before_send(20)

    assert excinfo.value.scope == "session"


def test_context_limit_is_checked_before_turn_limit() -> None:
    """上下文是最窄的闸门，先撞它。"""
    quota = LLMQuota(
        token_policy=LLMTokenPolicy(
            context_tokens=10,
            turn_tokens=10,
            session_tokens=10,
        )
    )

    with pytest.raises(LLMQuotaExceeded) as excinfo:
        quota.check_before_send(100)

    assert excinfo.value.scope == "context"


# ---------------------------------------------------------------- 轮次与会话


def test_begin_turn_resets_only_the_turn_ledger() -> None:
    """新的一轮清零轮次账，会话账与重试账保留。"""
    quota = LLMQuota()
    quota.charge(TokenUsage(prompt_tokens=10, completion_tokens=0, total_tokens=10))
    quota.take_retry()

    quota.begin_turn()

    assert quota.turn_tokens == 0
    assert quota.session_tokens == 10
    assert quota.retries_used == 1


def test_reset_session_clears_every_ledger() -> None:
    """开启新会话时三本账一起清空。"""
    quota = LLMQuota()
    quota.charge(TokenUsage(prompt_tokens=10, completion_tokens=0, total_tokens=10))
    quota.take_retry()

    quota.reset_session()

    assert quota.session_tokens == 0
    assert quota.turn_tokens == 0
    assert quota.retries_used == 0


# ---------------------------------------------------------------- 重试预算


def test_take_retry_consumes_the_budget() -> None:
    """扣一次重试额度，累计次数递增。"""
    quota = LLMQuota(retry_policy=LLMRetryPolicy(retry_budget=2))

    quota.take_retry()
    quota.take_retry()

    assert quota.retries_used == 2


def test_retry_budget_exhaustion_is_reported() -> None:
    """预算耗尽后明确报出超限的额度名。"""
    quota = LLMQuota(retry_policy=LLMRetryPolicy(retry_budget=1))
    quota.take_retry()

    with pytest.raises(LLMQuotaExceeded) as excinfo:
        quota.take_retry()

    assert excinfo.value.scope == "retry_budget"
    assert excinfo.value.limit == 1


# ---------------------------------------------------------------- 策略自洽


def test_turn_limit_cannot_exceed_session_limit() -> None:
    """单轮上限高于会话上限时策略本身就不自洽。"""
    with pytest.raises(ValueError, match="turn_tokens"):
        LLMTokenPolicy(turn_tokens=100, session_tokens=50)


def test_timeout_cannot_exceed_deadline() -> None:
    """单次超时会吃光整个 deadline，等于没有重试空间。"""
    with pytest.raises(ValueError, match="timeout_s"):
        LLMRetryPolicy(timeout_s=30.0, deadline_s=20.0)
