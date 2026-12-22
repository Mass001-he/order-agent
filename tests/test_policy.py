"""runtime/policy.py 的派生语义与构造校验测试。

策略的关键约定：幂等性、可重试性、审批门槛、用户确认需求全部由 effect 派生，
不允许再单独声明一个 idempotent 字段——那会让两处定义打架。
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from order_agent.runtime.policy import ToolPolicy, default_max_retries


def _policy(**overrides: Any) -> ToolPolicy:
    """构造一个测试用的 ToolPolicy。"""
    kwargs: dict[str, Any] = {
        "effect": "read",
        "risk": "low",
        "permission": "menu:read",
    }
    kwargs.update(overrides)
    return ToolPolicy(**kwargs)


# ---------------------------------------------------------------- 派生语义


def test_read_tool_is_idempotent_and_retryable() -> None:
    """只读工具幂等、可重试，不需要审批与确认。"""
    policy = _policy(effect="read", max_retries=1)

    assert policy.idempotent is True
    assert policy.retry_eligible is True
    assert policy.needs_approval is False
    assert policy.needs_confirmation is False
    assert policy.needs_lock is False


def test_idempotent_write_is_retryable_without_approval() -> None:
    """幂等写可重放，但不算有副作用，不需要审批。"""
    policy = _policy(effect="idempotent_write", max_retries=1)

    assert policy.idempotent is True
    assert policy.retry_eligible is True
    assert policy.needs_approval is False
    assert policy.needs_confirmation is False


def test_write_tool_needs_approval_but_not_confirmation() -> None:
    """有副作用的写操作要审批，但不需要用户确认。"""
    policy = _policy(effect="write")

    assert policy.idempotent is False
    assert policy.retry_eligible is False
    assert policy.needs_approval is True
    assert policy.needs_confirmation is False
    assert policy.needs_lock is True


def test_commit_tool_needs_approval_and_confirmation() -> None:
    """不可逆的提交动作两条通道都要走。"""
    policy = _policy(effect="commit", risk="high")

    assert policy.needs_approval is True
    assert policy.needs_confirmation is True


def test_unknown_tool_is_fail_closed() -> None:
    """副作用不可判定的工具按最严格口径处理。"""
    policy = _policy(effect="unknown", risk="high")

    assert policy.idempotent is False
    assert policy.retry_eligible is False
    assert policy.needs_approval is True
    assert policy.needs_confirmation is True


def test_high_risk_read_still_needs_approval() -> None:
    """risk=high 与 effect 解耦：高风险的只读工具同样要审批。"""
    policy = _policy(effect="read", risk="high")

    assert policy.needs_approval is True
    assert policy.needs_confirmation is False


def test_explicit_flags_can_raise_the_bar() -> None:
    """显式声明可以把门槛抬高。"""
    policy = _policy(requires_approval=True, requires_confirmation=True)

    assert policy.needs_approval is True
    assert policy.needs_confirmation is True


def test_audit_level_follows_risk() -> None:
    """审计级别直接跟随风险等级。"""
    assert _policy(risk="medium").audit_level == "medium"
    assert _policy(risk="high").audit_level == "high"


def test_denied_flag_is_explicit() -> None:
    """拉黑是显式声明项，默认关闭。"""
    assert _policy().denied is False
    assert _policy(denied=True).denied is True


# ---------------------------------------------------------------- 重试次数派生


@pytest.mark.parametrize(
    ("effect", "expected"),
    [
        ("read", 1),
        ("idempotent_write", 1),
        ("write", 0),
        ("commit", 0),
        ("unknown", 0),
    ],
)
def test_max_retries_is_derived_from_effect(effect: str, expected: int) -> None:
    """未声明 max_retries 时按副作用分类派生。"""
    policy = _policy(effect=effect)

    assert policy.max_retries == expected
    assert default_max_retries(effect) == expected  # type: ignore[arg-type]


def test_explicit_max_retries_overrides_the_derived_one() -> None:
    """显式传值时以传入值为准。"""
    policy = _policy(effect="read", max_retries=0)

    assert policy.max_retries == 0
    assert policy.retry_eligible is False


def test_derived_retry_count_matches_retry_eligibility() -> None:
    """派生出的重试次数与可重试资格始终一致。"""
    assert _policy(effect="read").retry_eligible is True
    assert _policy(effect="idempotent_write").retry_eligible is True
    assert _policy(effect="write").retry_eligible is False
    assert _policy(effect="commit").retry_eligible is False
    assert _policy(effect="unknown").retry_eligible is False


# ---------------------------------------------------------------- 构造校验


def test_non_positive_timeout_is_rejected() -> None:
    """超时必须为正数。"""
    with pytest.raises(ValueError, match="timeout_s"):
        _policy(timeout_s=0)
    with pytest.raises(ValueError, match="timeout_s"):
        _policy(timeout_s=-1.0)


def test_negative_max_retries_is_rejected() -> None:
    """重试次数不能为负。"""
    with pytest.raises(ValueError, match="max_retries"):
        _policy(max_retries=-1)


def test_non_idempotent_tool_cannot_allow_retries() -> None:
    """不可幂等的工具不允许配置自动重试（会重复下单）。"""
    with pytest.raises(ValueError, match="不可幂等"):
        _policy(effect="write", max_retries=1)
    with pytest.raises(ValueError, match="不可幂等"):
        _policy(effect="commit", max_retries=2)
    with pytest.raises(ValueError, match="不可幂等"):
        _policy(effect="unknown", max_retries=1)


def test_policy_is_frozen() -> None:
    """策略一经构造不可被业务代码就地篡改。"""
    policy = _policy()

    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.risk = "high"  # type: ignore[misc]
