"""本地转账工具 local_transfer：在 mock 账户之间转账。

教学样例，包含：
- ``ACCOUNTS``：按 ``(tenant_id, account_id)`` 索引的 mock 账户与余额；
- ``TransferInput`` / ``TransferOutput``：入参/出参 Pydantic 契约；
- ``transfer_precheck``：业务预检查（RBAC 之后、审批之前执行）：
  1. 教学专用金额区间拦截：``50000 < amount <= 80000`` -> ``EXCEED_LIMIT``；
     超过 80000 的金额不在此规则拦截范围内，仍须通过余额检查与审批；
  2. 转出账户余额小于 amount -> ``INSUFFICIENT_BALANCE``。
- ``local_transfer``：handler，锁内重新校验并原子更新余额。

约束：只操作进程内 mock 数据，不访问网络、不写数据库。
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import Field

from ..runtime.contracts import (
    ExecutionContext,
    StrictModel,
    ToolBusinessError,
)
from ..runtime.policy import ToolPolicy
from ..runtime.registry import ToolDefinition

# 工具标识与权限
TRANSFER_TOOL_NAME = "local_transfer"
TRANSFER_TOOL_VERSION = "1.0.0"
TRANSFER_PERMISSION = "transfer:execute"

# 账户 ID 格式约束
ACCOUNT_PATTERN = r"^ACC-[A-Z]-[0-9]{6}$"

# 教学专用金额区间拦截上界（下界为 50000，不含）
EXCEED_LIMIT_LOW = 50000.0
EXCEED_LIMIT_HIGH = 80000.0


@dataclass
class Account:
    """mock 账户。

    同时提供属性访问与下标访问，便于阅读和测试。
    """

    tenant_id: str
    account_id: str
    balance: float

    def __getitem__(self, key: str) -> Any:
        """按字段名取值，兼容字典式读取。"""
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        """按字段名赋值，兼容字典式修改。"""
        setattr(self, key, value)


# mock 账户表：键为 (tenant_id, account_id)
ACCOUNTS: dict[tuple[str, str], Account] = {
    ("tenant_a", "ACC-A-123456"): Account("tenant_a", "ACC-A-123456", 100000.0),
    ("tenant_a", "ACC-A-654321"): Account("tenant_a", "ACC-A-654321", 5000.0),
    ("tenant_a", "ACC-A-888888"): Account("tenant_a", "ACC-A-888888", 20000.0),
    ("tenant_b", "ACC-B-111111"): Account("tenant_b", "ACC-B-111111", 50000.0),
}

# 初始余额快照，测试可调用 reset_accounts() 恢复
_INITIAL_BALANCES: dict[tuple[str, str], float] = {
    key: account.balance for key, account in ACCOUNTS.items()
}

# mock 账本锁：保证「校验 + 扣款 + 入账」原子执行。
# 用 threading.Lock 而不是 asyncio.Lock，避免跨事件循环复用时的绑定问题；
# 临界区内没有 await，不会阻塞事件循环。
_LEDGER_LOCK = threading.Lock()


def reset_accounts() -> None:
    """把 mock 账户余额恢复到初始值（测试用）。"""
    with _LEDGER_LOCK:
        for key, balance in _INITIAL_BALANCES.items():
            account = ACCOUNTS.get(key)
            if account is None:
                account = Account(key[0], key[1], balance)
                ACCOUNTS[key] = account
            else:
                account.balance = balance
        # 清掉测试可能额外塞入的账户
        for key in list(ACCOUNTS):
            if key not in _INITIAL_BALANCES:
                del ACCOUNTS[key]


class TransferInput(StrictModel):
    """local_transfer 入参。"""

    from_account: str = Field(
        pattern=ACCOUNT_PATTERN,
        description="转出账户 ID，格式如 ACC-A-123456",
    )
    to_account: str = Field(
        pattern=ACCOUNT_PATTERN,
        description="转入账户 ID，格式如 ACC-A-654321",
    )
    amount: float = Field(
        gt=0,
        le=100000,
        allow_inf_nan=False,
        description="转账金额，大于 0 且不超过 100000",
    )


class TransferOutput(StrictModel):
    """local_transfer 出参。"""

    from_account: str
    to_account: str
    amount: float
    from_balance_after: float
    to_balance_after: float


def _check_transfer(payload: TransferInput, context: ExecutionContext) -> None:
    """执行转账业务规则检查；不通过时抛 ToolBusinessError。

    规则顺序与需求一致：
    1. 教学专用金额区间拦截：50000 < amount <= 80000 -> EXCEED_LIMIT；
    2. 余额充足：转出账户余额 < amount -> INSUFFICIENT_BALANCE。

    另外做同账户、账户存在性（按当前租户隔离）检查。
    """
    if EXCEED_LIMIT_LOW < payload.amount <= EXCEED_LIMIT_HIGH:
        raise ToolBusinessError(
            "EXCEED_LIMIT",
            (
                f"转账金额 {payload.amount} 落在教学专用拦截区间 "
                f"({EXCEED_LIMIT_LOW}, {EXCEED_LIMIT_HIGH}]，禁止转账"
            ),
            retry_scope="new_args",
        )

    if payload.from_account == payload.to_account:
        raise ToolBusinessError(
            "SAME_ACCOUNT",
            "转出账户与转入账户不能相同",
            retry_scope="new_args",
        )

    from_id = (context.tenant_id, payload.from_account)
    from_account = ACCOUNTS.get(from_id)
    if from_account is None:
        raise ToolBusinessError(
            "ACCOUNT_NOT_FOUND",
            f"转出账户不存在或不属于当前租户: {payload.from_account}",
            retry_scope="new_args",
        )

    if from_account.balance < payload.amount:
        raise ToolBusinessError(
            "INSUFFICIENT_BALANCE",
            (
                f"余额不足：账户 {payload.from_account} 当前余额 "
                f"{from_account.balance:.2f}，申请转账 {payload.amount:.2f}"
            ),
            retry_scope="new_args",
        )

    to_id = (context.tenant_id, payload.to_account)
    to_account = ACCOUNTS.get(to_id)
    if to_account is None:
        raise ToolBusinessError(
            "ACCOUNT_NOT_FOUND",
            f"转入账户不存在或不属于当前租户: {payload.to_account}",
            retry_scope="new_args",
        )


async def transfer_precheck(
    params: Mapping[str, Any],
    context: ExecutionContext,
) -> None:
    """转账业务预检查（在 RBAC 之后、审批之前执行）。

    Args:
        params: 入参映射（闸门 4 已校验过一次，这里防御式再校验）。
        context: 执行上下文，提供租户与中止信号。

    Raises:
        ToolBusinessError: 命中 EXCEED_LIMIT / INSUFFICIENT_BALANCE 等业务规则。
        ValidationError: 入参不满足 TransferInput 契约。
    """
    signal = context.signal
    if signal is not None:
        signal.throw_if_aborted()
    payload = TransferInput.model_validate(params)
    _check_transfer(payload, context)


async def local_transfer(
    params: Mapping[str, Any],
    context: ExecutionContext,
) -> Mapping[str, Any]:
    """执行转账：锁内重新校验并原子更新 mock 账户余额。

    Args:
        params: 入参映射。
        context: 执行上下文，提供租户与中止信号。

    Returns:
        TransferOutput 的字典形式。

    Raises:
        ToolBusinessError: 业务规则不通过（如并发导致余额不足）。
    """
    signal = context.signal
    if signal is not None:
        signal.throw_if_aborted()
    payload = TransferInput.model_validate(params)

    with _LEDGER_LOCK:
        # 预检查与执行之间存在 TOCTOU 窗口：锁内再校验一次
        _check_transfer(payload, context)
        from_account = ACCOUNTS[(context.tenant_id, payload.from_account)]
        to_account = ACCOUNTS[(context.tenant_id, payload.to_account)]
        from_account.balance -= payload.amount
        to_account.balance += payload.amount
        return TransferOutput(
            from_account=payload.from_account,
            to_account=payload.to_account,
            amount=payload.amount,
            from_balance_after=from_account.balance,
            to_balance_after=to_account.balance,
        ).model_dump()


def build_transfer_tool() -> ToolDefinition:
    """装配 local_transfer 工具定义。"""
    return ToolDefinition(
        name=TRANSFER_TOOL_NAME,
        version=TRANSFER_TOOL_VERSION,
        description=(
            "在同一租户的 mock 账户之间转账。"
            "from_account / to_account 需符合 ACC-X-NNNNNN 格式，"
            "金额大于 0 且不超过 100000；需要人工审批与用户确认。"
        ),
        input_model=TransferInput,
        output_model=TransferOutput,
        handler=local_transfer,
        policy=ToolPolicy(
            effect="commit",
            risk="high",
            permission=TRANSFER_PERMISSION,
            # 显式声明双通道；即使 effect=commit 已派生，也不依赖隐式语义
            requires_approval=True,
            requires_confirmation=True,
            timeout_s=3.0,
            max_retries=0,
        ),
        source="local",
        precheck=transfer_precheck,
    )


__all__ = [
    "ACCOUNTS",
    "ACCOUNT_PATTERN",
    "Account",
    "EXCEED_LIMIT_HIGH",
    "EXCEED_LIMIT_LOW",
    "TRANSFER_PERMISSION",
    "TRANSFER_TOOL_NAME",
    "TRANSFER_TOOL_VERSION",
    "TransferInput",
    "TransferOutput",
    "build_transfer_tool",
    "local_transfer",
    "reset_accounts",
    "transfer_precheck",
]
