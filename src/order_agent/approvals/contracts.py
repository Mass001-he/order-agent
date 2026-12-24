"""审批数据契约：状态、请求、记录与消费结果。

审批记录字段对齐需求里的 11 个参考字段
（id, trace_id, tool_call_id, tool_name, context_json, args_json,
args_digest, status, expires_at, decided_by, created_at），
并补充审计与双通道所需的字段（user_id, tenant_id, decided_at, consumed_at,
consumed_call_id, channel, risk_level, classification, matched_rule,
decision_note）。

凭证绑定键 = (tool_name, args_digest, channel, user_id, tenant_id, trace_id)：
参数防调包，身份防跨用户串用，trace_id 防跨会话复用（支持会话级异步审批）。

状态机单向：
    pending -> approved -> consumed
    pending -> rejected
    pending/approved -> expired（TTL 到期）

约束：只依赖标准库，不含任何数据库访问逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

# 审批状态
ApprovalStatus = Literal[
    "pending",
    "approved",
    "rejected",
    "expired",
    "consumed",
]

# 审批双通道：approval 对应闸门 6，confirmation 对应闸门 7
ApprovalChannel = Literal["approval", "confirmation"]

# 审批请求的默认有效期（秒）
DEFAULT_APPROVAL_TTL_S = 300.0


class ApprovalStoreError(RuntimeError):
    """审批存储层的业务错误（例如对非 pending 记录做决策）。"""


class ApprovalPending(Exception):
    """审批请求已落库、等待异步决定。

    同步 CLI 的 gate 不会抛它；异步审批场景下由 gate 抛出，
    AgentLoop 收到后把 APPROVAL_PENDING 作为工具结果回给模型，
    且不计入同参重调预算。
    """

    def __init__(self, record_id: str, tool_name: str) -> None:
        super().__init__(f"审批已提交，等待决定: {tool_name} ({record_id})")
        self.record_id = record_id
        self.tool_name = tool_name


def utc_iso(now: datetime | None = None) -> str:
    """把时间统一成固定宽度的 UTC ISO-8601 字符串。

    固定宽度保证 SQL 里可以用字符串字典序比较 expires_at。
    """
    target = now or datetime.now(timezone.utc)
    return target.astimezone(timezone.utc).isoformat(timespec="microseconds")


@dataclass(frozen=True)
class ApprovalRequest:
    """一次审批请求（写入 pending 记录所需信息）。

    Attributes:
        trace_id: 会话/轮次追踪 ID。
        user_id: 发起调用的用户标识（凭证绑定键之一）。
        tenant_id: 发起调用的租户标识（凭证绑定键之一）。
        tool_call_id: 模型发起的工具调用 ID。
        tool_name: 工具名。
        args: 原始工具参数（用于算摘要和存档）。
        context: 执行上下文快照（user_id / tenant_id / permissions 等）。
        channel: 审批通道。
        ttl_s: 有效期（秒）。
        risk_level: 工具策略的风险等级。
        classification: shell 命令分类标签。
        matched_rule: 命中的分类规则名。
    """

    trace_id: str
    user_id: str
    tenant_id: str
    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    context: dict[str, Any] = field(default_factory=dict)
    channel: ApprovalChannel = "approval"
    ttl_s: float = DEFAULT_APPROVAL_TTL_S
    risk_level: str | None = None
    classification: str | None = None
    matched_rule: str | None = None


@dataclass(frozen=True)
class ApprovalRecord:
    """一条审批记录（数据库一行）。

    Attributes:
        id: 记录主键（uuid4）。
        trace_id: 追踪 ID。
        user_id: 发起调用的用户标识。
        tenant_id: 发起调用的租户标识。
        tool_call_id: 模型发起的调用 ID。
        tool_name: 工具名。
        context_json: 上下文快照 JSON。
        args_json: 参数 JSON（规范化）。
        args_digest: 参数摘要（sha256）。
        status: 审批状态。
        expires_at: 过期时间（UTC ISO-8601）。
        decided_by: 决策人。
        created_at: 创建时间。
        decided_at: 决策时间。
        consumed_at: 凭证消费时间。
        consumed_call_id: 实际执行时的调用 ID（审计用）。
        channel: 审批通道。
        risk_level: 策略风险等级。
        classification: shell 分类标签。
        matched_rule: 命中的分类规则名。
        decision_note: 决策备注。
    """

    id: str
    trace_id: str
    user_id: str
    tenant_id: str
    tool_call_id: str
    tool_name: str
    context_json: str
    args_json: str
    args_digest: str
    status: ApprovalStatus
    expires_at: str
    decided_by: str | None
    created_at: str
    decided_at: str | None = None
    consumed_at: str | None = None
    consumed_call_id: str | None = None
    channel: str = "approval"
    risk_level: str | None = None
    classification: str | None = None
    matched_rule: str | None = None
    decision_note: str = ""


@dataclass(frozen=True)
class ConsumeResult:
    """凭证消费结果。

    Attributes:
        ok: 是否成功消费到一条合法凭证。
        record: 被消费的记录（成功时）。
        reason: 失败原因（consumed / not_found / expired）。
    """

    ok: bool
    record: ApprovalRecord | None = None
    reason: str = ""
