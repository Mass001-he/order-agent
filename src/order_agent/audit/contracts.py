"""审计数据契约：决策审计（同步可拦截）+ 执行审计（只读生命周期）。

审计拆分为两个模块（功能点：参考 pi agent 的"决策钩子 vs 执行事件"语义）：

1. **决策审计（DecisionAuditor）**——在每一个"做了判断"的点位同步落证：
   模型发起的工具调用、参数校验、闸门判定、权限判定、业务预检查、审批/
   确认裁决、重试裁决、结果治理、上下文写回、上下文压缩、终止判定、
   交付物验收。决策记录 append-only、不可修改；高风险/有副作用的决策
   写失败必须 fail-closed（抛 :class:`DecisionAuditError`）。

2. **执行审计（ExecutionAuditor）**——对工具实际执行做只读观察：
   每次实际尝试（含重试）用一个 execution_id 写两行（phase=start / end），
   绑定授权的 decision_id；写失败进本地 spool 补偿，**不改变执行结果**。

分层约束：本模块只依赖 pydantic 与标准库（不 import runtime），
决策/执行记录的摘要由调用方以 digest 形式传入，避免反向依赖。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

# ------------------------------------------------------------ 枚举字面量

# 决策点：系统里每一个"做了判断并影响后续流程"的位置
DecisionPoint = Literal[
    "model_tool_call",  # 模型发起工具调用
    "argument_validation",  # 参数解析/契约校验
    "gate_check",  # 八道闸门判定（含禁用/依赖/中止）
    "permission_check",  # RBAC 权限判定
    "business_precheck",  # 业务预检查
    "approval_decision",  # 人工审批裁决
    "confirmation_decision",  # 用户当场确认裁决
    "retry_decision",  # 重试/语义重试预算裁决
    "result_governance",  # 结果治理关卡（清洗/脱敏/截断/拒收）
    "context_write",  # 受控结果写回模型上下文
    "context_compaction",  # 上下文预算压缩
    "termination",  # 循环终止判定（自然停/完成/护栏/中止）
    "deliverable_acceptance",  # 交付物验收（terminal 完成声明）
]

# 决策结论：一次判断的落锤
DecisionVerdict = Literal[
    "allow",  # 放行
    "block",  # 拦截
    "defer",  # 挂起（如异步审批等待）
    "retry",  # 允许重试
    "transform",  # 改写（如结果治理的清洗/脱敏/截断）
    "reject",  # 拒收（如体积超限拒收）
    "accept",  # 接受（完成声明验收/终止接受）
    "compress",  # 压缩（上下文预算）
]

# 决策主体：是谁做的判断
AuditActor = Literal["model", "gate", "approval", "governance", "loop"]

# 执行状态：一次执行尝试的生命周期终态
ExecutionStatus = Literal[
    "running",
    "success",
    "error",
    "timeout",
    "aborted",
    "exception",
]

# 执行记录阶段：每个 execution_id 固定两行（start / end）
ExecutionPhase = Literal["start", "end"]


def utc_iso(now: datetime | None = None) -> str:
    """把时间统一成固定宽度的 UTC ISO-8601 字符串。

    固定宽度保证 SQL 里可按字符串字典序排序与比较。

    Args:
        now: 指定时间；None 时取当前 UTC 时间。

    Returns:
        微秒精度的 UTC ISO-8601 字符串。
    """
    target = now or datetime.now(timezone.utc)
    return target.astimezone(timezone.utc).isoformat(timespec="microseconds")


class AuditModel(BaseModel):
    """审计模型基类（功能点：禁止额外字段，保证落库结构可预期）。

    刻意不继承 runtime.StrictModel：audit 包不反向依赖 runtime，
    保持"审计是独立横切面"的分层边界。
    """

    model_config = ConfigDict(extra="forbid")


class DecisionRecord(AuditModel):
    """一条决策审计记录（功能点：决策点判断的不可篡改事实凭证）。

    Attributes:
        decision_id: 记录主键（uuid4 hex）。
        trace_id: 会话/运行追踪 ID。
        round_no: 所属轮次编号；不在轮次内为 None。
        user_id: 会话用户标识。
        tenant_id: 会话租户标识。
        tool_call_id: 关联的工具调用 ID。
        tool_name: 工具名。
        tool_version: 工具版本。
        source: 工具来源（local / mcp）。
        risk: 策略风险等级。
        effect: 策略副作用分类。
        audit_level: 策略审计级别。
        decision_point: 决策点（见 DecisionPoint）。
        actor: 决策主体。
        verdict: 决策结论。
        reason_code: 机器可读原因码（如 TOOL_DENIED / INVALID_ARGUMENT）。
        args_digest: 入参摘要（sha256）。
        before_digest: 变更前摘要（治理/压缩/写回前）。
        after_digest: 变更后摘要（治理/压缩/写回后）。
        policy_ref: 命中的策略引用（tool@version:risk:effect）。
        approval_ref: 关联的审批记录 ID（可空）。
        created_at: 创建时间（UTC ISO-8601）。
        detail: 结构化附加事实（不得放敏感原文）。
    """

    decision_id: str
    trace_id: str = ""
    round_no: int | None = None
    user_id: str = ""
    tenant_id: str = ""
    tool_call_id: str = ""
    tool_name: str = ""
    tool_version: str = ""
    source: str = ""
    risk: str = ""
    effect: str = ""
    audit_level: str = ""
    decision_point: DecisionPoint
    actor: AuditActor
    verdict: DecisionVerdict
    reason_code: str = ""
    args_digest: str = ""
    before_digest: str = ""
    after_digest: str = ""
    policy_ref: str = ""
    approval_ref: str = ""
    created_at: str
    detail: dict[str, Any] = Field(default_factory=dict)


class ExecutionRecord(AuditModel):
    """一条执行审计记录（功能点：工具实际执行的只读生命周期事实）。

    同一 execution_id 写两行：phase="start"（status=running）与
    phase="end"（带终态/耗时/结果摘要）；每次实际尝试（含重试）生成新
    execution_id，并绑定授权的 decision_id。

    Attributes:
        execution_id: 执行尝试 ID（uuid4 hex，start/end 两行相同）。
        phase: 生命周期阶段（start / end）。
        decision_id: 授权本次执行的决策审计 ID。
        trace_id: 追踪 ID。
        round_no: 所属轮次编号。
        user_id / tenant_id: 会话身份。
        tool_call_id / tool_name / tool_version / source: 工具调用元数据。
        risk / effect / audit_level: 策略元数据。
        attempt_no: 第几次执行尝试（从 1 开始，重试递增）。
        args_digest: 入参摘要。
        status: 执行状态（running / success / error / timeout / aborted / exception）。
        started_at: 开始时间。
        finished_at: 结束时间（仅 end 行）。
        duration_ms: 耗时（毫秒，仅 end 行）。
        raw_digest: 治理前结果摘要（仅 end 行）。
        raw_size: 治理前结果字符数（仅 end 行）。
        error_code: 失败错误码（仅 end 行，可空）。
        retry_scope: 失败重试作用域（仅 end 行，可空）。
        side_effect: 是否带副作用（write/commit/unknown）。
        raw_ref: 受限原文引用（开启原文留存时由 RawPayloadStore 给出）。
        detail: 结构化附加事实。
    """

    execution_id: str
    phase: ExecutionPhase
    decision_id: str = ""
    trace_id: str = ""
    round_no: int | None = None
    user_id: str = ""
    tenant_id: str = ""
    tool_call_id: str = ""
    tool_name: str = ""
    tool_version: str = ""
    source: str = ""
    risk: str = ""
    effect: str = ""
    audit_level: str = ""
    attempt_no: int = 1
    args_digest: str = ""
    status: ExecutionStatus = "running"
    started_at: str
    finished_at: str | None = None
    duration_ms: int = 0
    raw_digest: str = ""
    raw_size: int = 0
    error_code: str = ""
    retry_scope: str = ""
    side_effect: bool = False
    raw_ref: str = ""
    detail: dict[str, Any] = Field(default_factory=dict)


class DecisionAuditError(RuntimeError):
    """决策审计写入失败且按策略必须 fail-closed 时抛出。

    功能点：高风险或带副作用的决策必须落证；落证失败意味着"无法证明
    这个动作被允许过"，因此宁可拒绝执行，也不能留下无凭证的动作。
    """


@runtime_checkable
class DecisionAuditSink(Protocol):
    """决策审计落点协议（功能点：同步写入，异常由 DecisionAuditor 处理）。"""

    def record(self, record: DecisionRecord) -> None:
        """追加一条决策记录。"""
        ...


@runtime_checkable
class ExecutionAuditSink(Protocol):
    """执行审计落点协议（功能点：只读写入，失败不改变执行结果）。"""

    def record(self, record: ExecutionRecord) -> None:
        """追加一条执行记录（start / end 各一次）。"""
        ...


class NoopDecisionAuditSink:
    """空决策审计落点（功能点：默认实现，不落盘但仍保持审计接口贯通）。"""

    def record(self, record: DecisionRecord) -> None:
        """丢弃记录。"""
        return None


class NoopExecutionAuditSink:
    """空执行审计落点（功能点：默认实现，不落盘）。"""

    def record(self, record: ExecutionRecord) -> None:
        """丢弃记录。"""
        return None


__all__ = [
    "AuditActor",
    "AuditModel",
    "DecisionAuditError",
    "DecisionAuditSink",
    "DecisionPoint",
    "DecisionRecord",
    "DecisionVerdict",
    "ExecutionAuditSink",
    "ExecutionPhase",
    "ExecutionRecord",
    "ExecutionStatus",
    "NoopDecisionAuditSink",
    "NoopExecutionAuditSink",
    "utc_iso",
]
