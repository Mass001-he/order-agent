"""工具结果契约：原始结果 → 受控结果（模型可见）→ 治理记录（审计事实源）。

结果治理链路（功能点：Tool Result 治理的三种数据形态）：

1. :class:`RawToolResult`：所有结果生产者的**唯一输出**（工具执行、闸门拒绝、
   中止回执、参数非法回执、重试预算超限等），只在系统内部流转，**禁止直接进
   入模型 Context**；
2. :class:`ControlledToolResult`：经唯一治理关卡 ``ResultGovernor`` 治理后的
   **模型可见**结果：``content`` 是统一信封 JSON，写入 messages 与事件；
3. :class:`ResultGovernanceRecord`：一次治理的事实摘要，写入决策审计与 trace。

统一受控信封形状：
- 成功：``{"status": "ok", "data": <payload>, "meta": {...}}``
- 失败：``{"status": "error", "error": {"code", "message", "retry_scope"}, "meta": {...}}``

约定：错误结果恒带 ``retry_scope``（never / same_args / new_args / after_recovery）。

约束：本模块只定义数据形态与统一构造入口，不做清洗/脱敏/截断（治理逻辑在
runtime/governor.py），也不做审计写入（审计在 audit/ 包）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from .contracts import RetryScope, StrictModel, ToolCall, ToolError
from .policy import Effect, Risk

if TYPE_CHECKING:  # pragma: no cover - 仅供类型标注，避免与 registry 循环依赖
    from .registry import ToolDefinition

# 受控结果的统一工具来源
ToolSource = Literal["local", "mcp"]

# 治理关卡中"最强动作"的枚举（优先级：fail > reject > truncate > redact > sanitize > pass）
GovernanceAction = Literal[
    "pass",
    "sanitize",
    "redact",
    "truncate",
    "reject",
    "fail",
]

# 治理失败兜底错误码：治理关卡本身异常时，模型只看到这个固定错误
RESULT_GOVERNANCE_FAILED = "RESULT_GOVERNANCE_FAILED"

# 结果信任级别：trusted=本地可信工具；untrusted=外部数据（MCP / shell / 文件）
ResultTrust = Literal["trusted", "untrusted"]


class RawToolResult(StrictModel):
    """原始工具结果（功能点：结果治理的唯一输入形态，禁止直接进入模型 Context）。

    所有结果生产者（ToolRuntime / ToolDispatcher / 参数解析适配层）都只产出
    本类型；是否写入模型上下文、以什么形状写入，只能由 ResultGovernor 决定。

    Attributes:
        tool_call_id: 对应的工具调用 ID。
        tool_name: 工具名。
        is_error: 是否为失败结果。
        payload: 成功时的业务负载（未治理、未脱敏、未截断）。
        error: 失败时的结构化错误（成功时为 None）。
        source: 工具来源（local / mcp）。
        version: 工具版本。
        risk: 策略风险等级（来自 ToolPolicy，供审计与治理参考）。
        effect: 策略副作用分类。
        audit_level: 策略审计级别。
        duration_ms: 执行耗时（毫秒）。
        details: 附加事实（如 validation_errors / reason），不直接给模型看。
        terminal_message: terminal 工具的结构化完成声明（非 terminal 为 None）；
            控制面（loop 终止判定）只读它，不再解析模型可见 content。
        terminal_artifact: terminal 工具的结构化交付物（仅 JSON 对象）。
    """

    tool_call_id: str
    tool_name: str
    is_error: bool = False
    payload: Any = None
    error: ToolError | None = None
    source: ToolSource = "local"
    version: str = ""
    risk: Risk = "low"
    effect: Effect = "read"
    audit_level: str = "low"
    duration_ms: int = 0
    details: dict[str, Any] = Field(default_factory=dict)
    terminal_message: str | None = None
    terminal_artifact: dict[str, Any] | None = None


class ControlledToolResult(StrictModel):
    """受控工具结果（功能点：唯一允许写入 messages 与事件广播的工具结果形态）。

    Attributes:
        tool_call_id: 对应的工具调用 ID。
        tool_name: 工具名。
        content: 受控信封 JSON 字符串（成功/失败两种形状，见模块文档）。
        is_error: 是否为失败结果。
        error: 结构化错误副本（与 content.error 一致，供内部判断用）。
        truncated: 是否发生截断。
        redacted: 是否发生脱敏。
        sanitized: 是否发生控制字符/ANSI 清洗。
        raw_size: 治理前原始负载字符数。
        controlled_size: 治理后负载字符数（不含信封元数据）。
        trust: 内容信任级别（trusted / untrusted）。
        source: 工具来源。
        governance_action: 本次治理的最强动作。
        decision_id: 对应的结果治理决策审计 ID。
        raw_digest: 原始负载摘要（sha256）。
        controlled_digest: 受控负载摘要（sha256，用于上下文写回核对）。
        details: 附加事实（不进入 content）。
    """

    tool_call_id: str
    tool_name: str
    content: str
    is_error: bool = False
    error: ToolError | None = None
    truncated: bool = False
    redacted: bool = False
    sanitized: bool = False
    raw_size: int = 0
    controlled_size: int = 0
    trust: ResultTrust = "trusted"
    source: ToolSource = "local"
    governance_action: GovernanceAction = "pass"
    decision_id: str = ""
    raw_digest: str = ""
    controlled_digest: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class ResultGovernanceRecord(StrictModel):
    """结果治理记录（功能点：治理事实源，写入决策审计与 trace span）。

    Attributes:
        tool_call_id: 对应的工具调用 ID。
        tool_name: 工具名。
        trace_id: 会话/轮次追踪 ID。
        source / risk / effect / audit_level / trust: 治理元数据。
        raw_digest / controlled_digest: 治理前后摘要。
        action: 本次治理的最强动作。
        result_code: 受控结果的结果码（OK 或错误码）。
        retry_scope: 错误重试作用域（成功为 never）。
        truncated / redacted / sanitized: 治理动作标志。
        raw_size / controlled_size: 治理前后负载字符数。
        decision_id: 决策审计记录 ID。
        details: 治理细节（如 actions / sizes）。
    """

    tool_call_id: str
    tool_name: str
    trace_id: str = ""
    source: ToolSource = "local"
    risk: Risk = "low"
    effect: Effect = "read"
    audit_level: str = "low"
    trust: ResultTrust = "trusted"
    raw_digest: str = ""
    controlled_digest: str = ""
    action: GovernanceAction = "pass"
    result_code: str = "OK"
    retry_scope: RetryScope = "never"
    truncated: bool = False
    redacted: bool = False
    sanitized: bool = False
    raw_size: int = 0
    controlled_size: int = 0
    decision_id: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GovernedResult:
    """一次治理产出的三件套（功能点：在 loop / dispatcher 间传递完整治理事实）。

    Attributes:
        raw: 原始结果（控制面读 terminal_message / terminal_artifact）。
        controlled: 受控结果（数据面写入 messages 与事件）。
        record: 治理记录（审计/trace 事实源）。
    """

    raw: RawToolResult
    controlled: ControlledToolResult
    record: ResultGovernanceRecord


def _tool_metadata(tool: "ToolDefinition | None") -> dict[str, Any]:
    """从工具定义提取策略元数据；工具缺失时给安全默认值。

    Args:
        tool: 工具定义或 None。

    Returns:
        含 source / version / risk / effect / audit_level 的字典。
    """
    if tool is None:
        return {
            "source": "local",
            "version": "",
            "risk": "low",
            "effect": "read",
            "audit_level": "low",
        }
    policy = tool.policy
    return {
        "source": tool.source,
        "version": tool.version,
        "risk": policy.risk,
        "effect": policy.effect,
        "audit_level": policy.audit_level,
    }


def ok_result(
    call: ToolCall,
    tool: "ToolDefinition | None",
    payload: Any,
    *,
    duration_ms: int = 0,
    terminal_message: str | None = None,
    terminal_artifact: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
) -> RawToolResult:
    """构造成功原始结果（功能点：成功结果的唯一规范构造入口）。

    Args:
        call: 对应的工具调用。
        tool: 工具定义（可为 None，用于填充策略元数据）。
        payload: 出参模型 model_dump 后的业务负载。
        duration_ms: 执行耗时（毫秒）。
        terminal_message: terminal 工具的结构化完成声明。
        terminal_artifact: terminal 工具的结构化交付物。
        details: 附加事实。

    Returns:
        成功形态的 RawToolResult。
    """
    return RawToolResult(
        tool_call_id=call.id,
        tool_name=tool.name if tool is not None else call.name,
        is_error=False,
        payload=payload,
        error=None,
        duration_ms=duration_ms,
        details=dict(details or {}),
        terminal_message=terminal_message,
        terminal_artifact=terminal_artifact,
        **_tool_metadata(tool),
    )


def error_result(
    call: ToolCall,
    tool: "ToolDefinition | None",
    code: str,
    message: str,
    *,
    retry_scope: RetryScope = "never",
    details: dict[str, Any] | None = None,
    duration_ms: int = 0,
) -> RawToolResult:
    """构造失败原始结果（功能点：失败结果的唯一规范构造入口，恒带 retry_scope）。

    Args:
        call: 对应的工具调用。
        tool: 工具定义（可为 None，用于填充策略元数据）。
        code: 机器可读错误码。
        message: 面向模型/用户的可读描述（治理关卡会再清洗/脱敏/截断）。
        retry_scope: 重试作用域。
        details: 附加事实（如 validation_errors / missing_dependencies）。
        duration_ms: 执行耗时（毫秒）。

    Returns:
        失败形态的 RawToolResult。
    """
    return RawToolResult(
        tool_call_id=call.id,
        tool_name=tool.name if tool is not None else call.name,
        is_error=True,
        payload=None,
        error=ToolError(code=code, message=message, retry_scope=retry_scope),
        duration_ms=duration_ms,
        details=dict(details or {}),
        **_tool_metadata(tool),
    )


def aborted_result(
    call: ToolCall,
    tool: "ToolDefinition | None",
    reason: str,
) -> RawToolResult:
    """构造"本轮已中止"原始结果（功能点：统一 ABORTED 回执口径，不可重试）。

    Args:
        call: 被中止的工具调用。
        tool: 工具定义（可为 None）。
        reason: 中止原因（如 user / ctrl+c / cancelled）。

    Returns:
        ABORTED 错误形态的 RawToolResult。
    """
    return error_result(
        call,
        tool,
        "ABORTED",
        f"本轮已中止，未执行工具: {call.name}",
        retry_scope="never",
        details={"reason": reason},
    )


def invalid_arguments_result(
    tool_call_id: str,
    tool_name: str,
    message: str,
) -> RawToolResult:
    """构造"模型参数非法"原始结果（功能点：参数解析失败也走同一治理链路）。

    Args:
        tool_call_id: 模型给出的调用 ID（可能为空串）。
        tool_name: 模型给出的工具名（可能为空串）。
        message: 解析失败的可读说明。

    Returns:
        INVALID_ARGUMENT（retry_scope=new_args）的 RawToolResult。
    """
    return RawToolResult(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        is_error=True,
        error=ToolError(
            code="INVALID_ARGUMENT",
            message=message,
            retry_scope="new_args",
        ),
        source="local",
        version="",
        risk="low",
        effect="read",
        audit_level="low",
    )


def governance_failed_result(
    raw: RawToolResult,
    *,
    message: str = "工具结果治理失败",
) -> RawToolResult:
    """构造"结果治理失败"兜底原始结果（功能点：治理异常时 fail-closed 固定错误）。

    Args:
        raw: 治理失败的原始结果。
        message: 固定错误描述。

    Returns:
        错误码固定为 RESULT_GOVERNANCE_FAILED 的 RawToolResult（保留原元数据）。
    """
    return RawToolResult(
        tool_call_id=raw.tool_call_id,
        tool_name=raw.tool_name,
        is_error=True,
        payload=None,
        error=ToolError(
            code=RESULT_GOVERNANCE_FAILED,
            message=message,
            retry_scope="never",
        ),
        source=raw.source,
        version=raw.version,
        risk=raw.risk,
        effect=raw.effect,
        audit_level=raw.audit_level,
        duration_ms=raw.duration_ms,
        details=dict(raw.details),
    )


__all__ = [
    "RESULT_GOVERNANCE_FAILED",
    "ControlledToolResult",
    "GovernanceAction",
    "GovernedResult",
    "RawToolResult",
    "ResultGovernanceRecord",
    "ResultTrust",
    "ToolSource",
    "aborted_result",
    "error_result",
    "governance_failed_result",
    "invalid_arguments_result",
    "ok_result",
]
